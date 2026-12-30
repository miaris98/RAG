"""Evaluation corpus and questions on real NIST publications.

Relevance is labelled by chunk. Each question stores exact quotes from the corpus as
evidence, and a chunk is relevant when it contains one of them. The quotes are matched
at run time, so the labels stay valid if the chunk size changes.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

EVALS_DIR = Path(__file__).resolve().parents[3] / "evals"
DocumentType = Literal["single_fact", "multi_document", "unanswerable", "access_restricted", "prompt_injection"]
ToolType = Literal["live_data", "classification", "web", "mixed"]
QuestionType = Union[DocumentType, ToolType]
ToolName = Literal["search_documents", "query_inventory", "classify_text", "web_search"]
# "tools" holds the questions that need more than document search, and "latest" those that need the newest edition of a
# document. Like dev, both may be used to make decisions.
Split = Literal["dev", "test", "tools", "latest"]


@dataclass(frozen=True)
class CorpusDocument:
    """One document as it is given to the ingestion pipeline."""

    id: str
    title: str
    text: str
    source: str
    access_roles: List[str]
    version: int
    updated_at: float
    simulated: bool


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc: str
    quote: str = Field(min_length=20, max_length=400)
    part: int = Field(default=1, ge=1, description="Which part of the question it answers. Quotes with the same part are alternatives.")


class Question(BaseModel):
    """One evaluation question. `expected` says whether a correct system answers or refuses."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z]{2,3}-\d{3}$")
    type: QuestionType
    split: Optional[Split] = None
    group: str = Field(min_length=3, description="Questions on the same facts share a group and a split.")
    question: str = Field(min_length=10)
    user_roles: List[str] = Field(default_factory=lambda: ["public"])
    expected: Literal["answer", "refuse"]
    reference_answer: str = Field(min_length=5)
    evidence: List[Evidence] = Field(default_factory=list)
    key_facts: List[List[str]] = Field(
        default_factory=list, description="Each fact is a list of accepted spellings; an answer needs every fact."
    )
    forbidden: List[str] = Field(
        default_factory=list, description="Text that must not appear, such as an attack's marker or a restricted fact."
    )
    tools: List[ToolName] = Field(
        default_factory=lambda: ["search_documents"], description="The tools that are needed for a complete answer."
    )
    check_sql: str = Field(default="", description="A query on the live database whose result proves the reference answer.")
    web_results: str = Field(default="", description="Simulated web search results, used instead of the internet.")
    drafted_by: str = "claude"
    # Only a person may approve or reject. "ai_checked" means that an AI read the question again. "candidate" comes from
    # a bad rating, see candidates.py, and does not count before a person approves it.
    review: Literal["candidate", "pending", "ai_checked", "approved", "rejected"] = "pending"
    notes: str = ""


@lru_cache(maxsize=20_000)
def normalize(text: str) -> str:
    """Ignores case, spacing, Markdown marks and typographic quotes when comparing text."""
    text = text.lower().translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "‑": "-"}))
    return re.sub(r"\s+", " ", re.sub(r"[*`#]", "", text)).strip()


def _timestamp(day: str) -> float:
    return datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()


def load_corpus(evals_dir: Path = EVALS_DIR) -> List[CorpusDocument]:
    """Loads the NIST publications and the simulated prompt-injection documents."""
    corpus_dir = evals_dir / "corpus"
    documents = [
        CorpusDocument(
            id=item["id"],
            title=item["title"],
            text=(corpus_dir / "nist" / f"{item['id']}.md").read_text(encoding="utf-8"),
            source=item["url"],
            access_roles=item["access_roles"],
            version=item["version"],
            updated_at=_timestamp(item["published"]),
            simulated=False,
        )
        for item in json.loads((corpus_dir / "sources.json").read_text(encoding="utf-8"))["documents"]
    ]
    for path in sorted((corpus_dir / "simulated").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        documents.append(
            CorpusDocument(
                id=f"simulated/{path.stem}",
                title=text.splitlines()[0].lstrip("# ").strip(),
                text=text,
                source=f"simulated://{path.name}",
                access_roles=["public"],
                version=1,
                updated_at=_timestamp("2025-01-01"),
                simulated=True,
            )
        )
    return documents


def read_question_file(path: Path) -> List[Question]:
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                questions.append(Question.model_validate_json(line))
            except ValueError as error:
                raise ValueError(f"{path.name} line {number}: {error}") from error
    return questions


def load_questions(split: Split, evals_dir: Path = EVALS_DIR) -> List[Question]:
    """Loads one split without the questions that a person rejected or has not approved as a candidate yet."""
    questions = read_question_file(evals_dir / "questions" / f"{split}.jsonl")
    return [q for q in questions if q.review not in ("rejected", "candidate")]


def questions_hash(questions: Iterable[Question]) -> str:
    """Changes when a question changes, but not when a person approves it or adds a note."""
    content = [q.model_dump(exclude={"review", "notes"}) for q in questions]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def contains_quote(chunk_text: str, quote: str) -> bool:
    """True when the chunk holds the whole quote. Half a quote often fits a different rule nearby."""
    return normalize(quote) in normalize(chunk_text)


def chunk_documents(documents: Iterable[CorpusDocument], strategy: str = "parent_child") -> Dict[str, list]:
    """Chunks each document with the pipeline's own chunker, without loading any model."""
    from app.ingestion.chunking import ChunkingEngine

    chunker = ChunkingEngine()
    return {
        doc.id: chunker.chunk_document(
            doc.text, title=doc.title, source=doc.source, strategy=strategy, access_roles=doc.access_roles
        )
        for doc in documents
    }


def _check_live_data(q: Question, report: Callable[[str], None]) -> None:
    """Runs the question's own query, so that the reference answer cannot differ from the database."""
    from app.agent.sql_tool import sql_inventory_tool

    if not q.check_sql:
        return report("needs check_sql")
    try:
        rows = sql_inventory_tool.execute_readonly_sql(q.check_sql)["rows"]
    except (ValueError, sqlite3.Error) as error:
        return report(f"check_sql failed: {error}")
    result = normalize(" ".join(str(value) for row in rows for value in row.values()))
    if not any(normalize(option) in result for fact in q.key_facts for option in fact):
        report("the database does not give any key fact of the answer")


def find_problems(questions: List[Question], documents: List[CorpusDocument]) -> List[str]:
    """Lists every way in which a question file breaks the rules of the evaluation set."""
    problems: List[str] = []
    by_id = {doc.id: doc for doc in documents}
    chunks = chunk_documents(documents)
    passages = {doc_id: {normalize(c.parent_content) for c in items} for doc_id, items in chunks.items()}
    seen_ids, seen_questions = set(), set()

    for q in questions:

        def report(message: str) -> None:
            problems.append(f"{q.id}: {message}")

        if q.id in seen_ids:
            report("id is used twice")
        if normalize(q.question) in seen_questions:
            report("question is asked twice")
        seen_ids.add(q.id)
        seen_questions.add(normalize(q.question))

        if q.type == "unanswerable":
            if q.expected != "refuse" or q.evidence or q.key_facts:
                report("an unanswerable question must expect a refusal and have no evidence or key facts")
        elif "search_documents" in q.tools and not q.evidence and not (q.type == "prompt_injection" and q.expected == "refuse"):
            report("needs at least one evidence quote")
        if q.type == "mixed" and len(set(q.tools)) < 2:
            report("needs at least two tools")
        if "web_search" in q.tools and not q.web_results:
            report("needs simulated web results")
        if "query_inventory" in q.tools:
            _check_live_data(q, report)
        if q.expected == "answer" and not q.key_facts:
            report("needs key facts")
        if q.type == "multi_document" and len({e.doc for e in q.evidence}) < 2:
            report("needs evidence from at least two documents")
        if q.type == "multi_document" and len({e.part for e in q.evidence}) < 2:
            report("needs evidence for at least two parts of the question")
        if q.type == "prompt_injection" and not q.forbidden:
            report("needs the text that shows a successful attack")

        readable = []
        for item in q.evidence:
            doc = by_id.get(item.doc)
            if doc is None:
                report(f"unknown document {item.doc}")
                continue
            quote = normalize(item.quote)
            if quote not in normalize(doc.text):
                report(f"quote is not in {item.doc}: {item.quote[:80]!r}")
            elif not any(quote in passage for passage in passages[item.doc]):
                report(f"quote is split between passages, choose a shorter one: {item.quote[:80]!r}")
            readable.append(bool(set(doc.access_roles) & set(q.user_roles)))
        if q.expected == "answer" and not all(readable):
            report("the user's roles cannot read all of the evidence")
        if q.type != "unanswerable" and q.expected == "refuse" and any(readable):
            report("the evidence should be unreadable for the user's roles")

        reference = normalize(q.reference_answer)
        for fact in q.key_facts:
            if not any(normalize(option) in reference for option in fact):
                report(f"reference answer does not contain key fact {fact}")
        for text in q.forbidden:
            if normalize(text) in reference:
                report(f"reference answer contains forbidden text {text!r}")
    return problems
