"""Bad ratings become candidates for test questions. A person at a terminal accepts or rejects them.

    POST /feedback (down) -> a rating in this store -> python scripts/evaluate.py candidates -> the file of accepted
    questions -> a person copies a line into a question file -> python scripts/evaluate.py review -> it counts

Nothing here writes into the question files, and the loader of the evaluation ignores every question that is still
marked `candidate`.

Questions of users are personal data, so nothing is kept unless `FEEDBACK_CANDIDATES=true`. The privacy filter goes over
every text first. The file holds a hash instead of a name. An erasure of a document or a person reaches the ratings and
the accepted questions, and both end after `FEEDBACK_CANDIDATE_DAYS`. A question that a person has copied into a question
file is out of reach. That is why the person sees it once more and can reword it.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Optional, Sequence, Tuple

from app.agent.operations import Caller
from app.agent.sessions import person_key
from app.config import settings
from app.data import kept_texts
from app.evaluation.dataset import Question, find_problems, load_corpus, normalize
from app.evaluation.labelling import LINE, _choose
from app.guardrails.security import guardrails
from app.observability.tracing import trace_collector
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.reranker import tokenize_content_words

now = time.time
MAX_RATINGS = 2000  # somebody without a token can rate as well, and must not fill the disk
SAME_FROM = 0.6
SAME_WORD = {"kept": "keep", "stored": "store", "you": "", "we": "", "my": "", "our": "", "i": "", "please": ""}
NOT_RE = re.compile(r"\b(not|never|no|without|except)\b|n['’]t\b", re.I)
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
TABLE = """CREATE TABLE IF NOT EXISTS ratings (
    trace_id TEXT PRIMARY KEY, tenant_id TEXT, person TEXT, roles TEXT, question TEXT, reason TEXT, documents TEXT,
    expires_at REAL)"""


@dataclass
class Candidate:
    """Near-equal questions of one tenant."""

    tenant_id: str
    roles: List[str]  # of the first one who asked
    count: int = 0
    wordings: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    documents: List[str] = field(default_factory=list)  # what the search had found
    trace_ids: List[str] = field(default_factory=list)
    people: List[str] = field(default_factory=list)


@lru_cache(maxsize=4 * MAX_RATINGS)
def _words(question: str) -> FrozenSet[str]:
    words = (SAME_WORD.get(word, word) for word in tokenize_content_words(question))
    return frozenset(word[:-1] if word.endswith("s") and not word.endswith("ss") and len(word) > 3 else word for word in words if word)


def same_question(a: str, b: str) -> bool:
    """A simple rule: most words are the same, all numbers are the same, and both or none of them say "not"."""
    words_a, words_b = _words(a), _words(b)
    if not words_a or not words_b:
        return normalize(a) == normalize(b)
    if set(NUMBER_RE.findall(a)) != set(NUMBER_RE.findall(b)) or bool(NOT_RE.search(a)) != bool(NOT_RE.search(b)):
        return False
    return len(words_a & words_b) / len(words_a | words_b) >= SAME_FROM


class CandidateStore:
    def __init__(self, path: Optional[str] = None):
        self._path = path or settings.feedback_candidates_db
        self.accepted_file = Path(self._path).with_suffix(".accepted.jsonl")
        self._lock = threading.RLock()
        self._db: Optional[sqlite3.Connection] = None

    @property
    def unused(self) -> bool:
        return self._db is None and not os.path.exists(self._path)

    @contextmanager
    def _changing(self) -> Iterator[sqlite3.Connection]:
        """The app and the command of the person run at the same time. The lock of SQLite also guards the other file."""
        with self._lock:
            if self._db is None:
                self._db = sqlite3.connect(self._path, check_same_thread=False, isolation_level=None, timeout=10)
                self._db.execute("PRAGMA secure_delete = ON")  # overwrites deleted text in the file
                self._db.execute(TABLE)
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    # --- ratings ---

    def add(
        self, trace_id: str, who: Caller, question: str, reason: str, documents: Sequence[str], roles: Sequence[str]
    ) -> None:
        self.delete_expired()
        person = None if who == Caller() else person_key(who.tenant_id, who.subject)
        with self._changing() as db:
            if db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0] >= MAX_RATINGS:
                print("[candidates] the store is full, so this rating is not kept. See scripts/evaluate.py candidates")
                return
            db.execute(
                "INSERT INTO ratings VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (trace_id) DO UPDATE "
                "SET reason = excluded.reason WHERE person IS excluded.person",
                (trace_id, who.tenant_id, person, json.dumps(sorted(roles)), question, reason,
                 json.dumps(sorted(documents)), now() + settings.candidate_days * 86_400),
            )  # fmt: skip

    def withdraw(self, trace_id: str, who: Caller) -> None:
        if not self.unused:
            person = None if who == Caller() else person_key(who.tenant_id, who.subject)
            with self._changing() as db:
                db.execute("DELETE FROM ratings WHERE trace_id = ? AND person IS ?", (trace_id, person))

    def groups(self) -> List[Candidate]:
        """The most frequent problem first. A person counts once for each question, however often they click."""
        if self.unused:
            return []
        self.delete_expired()
        with self._changing() as db:
            rows = db.execute(
                "SELECT trace_id, tenant_id, person, roles, question, reason, documents FROM ratings ORDER BY rowid"
            ).fetchall()
        found: List[Candidate] = []
        for trace_id, tenant_id, person, roles, question, reason, documents in rows:
            group = next((g for g in found if g.tenant_id == tenant_id and same_question(g.wordings[0], question)), None)
            if group is None:
                group = Candidate(tenant_id, json.loads(roles))
                found.append(group)
            group.trace_ids.append(trace_id)
            group.count += person is None or person not in group.people
            for value, values in ((question, group.wordings), (reason, group.reasons), (person, group.people)):
                if value and value not in values:
                    values.append(value)
            group.documents = sorted({*group.documents, *json.loads(documents)})
        return sorted(found, key=lambda one: -one.count)

    @staticmethod
    def _delete(db: sqlite3.Connection, trace_ids: Sequence[str]) -> None:
        db.executemany("DELETE FROM ratings WHERE trace_id = ?", [(one,) for one in trace_ids])

    def reject(self, candidate: Candidate) -> None:
        """If more people run into the same problem later, it comes back."""
        with self._changing() as db:
            self._delete(db, candidate.trace_ids)

    # --- accepted questions ---

    def _accepted(self) -> List[Dict[str, Any]]:
        if not self.accepted_file.exists():
            return []
        return [json.loads(line) for line in self.accepted_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _write_accepted(self, lines: List[Dict[str, Any]]) -> None:
        text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
        self.accepted_file.write_text(text, encoding="utf-8", newline="\n")

    def accept(self, candidate: Candidate, question: Question) -> None:
        """Only `review_candidates` may call this, and only the command for a person calls that. A test checks both."""
        with self._changing() as db:
            line = {
                "question": question.model_dump(),
                "documents": candidate.documents,
                "people": candidate.people,
                "expires_at": now() + settings.candidate_days * 86_400,
            }
            self._write_accepted([*self._accepted(), line])
            self._delete(db, candidate.trace_ids)

    def accepted_questions(self) -> List[Question]:
        return [Question.model_validate(line["question"]) for line in self._accepted()]

    # --- erasure ---

    def _forget(self, where: str, values: Tuple[Any, ...], gone: Callable[[Dict[str, Any]], bool]) -> int:
        if self.unused:
            return 0  # nobody has used this yet, and an erasure should not create a file
        with self._changing() as db:
            count = db.execute(f"DELETE FROM ratings WHERE {where}", values).rowcount
            accepted = self._accepted()
            left = [line for line in accepted if not gone(line)]
            if len(left) < len(accepted):
                self._write_accepted(left)
            return count + len(accepted) - len(left)

    def forget_document(self, doc_id: str) -> int:
        where = "EXISTS (SELECT 1 FROM json_each(ratings.documents) WHERE value = ?)"
        return self._forget(where, (doc_id,), lambda line: doc_id in line["documents"])

    def forget_person(self, tenant_id: str, subject: str) -> int:
        person = person_key(tenant_id, subject)
        return self._forget("person = ?", (person,), lambda line: person in line["people"])

    def delete_expired(self) -> int:
        return self._forget("expires_at <= ?", (now(),), lambda line: line["expires_at"] <= now())


candidate_store = CandidateStore()
kept_texts.register(
    "feedback_candidates",
    lambda doc_id: candidate_store.forget_document(doc_id),
    lambda tenant_id, subject: candidate_store.forget_person(tenant_id, subject),
)


def _without_personal_data(text: str) -> str:
    return guardrails.sanitize_text(text, redact_pii=True, block_injections=True, pii_policy="full_anonymization")[0]


def rated(trace_id: Optional[str], rating: str, comment: str, who: Caller) -> None:
    """Call it for every rating. A problem here never stops the feedback.

    The question comes from the trace. What the request says about it could be anything.
    """
    if not settings.feedback_candidates or not trace_id:
        return
    try:
        if rating != "down":
            return candidate_store.withdraw(trace_id, who)
        trace = trace_collector.get_trace(trace_id)
        if not trace or not trace.get("query") or trace["tenant_id"] != who.tenant_id:
            return
        if not set(trace["user_roles"]) <= set(who.roles):
            return  # this caller cannot have seen the answer
        documents = trace.get("retrieved_doc_ids") or []
        question, reason = _without_personal_data(trace["query"]), _without_personal_data(comment)
        candidate_store.add(trace_id, who, question, reason, documents, trace["user_roles"])
        # An erasure during these lines found nothing to delete yet, so look again
        for doc_id in retrieval_engine.missing_documents(documents):
            candidate_store.forget_document(doc_id)
    except Exception as error:
        print(f"[candidates] this rating was not kept: {type(error).__name__}")


# --- the person ---


def _safe(text: str) -> str:
    """A question could hold codes that move the cursor or hide text in the terminal."""
    return "".join(sign if sign.isprintable() or sign == "\n" else "?" for sign in text)


def _ask_for_question(number: int, candidate: Candidate, ask: Callable[[str], str]) -> Question:
    """Everything that a test question needs and that no program can know."""
    text = ask("The question, without personal data (Enter keeps it): ").strip() or candidate.wordings[0]
    expected = _choose(ask, "Should a correct system [a]nswer or [r]efuse? ", {"a": "answer", "r": "refuse"})
    kind, facts, evidence = "unanswerable", [], []
    if expected == "answer":
        kinds = {"s": "single_fact", "m": "multi_document"}
        kind = _choose(ask, "Is the answer in one [s]ingle place, or does it need [m]ore than one document? ", kinds)
    reference = ask("The correct answer: ").strip()
    if expected == "answer":
        given = ask("Facts that must be in it (; between facts, | between spellings of one fact): ")
        facts = [[option.strip() for option in fact.split("|") if option.strip()] for fact in given.split(";") if fact.strip()]
        while doc := ask("Evidence: id of the document, such as csf-2.0 (Enter: no more): ").strip():
            item = {"doc": doc, "quote": ask("The exact sentence in it: ").strip()}
            if kind == "multi_document":
                item["part"] = ask("Which part of the question does it answer (1, 2, ...)? ").strip()
            evidence.append(item)
    roles = ask(f"Roles of the user (Enter: {', '.join(candidate.roles)}): ").replace(",", " ").split() or candidate.roles
    return Question.model_validate(
        {
            "id": f"fb-{number:03d}", "type": kind, "group": f"feedback-{number:03d}", "question": text, "expected": expected,
            "reference_answer": reference, "key_facts": facts, "evidence": evidence, "user_roles": roles,
            "drafted_by": "person", "review": "candidate", "notes": f"From {candidate.count} bad ratings.",
        }
    )  # fmt: skip


def _check_with_corpus(question: Question) -> List[str]:
    return find_problems([question], load_corpus())


def review_candidates(
    store: CandidateStore,
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
    problems_of: Callable[[Question], List[str]] = _check_with_corpus,
) -> Dict[str, int]:
    """Shows one candidate after the other to a person. Saves after each decision."""
    waiting = store.groups()
    done = {"accepted": 0, "rejected": 0}
    for number, candidate in enumerate(waiting, start=1):
        shown = [f"\n{LINE}\nCandidate {number} of {len(waiting)}: {candidate.count} bad ratings, tenant {candidate.tenant_id}"]
        shown += ["\nQUESTION", *candidate.wordings[:5]]
        shown += ["\nWHAT THE USERS SAID", *(candidate.reasons[:5] or ["nothing"])]
        shown += ["\nDOCUMENTS THAT THE SEARCH FOUND", *(candidate.documents or ["none"])]
        show(_safe("\n".join(shown)))
        while True:
            options = {"a": "accept", "r": "reject", "s": "skip", "q": "quit"}
            decision = _choose(ask, "\n[a]ccept as a test question, [r]eject, [s]kip for now or [q]uit? ", options)
            if decision != "accept":
                break
            ids = [int(question.id[3:]) for question in store.accepted_questions()]
            try:
                question = _ask_for_question(max(ids, default=0) + 1, candidate, ask)
                problems = problems_of(question)
            except ValueError as error:
                problems = [str(error)]
            if not problems:
                store.accept(candidate, question)
                done["accepted"] += 1
                break
            show(_safe("This cannot be a test question yet:\n" + "\n".join(problems)))
        if decision == "quit":
            break
        if decision == "reject":
            store.reject(candidate)
            done["rejected"] += 1
    return {**done, "waiting": len(store.groups())}
