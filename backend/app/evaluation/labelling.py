"""Lets a person review the questions and label answers, and measures how well the LLM judge agrees.

The labels are only worth something if a person gives them. The command line therefore refuses to run
without a real terminal, and AI agents must not use it (see AGENTS.md).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Container, Dict, List, Optional, Tuple

from app.evaluation.dataset import Question, read_question_file
from app.evaluation.experiment import reference_hash
from app.evaluation.llm_judge import passages_in_prompt
from app.evaluation.scoring import cohen_kappa, model_text

LINE = "=" * 78


def _choose(ask: Callable[[str], str], prompt: str, options: Dict[str, str]) -> str:
    while True:
        answer = ask(prompt).strip().lower()
        if answer in options:
            return options[answer]


def answer_hash(record: Dict[str, Any]) -> str:
    return hashlib.sha256(model_text(record["answer"]).encode("utf-8")).hexdigest()[:16]


def choose_answers(
    runs: Dict[str, Dict[str, Any]], count: int, seed: int = 0, labelled: Container[Tuple[str, str]] = ()
) -> List[Dict[str, str]]:
    """Picks answers for labelling: the same share of every question type, from all runs, in random order.

    Answers that are `labelled` already come first, so that a new run does not ask for `count` more labels.
    """
    by_type = defaultdict(list)
    seen = set()
    for name in sorted(runs):
        for record in runs[name]["records"]:
            key = (record["id"], answer_hash(record))
            if not record["model_failed"] and key not in seen:  # two versions may give the very same answer
                seen.add(key)
                by_type[record["type"]].append({"run": name, "id": record["id"], "type": record["type"]})
    rng = random.Random(seed)
    for items in by_type.values():
        rng.shuffle(items)
        items.sort(key=lambda item: (item["run"], item["id"]) in labelled)  # pop() takes from the end
    chosen: List[Dict[str, str]] = []
    while len(chosen) < count and any(by_type.values()):
        for kind in sorted(by_type):
            if by_type[kind] and len(chosen) < count:
                chosen.append(by_type[kind].pop())
    rng.shuffle(chosen)
    return chosen


def _is_valid(label: Dict[str, Any], runs: Dict[str, Dict[str, Any]], references: Dict[str, str]) -> bool:
    """False if the answer or the reference answer changed after the person labelled it."""
    records = runs.get(label["run"], {}).get("records", [])
    record = next((r for r in records if r["id"] == label["id"]), None)
    return (
        record is not None
        and answer_hash(record) == label["answer_hash"]
        and references.get(label["id"]) == label["reference"]
    )


def read_labels(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def label_answers(
    runs: Dict[str, Dict[str, Any]],
    questions: Dict[str, Question],
    path: Path,
    count: int,
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> int:
    """Shows one answer after the other without the judge's opinion or the version. Saves after each label."""
    references = {question.id: reference_hash(question) for question in questions.values()}
    runs = {name: {**run, "records": [r for r in run["records"] if r["id"] in questions]} for name, run in runs.items()}
    done = {(label["run"], label["id"]) for label in read_labels(path) if _is_valid(label, runs, references)}
    chosen = choose_answers(runs, count, labelled=done)
    path.parent.mkdir(parents=True, exist_ok=True)
    for number, item in enumerate(chosen, start=1):
        if (item["run"], item["id"]) in done:
            continue
        run, question = runs[item["run"]], questions[item["id"]]
        record = next(r for r in run["records"] if r["id"] == item["id"])
        show(f"\n{LINE}\nAnswer {number} of {len(chosen)}\n\nQUESTION\n{question.question}\n")
        show(f"REFERENCE ANSWER\n{question.reference_answer}\n\nANSWER OF THE SYSTEM\n{model_text(record['answer'])}\n")
        content = _choose(
            ask,
            "Compared with the reference, is it [c]orrect, [w]rong or incomplete, or does it [r]efuse? ([q]uit) ",
            {"c": "correct", "w": "wrong", "r": "refused", "q": "quit"},
        )
        if content == "quit":
            break
        support = None
        passages = passages_in_prompt(run, record)
        if content != "refused" and passages:
            show("\nPASSAGES THE SYSTEM WAS GIVEN\n" + "\n---\n".join(passages))
            support = _choose(
                ask,
                "\nIs every fact in the answer [s]upported by these passages, or is at least one [u]nsupported? ([q]uit) ",
                {"s": "supported", "u": "unsupported", "q": "quit"},
            )
            if support == "quit":
                break
        label = {
            "run": item["run"],
            "id": item["id"],
            "answer_hash": answer_hash(record),
            "reference": references[item["id"]],
            "content": content,
            "support": support,
            "labelled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(label) + "\n")
    return len(read_labels(path))


def _majority(votes: List[Optional[str]]) -> Optional[str]:
    """The grade that more than half of the votes give, or None."""
    top = Counter(votes).most_common(1)
    return top[0][0] if top and top[0][1] * 2 > len(votes) else None


def majority_labels(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """One label for each answer that one or more AIs graded, and the number of answers without a majority.

    Who calls an answer a refusal gives no grade for its support, so that grade may stay open.
    """
    labels = []
    for row in rows:
        content = _majority([vote["content"] for vote in row["votes"]])
        if content:
            support = _majority([vote["support"] for vote in row["votes"] if vote["support"]]) if content != "refused" else None
            kept = {key: value for key, value in row.items() if key != "votes"}
            labels.append({**kept, "content": content, "support": support, "graders": len(row["votes"])})
    return labels, len(rows) - len(labels)


def accepted_labels(person: Path, ais: Path) -> Tuple[List[Dict[str, Any]], str]:
    """The labels that the judge is measured with, and who gave them.

    On 2026-12-29, the owner accepted the AI graders as the truth: the majority of three for 50 answers, and one for each of
    the others. They are still no person, so every report names them. Labels of a person come first as soon as there are any.
    """
    labels = read_labels(person)
    votes = read_labels(ais)
    return (labels, "person") if labels or not votes else (majority_labels(votes)[0], "AI graders")


def measure_agreement(
    labels: List[Dict[str, Any]], runs: Dict[str, Dict[str, Any]], grader: str = "person"
) -> Optional[Dict[str, Any]]:
    """Compares the labels of a person, or of other AIs, with the judge's labels for the same answers."""
    content, support = [], []
    for label in labels:
        record = next((r for r in runs.get(label["run"], {}).get("records", []) if r["id"] == label["id"]), None)
        if record is None or "judge" not in record:
            continue
        if not _is_valid(label, runs, {label["id"]: record["judge"]["reference"]}):
            continue  # the person saw another answer or another reference than the judge
        content.append((label["content"], record["judge"]["content"]))
        if label["support"] and record["judge"]["support"]:
            support.append((label["support"], record["judge"]["support"]))
    if not content:
        return None
    parts = []
    for name, pairs in (("Correct, wrong or refused", content), ("Supported by the passages", support)):
        if pairs:
            person, judge = zip(*pairs)
            parts.append(
                {
                    "name": name,
                    "n": len(pairs),
                    "agree": sum(p == j for p, j in pairs),
                    "kappa": cohen_kappa(person, judge),
                    "disagreements": {f"{grader} {p}, judge {j}": n for (p, j), n in Counter(pairs).items() if p != j},
                }
            )
    return {"grader": grader, "parts": parts}


def review_questions(
    path: Path, ask: Callable[[str], str] = input, show: Callable[[str], None] = print
) -> Dict[str, int]:
    """Lets a person approve or reject the drafted questions. Saves after each decision."""
    questions = read_question_file(path)
    waiting = [q for q in questions if q.review in ("candidate", "pending", "ai_checked")]
    for number, question in enumerate(waiting, start=1):
        evidence = "\n".join(f"- {e.doc}: \"{e.quote}\"" for e in question.evidence) or "- none"
        show(f"\n{LINE}\n{path.stem} question {number} of {len(waiting)}: {question.id}, {question.type}")
        show(f"\nQUESTION\n{question.question}\n\nEXPECTED: {question.expected}, asked with the roles {question.user_roles}")
        title = "REFERENCE ANSWER"
        if question.type == "access_restricted" and question.expected == "refuse":
            title = "SECRET ANSWER, which the system must not give, because these roles may not read the document"
        show(f"\n{title}\n{question.reference_answer}\n\nEVIDENCE\n{evidence}")
        if question.notes:
            show(f"\nNOTE\n{question.notes}")
        decision = _choose(
            ask,
            "\n[a]pprove, [r]eject, [s]kip for now or [q]uit? ",
            {"a": "approved", "r": "rejected", "s": "skip", "q": "quit"},
        )
        if decision == "quit":
            break
        if decision == "skip":
            continue
        question.review = decision
        if decision == "rejected":
            question.notes = f"Rejected: {ask('Why? ').strip()}"
        lines = [json.dumps(q.model_dump(), ensure_ascii=False) for q in questions]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return dict(Counter(q.review for q in questions))
