"""Does the app ask back when it should, and only then? The rules and a language model judge the same marked questions."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence

from app.agent.ask_back import MISSING_SUBJECT, SEVERAL_VERSIONS, TOO_GENERAL
from app.evaluation.dataset import EVALS_DIR, Question
from app.evaluation.scoring import bootstrap_mean

KINDS = (SEVERAL_VERSIONS, MISSING_SUBJECT, TOO_GENERAL)
MODEL_PROMPT = """A colleague asks an assistant for company documents a question. The search found passages in the documents below.

Is it clear what the colleague means? It is not clear if the question names no subject, or if it fits several of the documents and the answer depends on which one is meant.

QUESTION:
{question}

DOCUMENTS:
{titles}

Reply with one word: clear or unclear."""


class Marked(NamedTuple):
    id: str
    group: str
    question: str
    unclear: bool
    kind: str
    split: str  # the rules were written with "dev". "test" was used once. "real" are the questions of the evaluation set


def load_marked(real: Sequence[Question], path: Path = EVALS_DIR / "unclear_questions.jsonl") -> List[Marked]:
    marked = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for kind in ("unclear", "clear"):
            marked.append(Marked(f"{row['id']}-{kind}", row["id"], row[kind], kind == "unclear", row["kind"], row["split"]))
    return marked + [Marked(q.id, q.group, q.question, False, "", "real") for q in real]


def model_says_unclear(reply: str) -> bool:
    return "unclear" in reply.lower() or "not clear" in reply.lower()


def measure(
    marked: Sequence[Marked], search: Callable[[str], List[Dict[str, Any]]], rule: Callable[[str, List[Dict[str, Any]]], Any],
    ask: Optional[Callable[[str], str]] = None, log: Callable[[str], None] = print,
) -> List[Dict[str, Any]]:  # fmt: skip
    rows = []
    for number, item in enumerate(marked, start=1):
        passages = search(item.question)
        back = rule(item.question, passages)
        titles = "\n".join(f"- {title}" for title in dict.fromkeys(p["title"] for p in passages)) or "- none"
        reply = ask(MODEL_PROMPT.format(question=item.question, titles=titles)) if ask else ""
        rows.append({**item._asdict(), "rules": bool(back), "reason": back.reason if back else "", "model": model_says_unclear(reply)})
        if number % 20 == 0 or number == len(marked):
            log(f"{number}/{len(marked)} questions")
    return rows


def _share(part: int, whole: int) -> str:
    return f"{part} of {whole} ({100 * part / whole:.0f} %)" if whole else "–"


def _rate(rows: Sequence[Dict[str, Any]], way: str) -> str:
    if not rows:
        return "–"
    found = bootstrap_mean({row["id"]: float(row[way]) for row in rows}, {row["id"]: row["group"] for row in rows})
    return f"{sum(row[way] for row in rows)} of {len(rows)} ({100 * found.low:.0f} to {100 * found.high:.0f} %)"


def unclear_report(rows: Sequence[Dict[str, Any]], model: str) -> str:
    pairs = len({row["group"] for row in rows if row["split"] != "real"})
    real = [row for row in rows if row["split"] == "real"]
    lines = [
        "# When Should the App Ask Back?",
        "",
        f"Measured with `scripts/evaluate.py unclear`. An AI wrote {pairs} pairs of questions: one with several meanings, and the same "
        f"one made clear. The {len(real)} questions of `dev` and `tools` name what they mean, so asking back would be wrong there. The "
        "rules were written with one half of the pairs. The other half was used once, for this table.",
        "",
        "| Who decides | Pairs | Unclear questions found (recall) | Really unclear when it asks (precision) | Clear twins with a wrong question back |",
        "| :-- | :-- | :-- | :-- | :-- |",
    ]
    for way, title in (("rules", "The rules of the app"), ("model", f"`{model}`")):
        for split, name in (("dev", "used for writing the rules"), ("test", "kept back")):
            part = [row for row in rows if row["split"] == split]
            unclear, clear = ([row for row in part if row["unclear"] is wanted] for wanted in (True, False))
            asked = [row for row in part if row[way]]
            precision = _share(sum(row["unclear"] for row in asked), len(asked))
            lines.append(f"| {title} | {name} | {_rate(unclear, way)} | {precision} | {_rate(clear, way)} |")
    lines += [
        "",
        "| Who decides | Real questions with a wrong question back |",
        "| :-- | :-- |",
        f"| The rules of the app | {_rate(real, 'rules')} |",
        f"| `{model}` | {_rate(real, 'model')} |",
        "",
        "## By kind (all pairs)",
        "",
        "| Kind of unclear question | Found by the rules | Found by the model |",
        "| :-- | --: | --: |",
    ]
    for kind in KINDS:
        found = [row for row in rows if row["unclear"] and row["kind"] == kind]
        lines.append(f"| {kind} | {_share(sum(r['rules'] for r in found), len(found))} | {_share(sum(r['model'] for r in found), len(found))} |")
    reasons = Counter(row["reason"] for row in rows if row["rules"] and not row["unclear"])
    lines += [
        "",
        "Wrong questions back by rule: " + (", ".join(f"{reason} {count}" for reason, count in reasons.items()) or "none") + ".",
        "",
        "## How far to trust this",
        "",
        "- The same AI wrote the pairs and the rules, and it knew all pairs. So the half that was kept back is easier than questions "
        "of real users, above all for the list of vague words. Real traffic would show the true recall.",
        "- The questions of the evaluation set are clear on purpose. Real users ask less clearly.",
        "- The prompt for the model was written once and was not improved, and the model is small. So this does not show that no "
        "model can do it.",
        "- The versions are found by the titles of the documents. Two versions with titles that have nothing in common are missed.",
        "",
    ]
    return "\n".join(lines)
