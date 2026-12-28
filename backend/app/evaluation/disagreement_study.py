"""How good is the check for documents that state different values (guardrails/disagreement.py)?

The marked pairs come from an AI and not from a person. The rules were chosen with the "dev" facts only.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from app.guardrails.disagreement import SIMILAR, Embed, different_units, find_disagreements, may_disagree, similarities

ALL, WITH_MODEL = "all steps", "all steps, and a model for entailment sees a contradiction"
STEPS = ("same unit, no value in common", "and no other level or limit", ALL, WITH_MODEL)
# One question for each marked fact, written by an AI. The search has to find both documents before the check can help.
QUESTIONS = {
    "number of functions": "How many Functions does the NIST Cybersecurity Framework have?",
    "password length": "What is the minimum length of a password?",
    "failed biometric attempts": "How many failed attempts in a row may a biometric system allow?",
    "time until a new login": "After how much time does a user have to log in again at AAL2?",
    "codes sent by post": "How long is a confirmation code valid that was sent by post?",
    "codes sent by email": "How long is a confirmation code valid that was sent by email?",
}


def judge_pairs(
    rows: Sequence[Mapping[str, Any]], embed: Embed, contradiction: Optional[Callable[[list], Sequence[float]]] = None
) -> List[Dict[str, Any]]:
    pairs = [tuple(row["sentences"]) for row in rows]
    contradictions = contradiction(pairs) if contradiction else [0.0] * len(pairs)
    judged = []
    for row, pair, similarity, against in zip(rows, pairs, similarities(pairs, embed), contradictions):
        rules = may_disagree(*pair)
        every = rules and similarity >= SIMILAR
        steps = dict(zip(STEPS, (bool(different_units(*pair)), rules, every, every and against >= 0.5)))
        judged.append({"split": row["split"], "disagree": row["disagree"], "about": row["about"], "steps": steps})
    return judged


def summary(judged: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    true = [one for one in judged if one["disagree"]]
    result = {}
    for step in STEPS:
        flagged = [one for one in judged if one["steps"][step]]
        right = [one for one in flagged if one["disagree"]]
        result[step] = {
            "flags": len(flagged), "right": len(right), "true": len(true),
            "found_facts": sorted({one["about"] for one in right}), "facts": len({one["about"] for one in true}),
        }  # fmt: skip
    return result


def saved_questions(run: Mapping[str, Any], embed: Embed) -> Dict[str, Any]:
    """The check on all passages that the search found for the usual questions."""
    with_hint, several = [], 0
    for record in run["records"]:
        passages = [{"doc_id": one["doc"], "content": run["passages"][one["chunk"]]["text"]} for one in record["retrieved"]]
        several += len({one["doc_id"] for one in passages}) > 1
        if find_disagreements(passages, embed):
            with_hint.append(record["id"])
    return {"questions": len(run["records"]), "several_documents": several, "with_hint": with_hint}


def asked_question(about: str, passages: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], embed: Embed) -> Dict:
    """Did the search find both documents, and is a hint about the right thing?"""
    marked = {frozenset(row["sentences"]) for row in rows if row["disagree"] and row["about"] == about}
    documents = {frozenset(row["documents"]) for row in rows if row["disagree"] and row["about"] == about}
    found = find_disagreements(passages, embed)
    return {
        "about": about,
        "both": any(pair <= {one["doc_id"] for one in passages} for pair in documents),
        "hints": len(found),
        "right": sum(frozenset({one.first.sentence, one.second.sentence}) in marked for one in found),
        "pairs": [(one.first.sentence, one.second.sentence) for one in found],
    }


def disagreement_report(
    rows: Sequence[Mapping[str, Any]],
    judged: Sequence[Mapping[str, Any]],
    saved: Mapping[str, Any],
    asked: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        "# Does the App Notice That Two Documents Disagree?",
        "",
        "The corpus holds old and new versions of the same NIST rules, and some values changed. The check compares sentences "
        "of different documents that hold a value with the same unit, and shows the most similar ones to the user.",
        "",
        "**The marks come from an AI (Claude Opus 5.6), not from a person.** A script collected "
        f"{len(rows)} pairs of sentences with different values for the same unit, and the AI marked "
        f"{sum(row['disagree'] for row in rows)} of them as a real disagreement. The rules were chosen with the `dev` pairs. "
        "The `test` pairs are about other facts and were used once, at the end.",
        "",
    ]
    for split in ("dev", "test"):
        half = [one for one in judged if one["split"] == split]
        if not half:
            continue
        lines += [
            f"## Marked pairs, `{split}` ({len(half)} pairs)",
            "",
            "| Steps of the check | Flagged | Right | Precision | Recall | Facts found |",
            "| :-- | --: | --: | --: | --: | --: |",
        ]
        for step, one in summary(half).items():
            precision = f"{one['right'] / one['flags']:.0%}" if one["flags"] else "-"
            recall = f"{one['right'] / one['true']:.0%}" if one["true"] else "-"
            lines.append(
                f"| {step} | {one['flags']} | {one['right']} | {precision} | {recall} | "
                f"{len(one['found_facts'])} of {one['facts']} |"
            )
        lines.append("")
    lines += [
        "One fact often stands in several sentences, so a fact counts as found if one of its pairs is flagged.",
        "",
        "## Real questions",
        "",
        f"- The {saved['questions']} usual `dev` questions: {len(saved['with_hint'])} would show a hint. "
        f"{saved.get('several_documents', 0)} of them got passages from more than one document, but these rarely talk about "
        "the same value.",
    ]
    if asked:
        lines += [
            f"- One new question for each marked fact ({len(asked)}, written by an AI), asked with the real search:",
            "",
            "| Fact | Both documents were found | Hints | Hints about this fact |",
            "| :-- | :-- | --: | --: |",
        ]
        lines += [f"| {one['about']} | {'yes' if one['both'] else 'no'} | {one['hints']} | {one['right']} |" for one in asked]
    return "\n".join([*lines, "", "## What this means", "", *_meaning(rows, judged, asked)]) + "\n"


def _meaning(rows: Sequence[Mapping], judged: Sequence[Mapping], asked: Sequence[Mapping]) -> List[str]:
    facts = Counter(row["about"] for row in rows if row["disagree"] and row["split"] == "dev")
    about, pairs = facts.most_common(1)[0]
    lines = []
    if test := [one for one in judged if one["split"] == "test"]:
        dev, unseen = (summary(half)[ALL] for half in ([one for one in judged if one["split"] == "dev"], test))
        lines += [
            f"- **The rules did not hold on new facts.** {dev['right']} of {dev['flags']} flags were right on `dev`, and "
            f"{unseen['right']} of {unseen['flags']} on `test`. {pairs} of the {sum(facts.values())} true `dev` pairs are "
            f"about one fact ({about}), so the limit for the similarity fits that fact. It was not changed after this result.",
            "- Most wrong flags compare different things that are counted in the same unit, such as two kinds of timeouts. "
            "Similar sentences are not always about the same thing.",
        ]
    lines += [
        "- A model for entailment was tried as a last step. It removes many right flags too, so the app does not use it.",
        "- In use, the check only sees the few passages of one question, so it is much quieter than in this table. "
        f"The {len(asked)} questions about marked facts got {sum(one['hints'] for one in asked)} hints, "
        f"{sum(one['right'] for one in asked)} of them about the fact in the question.",
        "- So the check is off by default (`DISAGREEMENT_CHECK=true` turns it on), it changes no answer, and the note shows "
        "both sentences, because only a reader can decide.",
    ]
    return lines
