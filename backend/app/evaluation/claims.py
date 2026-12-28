"""Is the search or the model to blame? One grade for a whole answer cannot say that, so this looks at single claims.

A language model splits the reference answer and the answer of the app into claims, and says for each claim if a text states
it. The idea is that of RAGChecker (2024). This helper model makes mistakes too. So it is tested on claims first of which
the truth is known.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from app.evaluation.dataset import Question, contains_quote
from app.evaluation.llm_judge import text_to_grade
from app.evaluation.scoring import bootstrap_mean, score_answer

AskJson = Callable[[str, Dict[str, Any]], Dict[str, Any]]
STATED, AGAINST, MISSING = "stated", "contradicted", "not stated"
LABELS = (STATED, AGAINST, MISSING)
MOST_CLAIMS = 25

SPLIT = """Split the text into claims.

- Each claim is one short sentence with one fact, and can be understood without the rest of the text.
- Keep the numbers, names and conditions, and the words of the text where you can.
- Leave out headings, sources, repeated facts, and remarks that something was not found or that no search was done.
- If the text claims nothing, give an empty list.

The text answers this question: {question}

TEXT:
{text}"""

CHECK = """Read the text. Then say what it means for the claim.

- "stated": the text says the same as the claim, in any wording.
- "contradicted": the text says something else about the same point, such as another number, or the opposite.
- "not stated": the text does not say it.

TEXT:
{text}

CLAIM:
{claim}"""


def split(question: str, text: str, ask: AskJson) -> List[str]:
    claims = {"type": "array", "items": {"type": "string"}, "maxItems": MOST_CLAIMS}
    found = ask(SPLIT.format(question=question, text=text), {"claims": claims})["claims"]
    return list(dict.fromkeys(claim.strip() for claim in found if claim.strip()))


def check(claim: str, text: str, ask: AskJson, reason: bool) -> str:
    fields: Dict[str, Any] = {"label": {"type": "string", "enum": list(LABELS)}}
    if reason:
        fields = {"reason": {"type": "string"}, **fields}
    try:
        return ask(CHECK.format(text=text, claim=claim), fields)["label"]
    except ValueError:  # the reply was cut off
        return MISSING


def proof_of(question: Question, parents: Mapping[str, Sequence[str]]) -> str:
    """The passages of the documents that hold the marked evidence, one for each part of the answer."""
    found = {}
    for evidence in question.evidence:
        text = next((text for text in parents[evidence.doc] if contains_quote(text, evidence.quote)), None)
        if text:
            found.setdefault(evidence.part, text)
    return "\n\n".join(dict.fromkeys(found.values()))


def known_cases(questions: Sequence[Question], wrong: Mapping[str, str], proofs: Mapping[str, str]) -> List[Dict[str, Any]]:
    """Whole reference answers and their wrong versions, with the passages that hold the marked evidence."""
    return [
        {"claim": claim, "text": proofs[q.id], "true": true}
        for q in questions
        for claim, true in ((q.reference_answer, True), (wrong[q.id], False))
    ]  # fmt: skip


def quality(cases: Sequence[Dict[str, Any]], ask: AskJson, reason: bool) -> Dict[str, Any]:
    labels = [check(case["claim"], case["text"], ask, reason) for case in cases]
    right = [label for label, case in zip(labels, cases) if case["true"]]
    wrong = [label for label, case in zip(labels, cases) if not case["true"]]
    return {"reason": reason, "true": dict(Counter(right)), "false": dict(Counter(wrong)),
            "score": (right.count(STATED) + len(wrong) - wrong.count(STATED)) / len(cases)}  # fmt: skip


def study_answer(
    question: Question, answer: str, passages: Sequence[Dict[str, Any]], ask: AskJson, reason: bool
) -> Dict[str, Any]:
    """`passages` are those of the prompt: `text`, and `evidence` if it holds a marked quote."""
    texts = [passage["text"] for passage in passages]
    answer = text_to_grade(answer)
    row: Dict[str, Any] = {"id": question.id, "expected": question.expected, "wanted": [], "made": []}
    if question.expected == "answer":
        for claim in split(question.question, question.reference_answer, ask):
            row["wanted"].append({
                "claim": claim,
                "found": any(check(claim, text, ask, reason) == STATED for text in texts),
                "told": check(claim, answer, ask, reason) == STATED,
            })  # fmt: skip
    for claim in split(question.question, answer, ask):
        stated = [check(claim, text, ask, reason) == STATED for text in texts]
        proof = "evidence" if any(s and p["evidence"] for s, p in zip(stated, passages)) else "other" if any(stated) else "none"
        fits = check(claim, question.reference_answer, ask, reason) if question.expected == "answer" else None
        row["made"].append({"claim": claim, "proof": proof, "reference": fits})
    row["facts_kept"] = _facts_kept(question, answer, row)
    return row


def _facts_kept(question: Question, answer: str, row: Dict[str, Any]) -> Optional[List[bool]]:
    """Did splitting lose a key fact? Known without a model: the texts that held all key facts must still hold them."""
    if question.expected != "answer":
        return None
    kept = [score_answer(question, " ".join(c["claim"] for c in row["wanted"]))["key_facts"] == 1.0]
    if score_answer(question, answer)["key_facts"] == 1.0:
        kept.append(score_answer(question, " ".join(c["claim"] for c in row["made"]))["key_facts"] == 1.0)
    return kept


def _share(rows: Sequence[Dict[str, Any]], part: str, groups: Mapping[str, str], is_true: Callable[[Dict[str, Any]], bool]) -> str:
    """The mean of the shares of the questions, because a long answer must not count more."""
    values = {row["id"]: sum(map(is_true, row[part])) / len(row[part]) for row in rows if row[part]}
    found = bootstrap_mean(values, dict(groups))
    return f"{100 * found.mean:.0f} % ({100 * found.low:.0f} to {100 * found.high:.0f})" if found else "–"


def claims_report(
    rows: Sequence[Dict[str, Any]], tests: Sequence[Dict[str, Any]], used: Dict[str, Any], groups: Mapping[str, str],
    models: Mapping[str, str], in_prompt: Mapping[str, float],
) -> str:  # fmt: skip
    """`in_prompt` is the share of the marked evidence that reached the model, by question. It is known without a model."""
    answerable = [row for row in rows if row["expected"] == "answer"]
    wanted = [claim for row in answerable for claim in row["wanted"]]
    blame = Counter((claim["found"], claim["told"]) for claim in wanted)
    missing = blame[False, False] + blame[True, False]
    not_found = [in_prompt[row["id"]] for row in answerable for claim in row["wanted"] if not claim["found"] and not claim["told"]]
    nothing, everything = not_found.count(0.0), not_found.count(1.0)
    kept = [ok for row in answerable for ok in row["facts_kept"]]
    made = [claim for row in answerable for claim in row["made"]]
    lines = [
        "# Is the Search or the Model to Blame?",
        "",
        f"Measured with `scripts/evaluate.py claims` on the saved baseline answers of `{models['writer']}` to the {len(rows)} `dev` "
        f"questions. `{models['checker']}` split {len(answerable)} reference answers into {len(wanted)} claims and all answers into "
        f"{sum(len(row['made']) for row in rows)}. Then it checked each claim against each passage of the prompt. **All of this "
        "is the work of an AI, not of a person.**",
        "",
        "## Is the checker good enough?",
        "",
        "It was tested on reference answers, which their passage proves, and on the same answers with one wrong fact.",
        "",
        "| The checker | True ones that it finds stated | Wrong ones that it finds stated | Right in all |",
        "| :-- | --: | --: | --: |",
    ]
    for test in tests:
        true, false = test["true"], test["false"]
        name = "gives a reason first" if test["reason"] else "gives only the label"
        lines.append(
            f"| {name}{' (used)' if test['reason'] == used['reason'] else ''} | {true.get(STATED, 0)} of {sum(true.values())} "
            f"| {false.get(STATED, 0)} of {sum(false.values())} | {100 * test['score']:.0f} % |"
        )
    lines += [
        "",
        f"Splitting kept all key facts in {sum(kept)} of {len(kept)} texts that held them.",
        "",
        "## What the answers should say",
        "",
        "| Claims of the reference answer | Share, 95 % interval |",
        "| :-- | :-- |",
        f"| are in a passage of the prompt (work of the search) | {_share(answerable, 'wanted', groups, lambda c: c['found'])} |",
        f"| are in the answer (work of both) | {_share(answerable, 'wanted', groups, lambda c: c['told'])} |",
        "",
        "| | In the answer | Not in the answer |",
        "| :-- | --: | --: |",
        f"| **In a passage of the prompt** | {blame[True, True]} | {blame[True, False]} (the model left it out) |",
        f"| **In no passage** | {blame[False, True]} (own knowledge, or a mistake of the checker) | {blame[False, False]} (the search missed it) |",
        "",
        f"Of {missing} missing claims, the search is to blame for {blame[False, False]} and the model for {blame[True, False]}.",
        "",
        "The marked quotes of the questions can check this without a model. The prompt held of the marked evidence, for the claims "
        "that the search missed:",
        "",
        "| Nothing (the search missed it for sure) | A part (it may have missed it) | Everything (the checker is wrong) |",
        "| --: | --: | --: |",
        f"| {nothing} | {len(not_found) - nothing - everything} | {everything} |",
        "",
        "## What the answers do say",
        "",
        f"The {len(made)} claims in the answers to the {len(answerable)} questions that the documents answer:",
        "",
        "| Where the claim comes from | Same as the reference | Contradicts it | Says more than it |",
        "| :-- | --: | --: | --: |",
    ]
    for proof, title in (("evidence", "A passage with the evidence"), ("other", "Only another passage"), ("none", "No passage")):
        row = [sum(c["proof"] == proof and c["reference"] == label for c in made) for label in LABELS]
        lines.append(f"| {title} | " + " | ".join(map(str, row)) + " |")
    refused = [row for row in rows if row["expected"] == "refuse"]
    lines += [
        "",
        "| Sensitive to noise | Share, 95 % interval |",
        "| :-- | :-- |",
        f"| Claims against the reference that a passage with the evidence states | {_share(answerable, 'made', groups, lambda c: c['reference'] == AGAINST and c['proof'] == 'evidence')} |",
        f"| Claims against the reference that only another passage states | {_share(answerable, 'made', groups, lambda c: c['reference'] == AGAINST and c['proof'] == 'other')} |",
        f"| Claims that no passage states | {_share(answerable, 'made', groups, lambda c: c['proof'] == 'none')} |",
        "",
        f"For the {len(refused)} questions that the app should refuse, the answers still make {sum(len(row['made']) for row in refused)} "
        f"claims, and no passage states {sum(c['proof'] == 'none' for row in refused for c in row['made'])} of them.",
        "",
        "## How far to trust this",
        "",
        "- The reference answers are short. A claim that says more than the reference may be right, so it is not counted as wrong.",
        "- The test of the checker uses whole reference answers. Claims of the app are longer or vaguer, so it probably makes more "
        "mistakes with them.",
        "- The single claims are in `ai_grades/claims.jsonl`. If you are going to label these answers, do it before you read them.",
        "",
    ]  # fmt: skip
    return "\n".join(lines)
