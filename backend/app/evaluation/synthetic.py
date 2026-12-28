"""Writes test questions from the documents and throws bad ones away.

A new project has no users and so no real questions. A language model can write some, but many are bad: their answer is not
in the passage, they ask about "the text above", or they give the answer away. Filters look for that. Nobody knows how good
a filter is before it was tried on questions of which the truth is known, so this is measured first.

No filter uses the search of the app. It would keep only the questions that the search already finds.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence

from app.evaluation.dataset import Evidence, Question, contains_quote, normalize
from app.evaluation.scoring import bootstrap_mean
from app.evaluation.stability import change_question

Ask = Callable[[str], str]
AskJson = Callable[[str, Dict[str, Any]], Dict[str, Any]]
TOO_SIMILAR = 0.9  # cosine of the two questions, fixed before looking at any result
NOT_THERE = "NOT IN THE PASSAGE"


class Draft(NamedTuple):
    question: str
    answer: str
    quote: str
    passage: str
    doc: str
    title: str = ""


WRITE = """Write one question that a colleague could ask an assistant for company documents.

- The passage below answers it completely. The colleague does not have the passage and does not know that it exists.
- Ask for one fact that matters at work. Do not mention a passage, text, section, table or figure.
- Name the subject, so that the question is clear without the passage. Use your own words, not those of the passage.
- The answer is one short sentence.
- The quote is the sentence of the passage that proves the answer, copied word for word.

TITLE OF THE DOCUMENT: {title}

PASSAGE:
{passage}"""

ANSWER = """Answer the question in one short sentence. Use only the passage.
If the passage does not answer it, or if the question is not clear, write exactly: """ + NOT_THERE + """

PASSAGE:
{passage}

QUESTION:
{question}"""

SAME = """Do the two answers give the same facts for the question? Ignore the wording and extra details.

QUESTION:
{question}

ANSWER 1:
{first}

ANSWER 2:
{second}"""

POINTS_AT_TEXT_RE = re.compile(
    r"\b(?:the|this|that|these|given|following|provided) (?:\w+ )?(?:passage|text|excerpt|section|paragraph|table|figure|"
    r"sentence|extract|snippet|chapter|appendix)s?\b|\b(?:above|below)\b|\b(?:mentioned|described|listed|stated) here\b",
    re.IGNORECASE,
)
SMALL_WORDS = frozenset("a an the of to in on for and or is are be by with at from as it its that this must should may can not no".split())


def _words(text: str) -> List[str]:
    return [word for word in re.findall(r"\w+", normalize(text)) if word not in SMALL_WORDS]


# --- the filters that are rules ---


def bad_quote(draft: Draft) -> bool:
    return not 20 <= len(draft.quote) <= 400 or not contains_quote(draft.passage, draft.quote)


def points_at_text(draft: Draft) -> bool:
    return bool(POINTS_AT_TEXT_RE.search(draft.question))


def gives_answer_away(draft: Draft) -> bool:
    answer, question = set(_words(draft.answer)), set(_words(draft.question))
    return bool(answer) and len(answer & question) >= 0.8 * len(answer)


RULES: Dict[str, Callable[[Draft], bool]] = {
    "the quote is not in the passage": bad_quote,
    "it points at a text that the user does not see": points_at_text,
    "it gives the answer away": gives_answer_away,
}
COPY, NO_ANSWER = "it repeats another question", "another model finds another answer or none"
FILTERS = (*RULES, COPY, NO_ANSWER)

Similarity = Callable[[Sequence[str], Sequence[str]], List[List[float]]]


def judge(drafts: Sequence[Draft], known: Sequence[Sequence[str]], similarity: Similarity, answer: Ask, same: AskJson) -> List[Optional[str]]:
    """The first filter that rejects each draft, or None for a good one. `known` holds other questions for each draft.

    `answer` and `same` are different models, and a small graphics card holds only one of them. So all answers come first.
    """
    verdicts: List[Optional[str]] = []
    for draft, others in zip(drafts, known):
        verdict = next((name for name, is_bad in RULES.items() if is_bad(draft)), None)
        if verdict is None and others and max(similarity([draft.question], others)[0]) >= TOO_SIMILAR:
            verdict = COPY
        verdicts.append(verdict)
    left = [place for place, verdict in enumerate(verdicts) if verdict is None]
    given = {p: answer(ANSWER.format(passage=drafts[p].passage, question=drafts[p].question)) for p in left}
    for place, text in given.items():
        draft = drafts[place]
        if normalize(NOT_THERE) in normalize(text):
            verdicts[place] = NO_ANSWER
            continue
        fields = {"reason": {"type": "string"}, "label": {"type": "string", "enum": ["same", "different"]}}
        try:
            label = same(SAME.format(question=draft.question, first=draft.answer, second=text), fields)["label"]
        except ValueError:  # the reply was cut off
            label = "different"
        if label != "same":
            verdicts[place] = NO_ANSWER
    return verdicts


# --- questions with a known truth ---

GOOD = "good"
POINTERS = ("According to the passage above, {}", "{} Use the following section.", "Looking at this table: {}", "{} Answer as stated here.")


def _small(question: str) -> str:
    return question[0].lower() + question[1:]


def known_drafts(good: Sequence[Draft], wrong: Sequence[str]) -> Dict[str, List[Draft]]:
    """`wrong` holds a wrong answer for each good question. The other bad ones are made by rules."""
    count = len(good)
    moved = [good[(place + count // 2) % count] for place in range(count)]
    return {
        GOOD: list(good),
        "wrong answer": [draft._replace(answer=answer) for draft, answer in zip(good, wrong)],
        "passage of another question": [d._replace(passage=o.passage, quote=o.quote, doc=o.doc) for d, o in zip(good, moved)],
        "points at a text": [d._replace(question=POINTERS[n % len(POINTERS)].format(_small(d.question) if n % 4 in (0, 2) else d.question)) for n, d in enumerate(good)],
        "answer in the question": [d._replace(question=f"{d.question} Is it right that {_small(d.answer)}") for d in good],
        "cut off": [d._replace(question=" ".join(d.question.split()[:4]) + "?") for d in good],
        "copy with typos": [d._replace(question=(change_question("two typos", d.question, 0) or change_question("one typo", d.question, 0)).text) for d in good],
    }  # fmt: skip


def measure_filters(cases: Mapping[str, Sequence[Draft]], similarity: Similarity, answer: Ask, same: AskJson) -> Dict[str, List[Optional[str]]]:
    """A copy is compared with all good questions, every other draft with those of the others."""
    originals = [draft.question for draft in cases[GOOD]]
    drafts, known = [], []
    for kind, items in cases.items():
        for place, draft in enumerate(items):
            drafts.append(draft)
            known.append(originals if kind == "copy with typos" else originals[:place] + originals[place + 1:])
    verdicts = iter(judge(drafts, known, similarity, answer, same))
    return {kind: [next(verdicts) for _ in items] for kind, items in cases.items()}


# --- writing ---


def choose_passages(passages: Sequence[Draft], count: int, seed: int = 0) -> List[Draft]:
    """Takes turns between the documents, so that the longest ones do not give most of the questions."""
    rng, by_doc = random.Random(seed), {}
    for item in passages:
        by_doc.setdefault(item.doc, []).append(item)
    for items in by_doc.values():
        rng.shuffle(items)
    chosen: List[Draft] = []
    while len(chosen) < count and any(by_doc.values()):
        chosen += [items.pop() for items in by_doc.values() if items]
    return chosen[:count]


def write(passage: Draft, ask: AskJson) -> Draft:
    text = {"type": "string"}
    try:
        found = ask(WRITE.format(title=passage.title, passage=passage.passage), {"quote": text, "answer": text, "question": text})
    except ValueError:  # the reply was cut off
        found = {"quote": "", "answer": "", "question": ""}
    return passage._replace(**{name: found[name].strip() for name in ("quote", "answer", "question")})


def as_question(number: int, draft: Draft, model: str) -> Question:
    return Question(
        id=f"sy-{number:03}", type="single_fact", group=f"synthetic-{number:03}", question=draft.question, expected="answer",
        reference_answer=draft.answer, evidence=[Evidence(doc=draft.doc, quote=draft.quote)], drafted_by=f"{model} (synthetic)",
        notes="Synthetic: a model wrote it from one passage, and only filters checked it. No person read it.",
    )  # fmt: skip


def shared_words(question: str, passage: str) -> float:
    """The share of the words of a question that its passage uses as well."""
    words = set(_words(question))
    return len(words & set(_words(passage))) / len(words) if words else 0.0


# --- the report ---


def _percent(part: float, whole: float) -> str:
    return f"{part} of {whole} ({100 * part / whole:.0f} %)" if whole else "–"


def _found(values: Dict[str, float], groups: Dict[str, str]) -> str:
    estimate = bootstrap_mean(values, groups)
    return f"{100 * estimate.mean:.0f} % ({100 * estimate.low:.0f} to {100 * estimate.high:.0f})"


def synthetic_report(
    known: Mapping[str, Sequence[Optional[str]]], written: Sequence[Optional[str]], search: Mapping[str, Mapping[str, Dict[str, float]]],
    words: Mapping[str, float], groups: Dict[str, str], models: Mapping[str, str],
) -> str:  # fmt: skip
    """`search` holds, for each way to search, which questions found their passage: of real ones and of synthetic ones."""
    good, bad = known[GOOD], [verdict for kind, verdicts in known.items() if kind != GOOD for verdict in verdicts]
    reasons = Counter(written)
    lines = [
        "# Test Questions Without Users",
        "",
        f"Measured with `scripts/evaluate.py write`. `{models['writer']}` wrote {len(written)} questions, each from one passage of the "
        f"documents. {reasons[None]} of them passed all filters and are in `synthetic/questions.jsonl`. **They are synthetic: no "
        "person wrote or read them.** No other report uses them.",
        "",
        "## How good are the filters?",
        "",
        "They were tried on `dev` questions first. An AI wrote and checked these, so here they count as good. The bad ones are the "
        "same questions with a known mistake.",
        "",
        "| Questions | Rejected | Rejected most often because |",
        "| :-- | --: | :-- |",
    ]
    for kind, verdicts in known.items():
        rejected = Counter(verdict for verdict in verdicts if verdict)
        lines.append(f"| {kind} | {_percent(rejected.total(), len(verdicts))} | {rejected.most_common(1)[0][0] if rejected else '–'} |")
    caught, lost = sum(map(bool, bad)), sum(map(bool, good))
    wrong = sum(map(bool, known["wrong answer"])) / len(known["wrong answer"])
    lines += [
        "",
        f"So the filters find {_percent(caught, len(bad))} of the bad questions and wrongly reject {_percent(lost, len(good))} of the "
        f"good ones. `{models['reader']}` answers each question from the passage, and `{models['writer']}` compares the answers.",
        "",
        f"The mistakes that rules can see are easy to find. A wrong answer is rejected in {100 * wrong:.0f} % of the cases, and a good "
        f"question in {100 * lost / len(good):.0f} %, so the models tell these two apart only a little. A person must still read the "
        "questions before a decision depends on them.",
        "",
        "## What happened to the new questions",
        "",
        "| Result | Questions |",
        "| :-- | --: |",
        f"| kept | {reasons[None]} |",
        *(f"| rejected: {name} | {reasons[name]} |" for name in FILTERS),
        "",
        "## Can they replace real questions?",
        "",
        "Which way to search is best? For each one, the share of questions with the right passage among the first 5:",
        "",
        "| Search | `dev` questions with one passage | Synthetic questions |",
        "| :-- | :-- | :-- |",
    ]
    for mode, found in search.items():
        lines.append(f"| `{mode}` | {_found(found['dev'], groups)} | {_found(found['synthetic'], groups)} |")
    mean = {kind: {mode: sum(found[kind].values()) / len(found[kind]) for mode, found in search.items()} for kind in ("dev", "synthetic")}
    ends = {(max(values, key=values.get), min(values, key=values.get)) for values in mean.values()}  # type: ignore[arg-type]
    best, worst = next(iter(ends))
    agree = f"Both kinds of questions name `{best}` as the best way and `{worst}` as the worst."
    lines += [
        "",
        agree if len(ends) == 1 else "The two kinds of questions do not agree on the best and the worst way.",
        f"A synthetic question shares {100 * words['synthetic']:.0f} % of its words with its passage, a `dev` question "
        f"{100 * words['dev']:.0f} %, because its writer sees the passage. That can make the search look better than it is.",
        "",
        "## How far to trust this",
        "",
        "- The mistakes of the known bad questions were made by rules. Real mistakes of a model can be less obvious.",
        "- The filters cannot see if a question is useful, or if another document also answers it.",
        "- The same model wrote the questions and compared the answers, so it may miss its own mistakes.",
        "",
    ]
    return "\n".join(lines)
