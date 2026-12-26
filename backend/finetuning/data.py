"""Training data for the evidence grader. A local model writes the questions, and the labels follow from exact quotes.

No passage that proves the answer to an evaluation question is used, neither as a source nor as an input.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from finetuning.grading import LABELS, grade_evidence

WRITER_MODEL = "qwen3:4b"  # Apache-2.0, so its output may be used for training
TOP_K = 5  # as many passages as the pipeline retrieves
RETRIEVED = 10  # more than that, so that removed passages can be replaced
BLOCK = 10  # neighbouring passages often state the same fact, so blocks of them stay on one side
SAME_MEANING = 0.45  # below it, a rewritten question had often lost one of its parts
TOO_SIMILAR = 0.85  # cosine similarity of two questions; above it, they probably ask the same

WRITE_ONE = """Write one question that a security officer could ask and that this passage answers.

- The question must be clear without the passage. Name the publication or the version if the answer depends on it.
- Do not mention a passage, a text or a section.
- "quote" is the one sentence that proves the answer, copied exactly from the passage, 5 to 50 words.

Passage:
{passage}"""

WRITE_TWO = """Write one question with two parts that a security officer could ask. Passage A answers the first part, and passage B \
answers the second part. Neither passage alone may be enough.

- The question must be clear without the passages. Name the publications or versions if the answer depends on them.
- Do not mention a passage, a text or a section.
- "quote_a" and "quote_b" are the sentences that prove the answers: one sentence from each passage, copied exactly, 5 to 50 words.

Passage A:
{first}

Passage B:
{second}"""


REWRITER_MODEL = "granite4.1:3b"  # in a trial, qwen3:4b copied the questions or talked about the task
REWRITE = """Security documents use formal language. Employees do not. Turn the formal question into what an employee would \
really say to a colleague.

Formal: What is the requirement for the disposal of printed visitor records according to NIST SP 800-171 Rev. 3?
Employee: We still have old paper lists of everyone who came to the front desk. Can I just throw them in the bin, or does \
SP 800-171 Rev. 3 want something else?

Formal: What are the criteria for accepting a compensating control, and who is responsible for its approval?
Employee: We can't do one of the things on the checklist. When is it fine to do something else in its place, and who has to \
sign that off?

Formal: What factors influence the frequency of backup restoration tests?
Employee: How do we decide how often to check that our saved copies really work?

Formal: What is the definition of 'residual risk' according to the glossary?
Employee: I keep reading "residual risk" in our reports. What does that actually mean?

Rules: ask for exactly the same information, keep both parts of a two-part question, keep the names and versions of \
publications, and never answer the question. Say it in other words than the formal question.

Formal: {question}
Employee:"""
ATTEMPTS = 3
PLAIN = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u202f": " "})


def _hash(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def dataset_hash(examples: Sequence[Mapping[str, Any]]) -> str:
    """Changes with every change of the data, so that a result can name exactly what it was trained on."""
    return _hash(*(json.dumps(example, sort_keys=True, ensure_ascii=False) for example in examples))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """All complete lines. Another process may be writing the last one."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")[:-1] if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _contains(passage: str, quote: str) -> bool:
    from app.evaluation.dataset import contains_quote

    return contains_quote(passage, quote)


def make_sources(
    parents: Mapping[str, Sequence[str]], forbidden: Sequence[str], validation_share: float = 0.15, seed: int = 0
) -> List[Dict[str, str]]:
    """The passages that questions may be written about, each on the training or the validation side."""
    sources = []
    for doc, texts in parents.items():
        for index, text in enumerate(texts):
            header, _, body = text.partition("]\n") if text.startswith("[Document:") else ("", "", text)
            if len(body) < 300 or re.search(r"Section: (references|acknowledg|contents)", header, re.I):
                continue
            if any(_contains(text, quote) for quote in forbidden):
                continue
            draw = int(_hash(str(seed), doc, str(index // BLOCK)), 16) / 16**16
            sources.append(
                {"id": _hash(doc, text), "doc": doc, "text": text, "side": "validation" if draw < validation_share else "train"}
            )
    return sources


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    size = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


def choose_pairs(sources: Sequence[Dict[str, str]], vectors: Sequence[Sequence[float]], count: int, seed: int = 0) -> List[Tuple[Dict, Dict]]:
    """Two passages from different documents about a similar topic, for questions with two parts."""
    import numpy as np

    unit = np.asarray(vectors, dtype="float32")
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    order = list(range(len(sources)))
    random.Random(seed).shuffle(order)
    pairs, used = [], set()
    for first in order:
        if len(pairs) == count:
            break
        for second in np.argsort(-(unit @ unit[first])):
            a, b = sources[first], sources[int(second)]
            key = frozenset((a["id"], b["id"]))
            if a["doc"] != b["doc"] and a["side"] == b["side"] and key not in used:
                used.add(key)
                pairs.append((a, b))
                break
    return pairs


def check_written(questions: Sequence[str], quotes: Sequence[Tuple[str, str]]) -> Optional[str]:
    """Why a written question cannot be used, or None. `quotes` holds pairs of a quote and its passage."""
    for question in questions:
        if not question.strip().endswith("?") or not 20 <= len(question) <= 400:
            return "not a clear question"
        if re.search(r"\b(this|the|above|following|given|provided) (passages?|texts?|excerpts?|sections?|paragraphs?|documents?)\b", question, re.I):
            return "refers to a passage"
        if re.search(r"\bpassage [AB]\b", question, re.I):
            return "refers to a passage"
    for quote, passage in quotes:
        if not 20 <= len(quote) <= 400 or not _contains(passage, quote):
            return "the quote is not in the passage"
    if len(quotes) == 2 and (_contains(quotes[0][1], quotes[1][0]) or _contains(quotes[1][1], quotes[0][0])):
        return "one passage holds both quotes"
    return None


def _long_words(text: str) -> set:
    return {word for word in re.findall(r"[a-z]+", text.lower()) if len(word) > 3}


def shared_words(question: str, quotes: Sequence[str]) -> float:
    """The share of the question's longer words that also stand in the proof."""
    words = _long_words(question)
    return len(words & _long_words(" ".join(quotes))) / len(words) if words else 0.0


PUBLICATION = r"\b(?:SP|CSWP|CSF|FIPS|IR)\s*[\d.]+[\w.-]*(?:\s*(?:Rev\.?|Revision)\s*\d+)?"


def check_rewritten(question: str, original: str, quotes: Sequence[str]) -> Optional[str]:
    """Why a question in everyday language cannot replace the original one, or None."""
    problem = check_written([question], [])
    if problem:
        return problem
    numbers = lambda text: set(re.findall(r"\d+", text))  # noqa: E731

    def named(text: str) -> set:
        text = re.sub(r"cybersecurity framework|\(|\)", " ", re.sub(r"cybersecurity framework (?=v?\d)", "CSF ", text, flags=re.I), flags=re.I)
        return {re.sub(r"\W+", "", name.lower().replace("revision", "rev")) for name in re.findall(PUBLICATION, text, re.I)}

    if named(question) != named(original):
        return "names another publication, or none"
    if numbers(question) - numbers(original):
        return "holds a new number, which may be the answer"
    if shared_words(question, [original]) > 0.7:
        return "is almost unchanged"
    if shared_words(question, quotes) > max(0.25, shared_words(original, quotes) * 0.75):
        return "still uses the words of the document"
    return None


def repair_numbers(question: str, passages: Sequence[str]) -> Optional[str]:
    """Corrects a garbled publication number, such as SP 80.171. None if the passages do not name the publication."""
    text = " ".join(passages)
    for found in list(re.finditer(r"\bSP\s*(8\d*\s*[.:-]\s*(\d{2,3}[AB]?))\b", question)):
        if f"800-{found[2]}" not in text:
            return None
        question = question.replace(found[1], f"800-{found[2]}")
    return question


def exact_quote(passage: str, quote: str) -> Optional[str]:
    """The longest part of the quote that is in the passage word for word: at least 8 words and half of the quote."""
    from app.evaluation.dataset import normalize

    if _contains(passage, quote):
        return quote
    words, text = normalize(quote).split(), normalize(passage)
    for length in range(len(words) - 1, max(7, (len(words) - 1) // 2), -1):
        for start in range(len(words) - length + 1):
            part = " ".join(words[start : start + length])
            if part in text:
                return part
    return None


def row_key(passages: Sequence[Mapping[str, str]]) -> str:
    return _hash(*(passage["id"] for passage in passages))


def write_questions(
    sources: Sequence[Dict[str, str]],
    pairs: Sequence[Tuple[Dict[str, str], Dict[str, str]]],
    file: Path,
    ask: Callable[[str, Sequence[str]], Dict[str, str]],
    step: Callable[..., Any],
) -> List[Dict[str, Any]]:
    """Asks the writer model about every passage and pair. Rejected questions are kept with the reason."""
    file.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(file)
    done = {row["id"] for row in rows}
    work: List[Tuple[Dict[str, str], ...]] = [*((source,) for source in sources), *pairs]
    random.Random(0).shuffle(work)  # so that a stopped run still has both kinds
    for passages in work:
        key = row_key(passages)
        if key in done:
            continue
        if len(passages) == 1:
            reply = ask(WRITE_ONE.format(passage=passages[0]["text"]), ("question", "quote"))
            quotes = [reply["quote"]]
        else:
            prompt = WRITE_TWO.format(first=passages[0]["text"], second=passages[1]["text"])
            reply = ask(prompt, ("question", "quote_a", "quote_b"))
            quotes = [reply["quote_a"], reply["quote_b"]]
        texts = [passage["text"] for passage in passages]
        question = repair_numbers(reply["question"].strip(), texts)
        quotes = [exact_quote(text, quote) or quote for text, quote in zip(texts, quotes)]
        problem = check_written([question], list(zip(quotes, texts))) if question else "names an unknown publication"
        row = {
            "id": key,
            "question": question or reply["question"].strip(),
            "quotes": {str(part): [quote] for part, quote in enumerate(quotes, start=1)},
            "docs": [passage["doc"] for passage in passages],
            "side": passages[0]["side"],
            "rejected": problem,
        }
        rows.append(row)
        with open(file, "a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        step(len(rows), parts=len(passages), kept=problem is None, problem=problem)
    return rows


def rewrite_questions(
    rows: Sequence[Mapping[str, Any]], file: Path, ask: Callable[[str, int], str], step: Callable[..., Any]
) -> List[Dict[str, Any]]:
    """Has each question said in everyday language, with a few attempts. Quotes and sides stay as they are."""
    result = read_jsonl(file)
    done = {row["id"] for row in result}
    for row in rows:
        if row["id"] in done:
            continue
        quotes = [quote for part in row["quotes"].values() for quote in part]
        for attempt in range(ATTEMPTS):
            reply = re.sub(r"\s+", " ", ask(REWRITE.format(question=row["question"]), attempt).translate(PLAIN)).strip()
            problem = check_rewritten(reply, row["question"], quotes)
            if problem is None:
                break
        result.append({"id": row["id"], "question": reply, "original": row["question"], "rejected": problem})
        with open(file, "a", encoding="utf-8") as out:
            out.write(json.dumps(result[-1], ensure_ascii=False) + "\n")
        step(len(result), kept=problem is None, problem=problem, attempts=attempt + 1)
    return result


def reject_drifted(rows: Sequence[Mapping[str, Any]], embed: Callable[[List[str]], List[Sequence[float]]]) -> List[Dict[str, Any]]:
    """Also rejects the questions that no longer ask for the same as the original."""
    kept = [row for row in rows if row["rejected"] is None]
    pairs = zip(embed([row["question"] for row in kept]), embed([row["original"] for row in kept])) if kept else []
    lost = {row["id"] for row, (new, old) in zip(kept, pairs) if _cosine(new, old) < SAME_MEANING}
    return [{**row, "rejected": "lost a part of the meaning" if row["id"] in lost else row["rejected"]} for row in rows]


def final_questions(rows: Sequence[Mapping[str, Any]], rewritten: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Everyday wording where it worked. One question in five keeps the words of the document, because users do that too."""
    everyday = {row["id"]: row["question"] for row in rewritten if row["rejected"] is None}
    result = []
    for row in rows:
        change = row["id"] in everyday and int(_hash(row["id"]), 16) % 5 != 0
        new = {"id": f"{row['id']}-everyday", "question": everyday[row["id"]]} if change else {}
        result.append({**row, **new, "source_id": row["id"]})
    return result


def _says_the_same(passage: str, quote: str) -> bool:
    """A rough check for the same fact in other words. Such a passage could make an 'insufficient' label wrong."""
    words = {word for word in re.findall(r"[a-z0-9]+", quote.lower()) if len(word) > 3 or word.isdigit()}
    return bool(words) and len(words & set(re.findall(r"[a-z0-9]+", passage.lower()))) / len(words) >= 0.8


def choose_decoys(
    work: Sequence[Mapping[str, str]], quotes: Mapping[str, Sequence[str]], works: Sequence[Sequence[Mapping[str, str]]], seed: int
) -> Dict[str, str]:
    """For each part of a question, a passage from the same document and side that does not answer any part."""
    rng, proof, own = random.Random(seed), [quote for part in quotes.values() for quote in part], {passage["id"] for passage in work}
    result = {}
    for part, passage in zip(sorted(quotes), work):
        options = [
            other["text"] for items in works for other in items
            if (other["doc"], other["side"]) == (passage["doc"], passage["side"]) and other["id"] not in own
            and not any(_contains(other["text"], quote) or _says_the_same(other["text"], quote) for quote in proof)
        ]  # fmt: skip
        if options:
            result[part] = rng.choice(options)
    return result


def build_examples(questions: Sequence[Mapping[str, Any]], forbidden: Sequence[str], seed: int = 0) -> List[Dict[str, Any]]:
    """Up to three examples for each question: with all the evidence, with a part of it and without it.

    Each question brings its retrieved `passages`, best first. Removed passages are replaced by the next best ones, so
    the examples without evidence are still about the topic. If the search missed the passage that a part of the question
    was written about, it takes the place of another passage. `inserted` counts these. If such a part is left out, an
    unrelated passage is inserted in the same way, so that an inserted passage says nothing about the label.
    """
    rng = random.Random(seed)
    examples = []
    for question in questions:
        quotes, sources, decoys = question["quotes"], question.get("sources", {}), question.get("decoys", {})
        passages = [text for text in question["passages"] if not any(_contains(text, quote) for quote in forbidden)]

        has = lambda texts, part: any(_contains(text, quote) for text in texts for quote in quotes[part])  # noqa: E731
        missed = {part for part in quotes if not has(passages[:TOP_K], part)}

        def without(removed: Sequence[Any]) -> Tuple[List[str], int, int]:
            gone = [quote for part in removed for quote in quotes[part]]
            wanted = [quote for part in quotes if part not in removed for quote in quotes[part]]
            allowed = lambda text: not any(_contains(text, q) or _says_the_same(text, q) for q in gone)  # noqa: E731
            texts, count = [text for text in passages if allowed(text)][:TOP_K], {"sources": 0, "decoys": 0}
            new = set()
            for part in quotes:
                if part in removed:
                    kind, text = "decoys", decoys.get(part) if part in missed else None
                else:
                    kind, text = "sources", None if has(texts, part) else sources.get(part)
                places = [
                    i for i, old in enumerate(texts) if old not in new and not any(_contains(old, quote) for quote in wanted)
                ]
                if text and places and allowed(text):
                    texts[rng.choice(places)] = text
                    new.add(text)
                    count[kind] += 1
            return texts, count["sources"], count["decoys"]

        removals: Dict[str, List[List[Any]]] = {"sufficient": [[]], "insufficient": [list(quotes)]}
        if len(quotes) > 1:
            removals["partial"] = [[part] for part in rng.sample(sorted(quotes), len(quotes))]
        for label, options in removals.items():
            versions = [version for version in map(without, options) if version[0] and grade_evidence(quotes, version[0]) == label]
            if versions:
                texts, inserted, unrelated = min(versions, key=lambda version: version[1])
                probs = question.get("probs", {})
                examples.append(
                    {
                        "id": f"{question['id']}-{label}",
                        "question_id": question["id"],
                        "side": question.get("side", "train"),
                        "label": label,
                        "question": question["question"],
                        "quotes": quotes,
                        "passages": texts,
                        "inserted": inserted,
                        "decoys": unrelated,
                        "probs": [probs[text] for text in texts if text in probs],
                    }
                )
    return examples


def balance(examples: Sequence[Dict[str, Any]], double: int, single: int, seed: int = 0) -> List[Dict[str, Any]]:
    """Whole questions with all their labels: three for a question with two parts, two for the others.

    If the labels were drawn one by one, most two-part questions would be `partial`, and a model could grade by
    counting the parts, without reading the passages. That happened in the first trial.
    """
    by_question: Dict[str, List[Dict[str, Any]]] = {}
    for example in examples:
        by_question.setdefault(example["question_id"], []).append(example)
    rng, chosen = random.Random(seed), []
    for wanted, count in (({*LABELS}, double), ({"sufficient", "insufficient"}, single)):
        complete = [
            items for items in by_question.values()
            if {item["label"] for item in items} == wanted and (len(items[0]["quotes"]) > 1) == ("partial" in wanted)
        ]  # fmt: skip
        chosen += [item for items in rng.sample(complete, min(count, len(complete))) for item in items]
    rng.shuffle(chosen)
    return chosen


def find_leaks(
    examples: Sequence[Mapping[str, Any]],
    evaluation: Sequence[Mapping[str, Any]],
    forbidden: Sequence[str],
    embed: Callable[[List[str]], List[Sequence[float]]],
) -> List[str]:
    """Every place where the training data knows something about an evaluation question."""
    from app.evaluation.dataset import normalize

    problems = []
    known = {normalize(question["question"]): question["id"] for question in evaluation}
    texts = list(dict.fromkeys(example["question"] for example in examples))
    held_out = embed([question["question"] for question in evaluation])
    similar = {}
    for text, vector in zip(texts, embed(texts)):
        value, name = max((_cosine(vector, other), question["id"]) for other, question in zip(held_out, evaluation))
        similar[text] = (value, name)
    for example in examples:
        if normalize(example["question"]) in known:
            problems.append(f"{example['id']}: the same question as {known[normalize(example['question'])]}")
        elif similar[example["question"]][0] > TOO_SIMILAR:
            value, name = similar[example["question"]]
            problems.append(f"{example['id']}: almost the same question as {name} ({value:.2f})")
        if any(_contains(passage, quote) for passage in example["passages"] for quote in forbidden):
            problems.append(f"{example['id']}: holds a passage that proves the answer to an evaluation question")
    return problems


def ask_writer(prompt: str, fields: Sequence[str], base_url: str) -> Dict[str, str]:
    import requests

    response = requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": WRITER_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "format": {"type": "object", "properties": {f: {"type": "string"} for f in fields}, "required": list(fields)},
            "think": False,
            "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 600},
        },
        timeout=180,
    )
    response.raise_for_status()
    try:
        reply = json.loads(response.json()["message"]["content"])
    except ValueError:  # cut off at the length limit
        reply = {}
    return {field: str(reply.get(field, "")) for field in fields}


def ask_rewriter(prompt: str, attempt: int, base_url: str) -> str:
    import requests

    response = requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": REWRITER_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.7, "seed": attempt, "num_ctx": 2048, "num_predict": 160},
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]
