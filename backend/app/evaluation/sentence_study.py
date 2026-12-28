"""How good is the check of single sentences (guardrails/sentence_check.py), compared with the rules that count words?

Two sources of truth, and neither is a person: an AI read sentences of saved answers, and a script put errors into
sentences that were fine.
"""

from __future__ import annotations

import random
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

from app.evaluation.scoring import model_text
from app.guardrails.number_check import unsupported_values
from app.guardrails.sentence_check import Prove, check_sentences
from app.retrieval.postprocessor import context_postprocessor
from app.retrieval.reranker import tokenize_content_words

BAD = {"unsupported", "wrong citation"}
RULE = 0.494  # below this share of known words, the word rule of the pipeline asks for another round
CHANGED = 40  # sentences for each kind of error
METHODS = ("entailment model", "word rule", "number check")
_NUMBER = re.compile(r"(?<![\w.,-])\d{1,4}(?![\w-]|[.,]\d)")
_VERB = re.compile(r"\b(is|are|was|were|must|should|shall|may|will|can)\b", re.IGNORECASE)


def change_number(sentence: str) -> Optional[str]:
    """Simulated error: another number."""
    changed, count = _NUMBER.subn(lambda match: str(2 * int(match.group()) + 1), sentence, count=1)
    return changed if count else None


def change_meaning(sentence: str) -> Optional[str]:
    """Simulated error: a "not" that does not belong there."""
    if re.search(r"\b(?:not|no|never|cannot)\b", sentence, re.IGNORECASE):
        return None
    changed, count = _VERB.subn(r"\1 not", sentence, count=1)
    return changed if count else None


def passages_of(record: Dict[str, Any], passages: Dict[str, Any]) -> List[str]:
    """In the order of the prompt, so that [Doc 1] is the first one."""
    read = [item for item in record["retrieved"] if item["in_prompt"]]
    return [passages[item["chunk"]]["text"] for item in context_postprocessor.lost_in_the_middle_reorder(read)]


def flags(sentence: str, proof: float, passages: Sequence[str]) -> Dict[str, bool]:
    known = {word for passage in passages for word in tokenize_content_words(passage)}
    words = tokenize_content_words(sentence)
    share = sum(word in known for word in words) / len(words) if words else 1.0
    return dict(zip(METHODS, (proof < 0.5, share < RULE, bool(unsupported_values(sentence, passages)))))


def study(run: Dict[str, Any], labels: List[Dict[str, Any]], prove: Optional[Prove] = None, seed: int = 0) -> Dict[str, Any]:
    label = {(row["id"], row["sentence"]): row for row in labels}
    sentences, times = [], []
    for record in run["records"]:
        if not (passages := passages_of(record, run["passages"])):
            continue
        began = time.perf_counter()
        verdicts = check_sentences(model_text(record["answer"]), passages, prove)
        times.append(time.perf_counter() - began)
        for verdict in verdicts:
            row = label.get((record["id"], verdict.claim.text), {})
            sentences.append({
                "text": verdict.claim.text, "cited": verdict.claim.cited, "passages": passages, "proof": verdict.proof,
                "label": row.get("label"), "drawn": row.get("drawn", []),
                "flags": flags(verdict.claim.text, verdict.proof, passages),
            })  # fmt: skip
    return {
        "sentences": sentences,
        "seconds": sorted(times),
        "changed": {
            kind: _changed([one for one in sentences if one["proof"] >= 0.5], change, prove, seed)
            for kind, change in (("another number", change_number), ('an added "not"', change_meaning))
        },
    }


def _changed(fine: List[Dict[str, Any]], change: Any, prove: Optional[Prove], seed: int) -> List[Dict[str, bool]]:
    """The changed sentences keep their citations. Only sentences that passed the check are changed."""
    possible = [(one, text) for one in fine if (text := change(one["text"]))]
    drawn = random.Random(seed).sample(possible, min(CHANGED, len(possible)))
    results = []
    for one, text in drawn:
        marks = " ".join(f"[Doc {number}]" for number in one["cited"])
        verdicts = check_sentences(f"{text.rstrip('.')} {marks}.", one["passages"], prove)
        if verdicts:
            results.append(flags(text, min(verdict.proof for verdict in verdicts), one["passages"]))
    return results


def sentence_report(result: Dict[str, Any], model: str) -> str:
    sentences, seconds = result["sentences"], result["seconds"]
    judged = [one for one in sentences if one["label"] in {*BAD, "supported"}]
    drawn = [one for one in judged if "random" in one["drawn"]]
    skipped = Counter(one["label"] for one in sentences if one["label"] in {"no claim", "unclear"})
    model_flags = [one for one in judged if one["flags"][METHODS[0]]]
    false_alarms = [one for one in model_flags if one["label"] == "supported"]
    copied = sum(one["proof"] == 1.0 for one in sentences)
    lines = [
        "# Is Every Sentence of an Answer Proven by Its Passage?",
        "",
        f"The check splits the answers of the saved baseline run (`dev` questions) into {len(sentences)} sentences. "
        f"{copied} of them are copied word for word from a passage and need no model. For the others, `{model}` says if a "
        "passage that the sentence cites proves it. Without a citation, any passage of the prompt may prove it.",
        "",
        "**The labels come from an AI (Claude Opus 5.6), not from a person.** It read every sentence that the model "
        "flagged, and knew that it was flagged. Before that, it read 40 random sentences without knowing the result. "
        "**If you are going to label these answers, do it before you read `ai_grades/sentences.jsonl`.**",
        "",
        "## Sentences of real answers",
        "",
        "The word rule of the pipeline judges whole answers. Here it judges each sentence by the same limit. The number "
        "check is the one from `number-check-dev.md`.",
        "",
        "| Check | Flagged and labelled | Really unproven | Precision | Of the unproven ones in the random sample |",
        "| :-- | --: | --: | --: | --: |",
    ]
    for method in METHODS:
        flagged = [one for one in judged if one["flags"][method]]
        right = sum(one["label"] in BAD for one in flagged)
        bad = [one for one in drawn if one["label"] in BAD]
        lines.append(
            f"| {method} | {len(flagged)} | {right} | {f'{right / len(flagged):.0%}' if flagged else '-'} | "
            f"{sum(one['flags'][method] for one in bad)} of {len(bad)} |"
        )
    lines += [
        "",
        f"Not counted: {skipped['no claim']} flagged or drawn pieces that claim nothing, such as headings, and "
        f"{skipped['unclear']} unclear ones. A sentence that only the word rule or the number check flagged has no label "
        "unless it was drawn, so their precision covers a part of their flags.",
        "",
        "## Simulated errors",
        "",
        "A script changed sentences that had passed the check. A good check flags all of them.",
        "",
        "| Error | Sentences | " + " | ".join(METHODS) + " |",
        "| :-- | --: |" + " --: |" * len(METHODS),
    ]
    for kind, results in result["changed"].items():
        if not results:
            continue
        shares = " | ".join(f"{sum(one[method] for one in results) / len(results):.0%}" for method in METHODS)
        lines.append(f"| {kind} | {len(results)} | {shares} |")
    lines += [
        "",
        "## What this means",
        "",
        "- The word rule cannot see a changed number or an added \"not\", because all words are still in the passage.",
        f"- {len(false_alarms)} of {len(model_flags)} labelled flags of the model are false alarms, mostly sentences that "
        "say the same in other words. So the check only adds a hint to the trace. It changes no answer and starts no second round.",
        f"- One answer took {seconds[len(seconds) // 2]:.1f} s in the middle and {seconds[int(0.95 * len(seconds))]:.1f} s "
        "at the 95th percentile, on the CPU of a laptop that also did other work. The check is off by default "
        "(`SENTENCE_CHECK=true` turns it on).",
        "- The rules for splitting the sentences were improved with these same answers, so new answers will probably give "
        "slightly worse numbers.",
    ]
    return "\n".join(lines) + "\n"
