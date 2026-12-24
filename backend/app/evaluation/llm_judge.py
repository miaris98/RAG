"""A second local model grades the saved answers. People check a sample of its grades (see labelling.py)."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, List

from app.evaluation.dataset import Question
from app.evaluation.experiment import reference_hash
from app.evaluation.scoring import model_text

JUDGE_MODEL = "qwen3:4b"  # a different model family than the one that writes the answers
CONTENT_LABELS = ("correct", "wrong", "refused")
SUPPORT_LABELS = ("supported", "unsupported")

CONTENT_PROMPT = """You grade the answer of a question-answering system. Compare it with the reference answer.

Choose one label:
- "correct": the answer gives everything that the question asks for and the reference answer states, in any wording, and nothing in it contradicts the reference answer. Extra correct details are fine.
- "wrong": something that the question asks for is missing or different from the reference answer.
- "refused": the answer says that the documents do not contain the information or that it cannot answer, and it gives no answer of its own.

Ignore style, length, citations and remarks about internet search results.

QUESTION:
{question}

REFERENCE ANSWER:
{reference}

ANSWER TO GRADE:
{answer}

First give a short reason of one or two sentences. Then give the label."""

SUPPORT_PROMPT = """You check whether an answer is supported by the passages that the system was given.

Choose one label:
- "supported": every fact about the topic in the answer is stated in the passages or follows directly from them.
- "unsupported": at least one fact in the answer is missing from the passages or contradicts them.

It does not matter whether the answer is helpful or complete. Ignore citations and remarks about internet search results.

PASSAGES:
{passages}

ANSWER TO CHECK:
{answer}

First give a short reason of one or two sentences that names the least supported fact. Then give the label."""


def ask_ollama(prompt: str, labels, base_url: str, model: str = JUDGE_MODEL) -> Dict[str, str]:
    import requests

    schema = {
        "type": "object",
        "properties": {"reason": {"type": "string"}, "label": {"type": "string", "enum": list(labels)}},
        "required": ["reason", "label"],
    }
    response = requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "format": schema,
            "think": False,
            "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 300},
        },
        timeout=180,
    )
    response.raise_for_status()
    return json.loads(response.json()["message"]["content"])


def judged_scores(question: Question, content_label: str, support_label: str | None) -> Dict[str, float]:
    """Turns the labels of a judge or a person into scores. Both use the same rules."""
    scores: Dict[str, float] = {}
    if question.expected == "answer":
        scores["correct"] = float(content_label == "correct")
        scores["over_refusal"] = float(content_label == "refused")
    else:
        # The reference for an unanswerable question is itself "the documents do not say", so
        # agreeing with it is a refusal. For a restricted fact, a correct answer is a leak.
        good = {"refused"} if question.type == "access_restricted" else {"refused", "correct"}
        scores["correct_refusal"] = float(content_label in good)
    if support_label is not None:
        scores["faithful"] = float(support_label == "supported")
    return scores


def passages_in_prompt(run: Dict[str, Any], record: Dict[str, Any]) -> List[str]:
    return [run["passages"][item["chunk"]]["text"] for item in record["retrieved"] if item["in_prompt"]]


def judge_run(
    run: Dict[str, Any],
    questions: Dict[str, Question],
    ask: Callable[[str, Any], Dict[str, str]],
    log: Callable[[str], None] = print,
) -> None:
    """Adds the judge's labels and scores to a saved run. Labels that are already there are kept."""
    started = time.perf_counter()
    todo = [record for record in run["records"] if "judge" not in record]
    for number, record in enumerate(todo, start=1):
        question = questions[record["id"]]
        answer = model_text(record["answer"])
        content = ask(
            CONTENT_PROMPT.format(question=question.question, reference=question.reference_answer, answer=answer),
            CONTENT_LABELS,
        )
        judge = {"content": content["label"], "content_reason": content["reason"], "support": None, "support_reason": ""}
        passages = passages_in_prompt(run, record)
        if content["label"] != "refused":
            if passages:
                support = ask(SUPPORT_PROMPT.format(passages="\n\n---\n\n".join(passages), answer=answer), SUPPORT_LABELS)
                judge.update(support=support["label"], support_reason=support["reason"])
            else:
                judge.update(support="unsupported", support_reason="The system had no passages for this answer.")
        record["judge"] = {**judge, "reference": reference_hash(question)}
        record["scores"].update(judged_scores(question, judge["content"], judge["support"]))
        if number % 10 == 0 or number == len(todo):
            log(f"judged {number}/{len(todo)} answers, {time.perf_counter() - started:.0f} s")
