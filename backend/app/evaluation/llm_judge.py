"""A second local model grades the saved answers. A person checks a sample of its grades (see labelling.py)."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List

from app.evaluation.dataset import Question
from app.evaluation.experiment import hash_text, reference_hash
from app.evaluation.scoring import judged_scores, model_text
from app.prompts import prompt

JUDGE_MODEL = "qwen3:4b"  # a different model family than the one that writes the answers
CONTENT_LABELS = ("correct", "wrong", "refused")
SUPPORT_LABELS = ("supported", "unsupported")


def ask_ollama(prompt: str, labels, base_url: str, model: str = JUDGE_MODEL) -> Dict[str, str]:
    label = {"type": "string", "enum": list(labels)}
    return ask_json(prompt, {"reason": {"type": "string"}, "label": label}, base_url, model)


def ask_json(prompt: str, properties: Dict[str, Any], base_url: str, model: str = JUDGE_MODEL) -> Dict[str, Any]:
    """The server only lets the model write JSON with these fields, in this order. ValueError if there is no usable reply."""
    import requests

    schema = {"type": "object", "properties": properties, "required": list(properties)}
    response = requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "format": schema,
            "think": False,
            "stream": False,
            # The limit only stops endless replies. In a test, cutting the reason short flipped the label.
            "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 1500},
        },
        timeout=180,
    )
    if response.status_code == 500 and "repeat limit" in response.text:
        raise ValueError("The model wrote the same word again and again, so the server stopped it.")
    response.raise_for_status()
    return json.loads(response.json()["message"]["content"])


def judge_hash() -> str:
    """Changes with the judge model or its instructions, so that grades of two judges never mix."""
    return hash_text(JUDGE_MODEL, prompt("judge_content").text, prompt("judge_support").text)


def needs_grade(record: Dict[str, Any]) -> bool:
    """An answer without the language model is only copied text. It counts as wrong and needs no judge."""
    return not record["model_failed"] and record.get("judge", {}).get("judged_by") != judge_hash()


def support_prompt(passages: List[str], answer: str) -> str:
    return prompt("judge_support").fill(passages="\n\n---\n\n".join(passages), answer=answer)


def text_to_grade(answer: str) -> str:
    """What the model wrote, without marks such as [Doc 1]. The judge took them for facts."""
    return re.sub(r"\s*\[Doc[^\]]*\]", "", model_text(answer))


def passages_in_prompt(run: Dict[str, Any], record: Dict[str, Any]) -> List[str]:
    """Everything that the answer may rest on: passages, and the results of other tools."""
    passages = [run["passages"][item["chunk"]]["text"] for item in record["retrieved"] if item["in_prompt"]]
    return passages + record.get("tool_results", [])


def _grade(
    run: Dict[str, Any],
    record: Dict[str, Any],
    question: Question,
    ask: Callable[[str, Any], Dict[str, str]],
    log: Callable[[str], None],
) -> None:
    answer = text_to_grade(record["answer"])
    content = ask(
        prompt("judge_content").fill(question=question.question, reference=question.reference_answer, answer=answer),
        CONTENT_LABELS,
    )
    judge = {"content": content["label"], "content_reason": content["reason"], "support": None, "support_reason": ""}
    passages = passages_in_prompt(run, record)
    if content["label"] != "refused":
        if passages:
            try:
                support = ask(support_prompt(passages, answer), SUPPORT_LABELS)
                judge.update(support=support["label"], support_reason=support["reason"])
            except ValueError:  # cut off. The first grade is complete, so it stays.
                log(f"WARNING: no usable support grade for {record['id']}")
        else:
            judge.update(support="unsupported", support_reason="The system had no passages for this answer.")
    record["judge"] = {**judge, "reference": reference_hash(question), "judged_by": judge_hash()}
    record["scores"].pop("faithful", None)  # an older grade may have had one
    record["scores"].update(judged_scores(question, judge["content"], judge["support"]))


def judge_run(
    run: Dict[str, Any],
    questions: Dict[str, Question],
    ask: Callable[[str, Any], Dict[str, str]],
    log: Callable[[str], None] = print,
) -> None:
    """Adds the judge's labels and scores to a saved run. Labels that the same judge gave before are kept."""
    started = time.perf_counter()
    todo = [record for record in run["records"] if needs_grade(record) and record["id"] in questions]
    for number, record in enumerate(todo, start=1):
        try:
            _grade(run, record, questions[record["id"]], ask, log)
        except ValueError:  # the reply was cut off and is no valid JSON
            log(f"WARNING: no usable grade for {record['id']}")
        if number % 10 == 0 or number == len(todo):
            log(f"judged {number}/{len(todo)} answers, {time.perf_counter() - started:.0f} s")
