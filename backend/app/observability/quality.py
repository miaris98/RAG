"""Watches the quality of live traffic: drift, refusals, tokens and a judged sample of the answers.

Drift compares the last 200 questions with a reference, the first 200 that the API ever saw. The file with the
reference survives a restart. After a change on purpose, such as new documents, delete it to learn a new normal.
It holds numbers and one mean vector, but no question and no single vector, because a vector can reveal its text.
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from statistics import quantiles
from typing import Any, Deque, Dict, List, Optional, Sequence

from app.config import settings
from app.experiments.assignment import record_outcome
from app.retrieval.embeddings import ModelRegistry

WINDOW = 200  # with 50 questions, 4 of 10 checks would raise a false alarm
GROUPS = 5
ALARM = 0.25  # the same limit as in observability/alerts.yml
SIGNALS = ("query_embedding", "retrieval_score")
REFUSED = "refused"  # 1 for an answer that says that the documents do not hold the answer
# The judge would not see the results of these tools, and would call right answers unsupported.
HIDDEN_FROM_THE_JUDGE = {"sql_live_inventory_tool", "query_inventory", "classify_text", "web_search"}


def population_stability(reference: Sequence[float], current: Sequence[float]) -> float:
    """PSI: how far the values have moved between groups that hold equal shares of the reference. 0 is no change."""
    edges = quantiles(reference, n=GROUPS, method="inclusive")

    def counts(values: Sequence[float]) -> Counter:
        return Counter(bisect_left(edges, v) + bisect_right(edges, v) for v in values)  # equal values get their own group

    before, now = counts(reference), counts(current)
    groups = set(before) | set(now)

    def share(found: Counter, group: int, total: int) -> float:
        return (found[group] + 0.5) / (total + 0.5 * len(groups))  # never 0, because of the logarithm

    total = 0.0
    for group in groups:
        a, b = share(before, group, len(reference)), share(now, group, len(current))
        total += (b - a) * math.log(b / a)
    return total


def ask_judge(prompt: str) -> Dict[str, str]:
    from app.evaluation.llm_judge import SUPPORT_LABELS, ask_ollama

    return ask_ollama(prompt, SUPPORT_LABELS, settings.ollama_base_url)


def _unit(vector: Sequence[float]) -> List[float]:
    length = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / length for v in vector]


class QualityMonitor:
    def __init__(self, reference_file: Optional[str] = None):
        self.enabled = False  # only the running API turns it on. Evaluation runs must not become the reference.
        self.reference_file = reference_file or settings.monitor_reference_file
        self._lock = threading.Lock()
        self._work = ThreadPoolExecutor(1, thread_name_prefix="monitor")  # no question waits for its embedding
        self._judge = ThreadPoolExecutor(1, thread_name_prefix="judge")
        self._judge_is_free = threading.Semaphore(1)
        self._loaded = False
        self._first_vectors: List[List[float]] = []
        self._centre: Optional[List[float]] = None
        self._made_by = ""  # the embedding model of the vectors above
        self._reference: Dict[str, List[float]] = {signal: [] for signal in (*SIGNALS, REFUSED)}
        self._current: Dict[str, Deque[float]] = {signal: deque(maxlen=WINDOW) for signal in (*SIGNALS, REFUSED)}
        self._refused: Deque[bool] = deque(maxlen=WINDOW)  # the last answers, also while the reference is being built
        self._tokens: Counter = Counter()
        self._judged: Counter = Counter()

    # --- input ---

    def observe(self, question: str, output: Dict[str, Any]) -> None:
        """Called after every answer. Slow work happens in the background, and no error reaches the user."""
        if not self.enabled:
            return
        from app.evaluation.scoring import is_refusal

        trace = output["trace"]
        refused = is_refusal(output["answer"])
        with self._lock:
            self._refused.append(refused)
            self._tokens.update(input=trace["tokens_in"], output=trace["tokens_out"])
        scores = [chunk["calibrated_prob"] for chunk in trace["retrieved_chunks"]]
        self._work.submit(self._watch, question, max(scores, default=None), refused)
        if not refused and not trace["cache_hit"] and random.random() < settings.judge_sample_rate:
            self._sample(output)

    def wait(self) -> None:
        """Until everything so far is counted."""
        for pool in (self._work, self._judge):
            pool.submit(lambda: None).result()

    def _watch(self, question: str, score: Optional[float], refused: bool) -> None:
        try:
            with self._lock:
                if not self._loaded:
                    self._load()
                self._add(REFUSED, float(refused))
            embedder = ModelRegistry.get_embeddings()
            vector, model = _unit(embedder.embed_query(question)), self._model()
            with self._lock:
                if ModelRegistry.get_embeddings() is embedder:  # or the model changed during the last two lines
                    self._add_embedding(vector, model)
                if score is not None:  # the agent can answer without a document search
                    self._add("retrieval_score", score)
        except Exception as error:
            print(f"[quality] a question was not counted: {error}")

    def _add_embedding(self, vector: List[float], model: str) -> None:
        if model != self._made_by:  # distances of two models cannot be compared, so a new reference starts
            self._centre, self._first_vectors, self._made_by = None, [], model
            self._reference["query_embedding"] = []
            self._current["query_embedding"].clear()
        if self._centre is not None:
            self._add("query_embedding", self._distance(vector))
            return
        self._first_vectors.append(vector)
        if len(self._first_vectors) == WINDOW:
            self._centre = _unit([sum(values) for values in zip(*self._first_vectors)])
            self._reference["query_embedding"] = [self._distance(v) for v in self._first_vectors]
            self._first_vectors = []
            self._save()

    def _distance(self, vector: List[float]) -> float:
        """How unusual a question is: its distance to the mean of the reference questions."""
        return 1 - sum(a * b for a, b in zip(vector, self._centre))

    def _add(self, signal: str, value: float) -> None:
        if len(self._reference[signal]) < WINDOW:
            self._reference[signal].append(value)
            if len(self._reference[signal]) == WINDOW:
                self._save()
        else:
            self._current[signal].append(value)

    # --- the reference ---

    def _model(self) -> str:
        return ModelRegistry.status()["embeddings_backend"]

    def _save(self) -> None:
        complete = {signal: values for signal, values in self._reference.items() if len(values) == WINDOW}
        content = {"model": self._model(), "centre": self._centre, "reference": complete}
        temporary = f"{self.reference_file}.tmp"
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(content, file)
        os.replace(temporary, self.reference_file)  # a crash never leaves half a file

    def _load(self) -> None:
        self._loaded = True
        if not os.path.exists(self.reference_file):
            return
        with open(self.reference_file, encoding="utf-8") as file:
            content = json.load(file)
        if content["model"] != self._model():
            print("[quality] the embedding model has changed, so a new reference starts")
            return
        self._centre, self._made_by = content["centre"], content["model"]
        self._reference.update(content["reference"])

    # --- the judge ---

    def _sample(self, output: Dict[str, Any]) -> None:
        passages = [c["parent_content"] for c in output["trace"]["retrieved_chunks"] if c["is_relevant"]]
        if not passages or HIDDEN_FROM_THE_JUDGE & set(output["tools"]):
            return
        if self._judge_is_free.acquire(blocking=False):  # a slow judge skips answers instead of collecting a queue
            self._judge.submit(self._grade, output, passages)

    def _grade(self, output: Dict[str, Any], passages: List[str]) -> None:
        try:
            from app.evaluation.llm_judge import support_prompt, text_to_grade

            answer = text_to_grade(output["answer"]).split("### According to the internet")[0]
            label = ask_judge(support_prompt(passages, answer))["label"]
            with self._lock:
                self._judged[label] += 1
            record_outcome(output["trace"]["trace_id"], "supported", float(label == "supported"))
        except Exception as error:
            print(f"[quality] an answer was not judged: {error}")
        finally:
            self._judge_is_free.release()

    # --- output ---

    def drift(self) -> Dict[str, float]:
        """Only signals with two full windows. A value from a few questions would be noise."""
        with self._lock:
            return {
                signal: round(population_stability(self._reference[signal], self._current[signal]), 4)
                for signal in SIGNALS
                if len(self._reference[signal]) == WINDOW == len(self._current[signal])
            }

    def prometheus_lines(self) -> List[str]:
        drift = self.drift()
        with self._lock:
            refusals = sum(self._refused) / len(self._refused) if self._refused else None
            answers, first = len(self._refused), self._reference[REFUSED]
            tokens, judged = Counter(self._tokens), Counter(self._judged)
            waiting = {signal: len(self._reference[signal]) + len(self._current[signal]) for signal in SIGNALS}
        return [
            "# HELP rag_drift_psi How far the last 200 questions differ from the reference. Missing until there are enough.",
            "# TYPE rag_drift_psi gauge",
            *(f'rag_drift_psi{{signal="{signal}"}} {value}' for signal, value in drift.items()),
            "# HELP rag_drift_questions Questions in the reference and the current window. Drift is measured from 400.",
            "# TYPE rag_drift_questions gauge",
            *(f'rag_drift_questions{{signal="{signal}"}} {count}' for signal, count in waiting.items()),
            "# HELP rag_refusal_rate Share of the last 200 answers that say that the documents do not hold the answer.",
            "# TYPE rag_refusal_rate gauge",
            *([] if refusals is None else [f"rag_refusal_rate {refusals:.4f}"]),
            "# HELP rag_refusal_answers Answers behind rag_refusal_rate, 200 at most.",
            "# TYPE rag_refusal_answers gauge",
            f"rag_refusal_answers {answers}",
            "# HELP rag_refusal_reference The same share in the first 200 answers. Missing until there are enough.",
            "# TYPE rag_refusal_reference gauge",
            *([f"rag_refusal_reference {sum(first) / WINDOW:.4f}"] if len(first) == WINDOW else []),
            "# HELP rag_llm_tokens_total Tokens of the language model. With a hosted model they are the cost.",
            "# TYPE rag_llm_tokens_total counter",
            *(f'rag_llm_tokens_total{{kind="{kind}"}} {tokens[kind]}' for kind in ("input", "output")),
            "# HELP rag_judge_answers_total Sampled answers by the label of the LLM judge.",
            "# TYPE rag_judge_answers_total counter",
            *(f'rag_judge_answers_total{{label="{label}"}} {judged[label]}' for label in ("supported", "unsupported")),
        ]


quality_monitor = QualityMonitor()
