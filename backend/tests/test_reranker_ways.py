"""The rule for step 2 of specification 003, fixed before the run. All numbers here are SIMULATED."""

import pytest

from app.evaluation import reranker_ways as ways

GROUPS = {f"q{n}": f"q{n}" for n in range(40)}
SAME = {number: 1.0 if int(number[1:]) % 4 else 0.0 for number in GROUPS}
LOSES = {number: value if int(number[1:]) % 5 else 0.0 for number, value in SAME.items()}


def way(name, speed, parts=0, recall=SAME, **more):
    return ways.Way(name, speed, parts, recall, **more)


TODAY = way("today", 2.0)


def test_the_fastest_way_wins_if_it_finds_the_evidence():
    chosen, reasons = ways.decide(TODAY, [way("fast", 9.0), way("faster", 20.0, recall=LOSES)], GROUPS)
    assert chosen == "fast"
    assert "evidence" in reasons["faster"] and "fastest" in reasons["fast"]


def test_a_small_lead_does_not_pay_for_another_program():
    service, inside = way("service", 10.0, parts=1), way("inside", 8.5)
    assert ways.decide(TODAY, [service, inside], GROUPS)[0] == "inside"
    assert ways.decide(TODAY, [service, way("inside", 7.9)], GROUPS)[0] == "service", "more than 20 % is a real lead"


def test_today_stays_if_nothing_is_clearly_faster():
    chosen, reasons = ways.decide(TODAY, [way("service", 2.3, parts=1)], GROUPS)
    assert chosen == "today" and "20 %" in reasons["service"]


@pytest.mark.parametrize("answers, chosen", [(None, "onnx"), (False, "onnx"), (True, "none")])
def test_the_search_without_a_reranker_must_also_show_its_answers(answers, chosen):
    """It is always the fastest, so speed says nothing about it. Not measured counts as not shown."""
    candidates = [way("onnx", 9.0), way("none", float("inf"), needs_answers=True, answers_hold=answers)]
    found, reasons = ways.decide(TODAY, candidates, GROUPS)
    assert found == chosen
    if chosen == "onnx":
        assert "answers" in reasons["none"]


def test_an_own_limit_lets_as_many_passages_through_as_today_and_looks_at_no_label():
    today, new = [[0.9, 0.4, 0.1], [0.3, 0.2, 0.1]], [[0.8, 0.7, 0.6], [0.55, 0.5, 0.4]]
    limit = ways.same_number_of_passages(today, 0.25, new)
    assert sum(score >= limit for scores in new for score in scores) == 3
    assert ways.same_number_of_passages([[0.1]], 0.25, [[0.5]]) > 0.5, "today nothing gets through"


def test_the_speed_counts_finished_questions_while_several_wait():
    """A model that takes one question at a time does not get faster because eight people ask."""
    import threading
    import time

    lock, seen = threading.Lock(), []

    def one_at_a_time(question):
        with lock:
            seen.append(question)
            time.sleep(0.01)

    alone = ways.questions_per_second(one_at_a_time, list(range(7)), callers=1, seconds=0.4)
    crowd = ways.questions_per_second(one_at_a_time, list(range(7)), callers=8, seconds=0.4)
    together = ways.questions_per_second(lambda _: time.sleep(0.01), list(range(7)), callers=8, seconds=0.4)
    assert crowd < 1.5 * alone < together
    assert set(seen) == set(range(7)), "every question gets its turn"


def test_an_error_during_the_measurement_is_not_a_fast_answer():
    def broken(_):
        raise ConnectionError("the service is down")

    with pytest.raises(ConnectionError):
        ways.questions_per_second(broken, [1], callers=2, seconds=0.1)


def test_the_test_questions_are_added_to_the_report_and_the_decision_stays():
    """They were not used for the decision, so they can only confirm it or cast doubt on it."""
    text = ways.report([TODAY, way("onnx", 9.0)], GROUPS, ["Something."])
    good = ways.with_confirmation(text, TODAY, way("onnx", 9.0), GROUPS)
    bad = ways.with_confirmation(good, TODAY, way("onnx", 9.0, recall=LOSES), GROUPS)
    assert good.startswith(text) and "They confirm the decision." in good
    assert bad.startswith(text) and "They do not confirm it" in bad and "They confirm" not in bad
    assert f"{len(GROUPS)} `test` questions" in good


def test_the_report_shows_every_way_and_the_decision():
    rows = [TODAY, way("onnx", 9.0, ms=70.0, megabytes=60.0, same_passages=0.98, largest_difference=0.4)]
    text = ways.report(rows, GROUPS, ["The conditions."])
    assert "**onnx**" in text and "| today | 2.0 |" in text and "98%" in text and "The conditions." in text


def test_the_app_can_run_without_a_reranker(monkeypatch):
    """`RERANKER=none` loads no model, and it is not reported as a model that failed to load."""
    from app.config import settings
    from app.models import RetrievedChunk
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.reranker import CrossEncoderReranker

    monkeypatch.setattr(ModelRegistry, "_reranker", None)
    monkeypatch.setattr(ModelRegistry, "_reranker_backend", "uninitialized")
    monkeypatch.setattr(settings, "reranker", "none")
    assert ModelRegistry.get_reranker() is None
    assert ModelRegistry._reranker_backend == "none"
    passages = [
        RetrievedChunk(chunk_id=name, doc_id=name, parent_id=name, title=name, source="s", section="", content=text, parent_content=text, rrf_score=0.01)
        for name, text in (("a", "The canteen is closed."), ("b", "The parcel station opens at nine."))
    ]  # fmt: skip
    assert CrossEncoderReranker().rerank("When does the parcel station open?", passages)[0].chunk_id == "b"


def test_an_unknown_reranker_is_a_clear_error(monkeypatch):
    from app.config import settings
    from app.retrieval.embeddings import ModelRegistry

    monkeypatch.setattr(ModelRegistry, "_reranker", None)
    monkeypatch.setattr(ModelRegistry, "_reranker_backend", "uninitialized")
    monkeypatch.setattr(settings, "reranker", "nome")
    with pytest.raises(ValueError, match="RERANKER"):
        ModelRegistry.get_reranker()


def test_every_passage_goes_through_the_model_alone():
    """957 pairs in one batch used up the memory of the computer once. In a batch, short texts are also filled up to the
    longest one, and with 8 bits per number the score of a passage depends on the others next to it."""
    import numpy as np

    from app.retrieval.onnx_reranker import OnnxReranker

    class Tokenizer:
        def encode(self, _, text):
            width = len(text)
            return type("Read", (), {"ids": [int(text)] * width, "attention_mask": [1] * width, "type_ids": [0] * width})()

    class Model:
        sizes = []

        def run(self, _, given):
            self.sizes.append(given["input_ids"].shape)
            return [given["input_ids"][:, :1].astype(np.float32)]

    reranker = OnnxReranker.__new__(OnnxReranker)
    reranker._tokenizer, reranker._model = Tokenizer(), Model()
    numbers = [(7 * number) % 957 for number in range(957)]
    assert reranker.predict([("question", str(number)) for number in numbers]) == [float(number) for number in numbers]
    assert Model.sizes == [(1, len(str(number))) for number in numbers]
    assert reranker.predict([]) == []
