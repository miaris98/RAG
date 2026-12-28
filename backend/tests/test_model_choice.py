"""The comparison of other search models with those of the app. All tests use small stand-ins, no real model is loaded."""

import numpy as np
import pytest

from app import supply_chain
from app.evaluation import model_choice as mc
from app.evaluation.scoring import Estimate
from app.retrieval.hybrid import PurePythonBM25Okapi

GROUPS = {f"q{number}": f"g{number}" for number in range(20)}


def scores(recall, mrr=0.5):
    return {"evidence_recall": dict(zip(GROUPS, recall)), "mrr": dict.fromkeys(GROUPS, mrr)}


# --- the rule ---


def decide(new, ms=1.0, megabytes=1.0, old=None):
    old = old or scores([1.0, 0.0] * 10)
    return mc.decide(old, new, GROUPS, mc.Cost(10, 100), mc.Cost(10 * ms, 100 * megabytes))


def test_a_clearly_better_search_replaces_the_current_one_even_if_it_costs_more():
    assert decide(scores([1.0] * 20), ms=5, megabytes=5).replace


def test_an_equal_search_only_replaces_it_if_it_is_clearly_cheaper():
    same = scores([1.0, 0.0] * 10)
    assert not decide(same).replace
    assert not decide(same, ms=0.6).replace
    assert decide(same, ms=0.5).replace and decide(same, megabytes=0.4).replace
    assert not decide(same, ms=0.1, megabytes=2).replace, "faster, but it moves the cost to the memory"


def test_not_clear_is_not_the_same_as_equal():
    """The interval holds 0, but it also holds a large loss. Few questions must not count as a proof."""
    unsure = scores([1.0, 0.0] * 7 + [0.0, 1.0] * 3)
    decision = decide(unsure, ms=0.1)
    assert not decision.replace and "is possible" in decision.reason


def test_a_clear_loss_in_the_order_blocks_a_change():
    assert not decide(scores([1.0] * 20, mrr=0.2)).replace
    assert not decide(scores([1.0, 0.0] * 10, mrr=0.2), ms=0.1).replace


@pytest.mark.parametrize(
    "low, high, text", [(0.01, 0.2, "better"), (-0.2, -0.01, "worse"), (-0.1, 0.1, "not clear"), (0.0, 0.1, "not clear")]
)
def test_an_interval_that_holds_0_is_not_clear(low, high, text):
    assert mc.verdict(Estimate((low + high) / 2, low, high, 48)) == text


# --- the inverted index ---


def test_bm25_in_the_inverted_index_gives_the_scores_of_the_app():
    words = [["lock", "account", "lock"], ["account", "review"], ["log"], []]
    slow = PurePythonBM25Okapi(words)
    index = mc.InvertedIndex.of(mc.bm25_weights(slow), len(words))
    for question in (["lock"], ["account", "log", "unknown"], ["lock", "lock"], []):
        assert np.allclose(index.scores({word: float(question.count(word)) for word in question}), slow.get_scores(question))
    assert index.postings == 5 and index.nbytes == 5 * 8


def test_the_learned_index_multiplies_the_weights_of_question_and_passage():
    index = mc.InvertedIndex.of([{1: 0.5, 7: 2.0}, {7: 1.0}], 2)
    assert index.scores({7: 3.0, 1: 2.0}).tolist() == [7.0, 3.0]
    assert index.scores({99: 1.0}).tolist() == [0.0, 0.0]


def test_the_words_of_a_question_remember_the_question():
    """The engine hands only words to the word search, but a learned model needs the text."""
    words = mc.remembering(lambda text: text.lower().split())("Lock Account")
    assert words == ["lock", "account"] and words.text == "Lock Account"


# --- late interaction ---


def test_maxsim_adds_the_best_passage_token_of_each_question_token():
    question = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    passage = np.array([[1.0, 0.0], [0.6, 0.8]], dtype=np.float16)
    assert mc.maxsim(question, passage) == pytest.approx(1.8, abs=1e-3)


def test_the_late_reranker_reads_each_passage_only_once():
    read = []

    class Model:
        def question(self, text):
            return np.ones((1, 2), dtype=np.float32)

        def passages(self, texts):
            read.extend(texts)
            return [np.full((1, 2), len(text), dtype=np.float16) for text in texts]

    reranker = mc.LateReranker(Model())
    assert reranker.predict([("q", "a"), ("q", "bbb"), ("q", "a")]) == [2.0, 6.0, 2.0]
    assert reranker.predict([("other", "bbb")]) == [6.0]
    assert read == ["a", "bbb"]


def test_the_new_scores_get_the_range_of_the_old_ones_and_keep_their_order():
    """The app turns the score into a probability made for the old model. MaxSim is near 30, so all would become 1."""
    turn = mc.same_range([28.0, 30.0, 32.0], [-10.0, 0.0, 5.0])
    new = [turn(score) for score in (28.0, 30.0, 32.0)]
    assert new == sorted(new)
    assert np.mean(new) == pytest.approx(np.mean([-10, 0, 5])) and np.std(new) == pytest.approx(np.std([-10, 0, 5]))
    assert mc.same_range([3.0, 3.0], [1.0, 2.0])(3.0) == 1.5


def test_a_question_for_colbert_has_its_mark_and_is_filled_with_masks_that_the_model_does_not_read():
    ids, read = mc.late_question([5, 6, 7])
    assert ids[:5] == [mc.CLS, mc.QUESTION_MARK, 5, 6, 7] and ids[5] == mc.SEP
    assert len(ids) == len(read) == 32 and set(ids[6:]) == {mc.MASK} and read == [1] * 6 + [0] * 26
    assert len(mc.late_question(list(range(200, 240)))[0]) == 48, "the next multiple of 16"


def test_a_passage_for_colbert_is_cut_and_punctuation_gets_no_vector():
    ids, kept = mc.late_passage([5, 9, 6], skipped={9})
    assert ids == [mc.CLS, mc.PASSAGE_MARK, 5, 9, 6, mc.SEP] and kept == [0, 1, 2, 4, 5]
    assert len(mc.late_passage(list(range(1000)), skipped=set())[0]) == mc.LATE_LONGEST


# --- time and length ---


def test_the_ways_take_turns_and_the_first_call_does_not_count():
    calls, clock = [], iter(range(1000))
    ways = {"a": lambda q: calls.append(("a", q)), "b": lambda q: calls.append(("b", q))}
    result = mc.milliseconds(ways, ["x", "y"], rounds=2, clock=lambda: next(clock))
    assert result == {"a": 1000.0, "b": 1000.0}
    assert calls[:2] == [("a", "x"), ("b", "x")], "warm up"
    assert calls[2:6] == [("a", "x"), ("b", "x"), ("b", "y"), ("a", "y")]


def test_cut_passages_are_counted():
    assert mc.cut_passages([10, 256, 257, 900], 256) == 2


# --- the models ---


def test_every_candidate_has_a_licence_for_commercial_use_and_a_fixed_version():
    names = [one["model"] for one in (*mc.EMBEDDING_MODELS, *mc.SPARSE_MODELS, mc.LATE_MODEL)]
    assert len(names) == len(set(names)) and 4 <= len(mc.EMBEDDING_MODELS) <= 6
    for name in names:
        facts = supply_chain.model(name)
        assert facts["licence"] in {"Apache-2.0", "MIT", "BSD-3-Clause"}, name
        assert "model.safetensors" in facts["files"], name


def test_the_models_get_the_prefixes_of_their_model_cards():
    prefixes = {one["model"].split("/")[1]: (one["question"], one["passage"]) for one in mc.EMBEDDING_MODELS}
    sentence = "Represent this sentence for searching relevant passages: "
    assert prefixes["e5-small-v2"] == ("query: ", "passage: ")
    assert prefixes["bge-small-en-v1.5"] == prefixes["snowflake-arctic-embed-s"] == (sentence, "")
    assert prefixes["all-MiniLM-L6-v2"] == prefixes["granite-embedding-small-english-r2"] == ("", "")


# --- the reports ---


def row(name, recall, ms=10.0, megabytes=100.0, **extra):
    whole = scores(recall)
    return mc.Row(name, "Apache-2.0", mc.Cost(ms, megabytes), whole, whole, {"Dimensions": "384", **extra})


def test_the_report_shows_both_searches_the_rule_and_every_decision():
    rows = [row("now", [1.0, 0.0] * 10), row("new", [1.0] * 20, ms=30.0), row("bad", [0.0] * 20)]
    text = mc.report("Title", ["Measured so."], rows, GROUPS, 65, ["A note."], ["A limit."])
    assert "| new | 1.000 | +0.500" in text and "better" in text and "worse" in text
    assert "One search alone" in text and "The whole search" in text and "Dimensions" in text
    assert "**new:** a candidate to replace now" in text and "**bad:** keep now" in text
    assert "20 of the 65" in text and "2 candidates were" in text and "\u2014" not in text


def test_the_report_says_so_if_nothing_changed():
    text = mc.report("Title", [], [row("now", [1.0, 0.0] * 10), row("new", [1.0, 0.0] * 10)], GROUPS, 65, [], [])
    assert "none on any question" in text and "**new:** keep now" in text and "1 candidate was" in text
