"""The last step of the search: passages that repeat each other must not push out the right one."""

import random

import pytest

from app.evaluation import last_step as study
from app.models import RetrievedChunk

WORDS = [f"word{number}" for number in range(400)]


def passage(name, score, text, relevant=None):
    return RetrievedChunk(
        chunk_id=name, doc_id=name, parent_id=name, title="T", source="s", section=name, content=text, parent_content=text,
        calibrated_prob=score, is_relevant=score >= 0.25 if relevant is None else relevant,
    )  # fmt: skip


def related(rng, count, shared):
    """SIMULATED passages on one topic: `shared` of their 40 words are the same, as in any two texts on one topic."""
    return [" ".join([*WORDS[:shared], *rng.sample(WORDS[60:], 40 - shared)]) for _ in range(count)]


def names(passages):
    return [one.chunk_id for one in passages]


def test_the_old_step_throws_out_a_good_passage_that_is_no_copy():
    """The fault: all scores are close together, so the shared words of one topic decide."""
    same_topic, other = related(random.Random(1), 5, 16), " ".join(WORDS[200:240])
    offered = [passage(f"p{n}", 0.14 - n / 100, text) for n, text in enumerate([*same_topic, other])]
    assert "p4" not in names(study.mmr(offered, 5)) and "p5" in names(study.mmr(offered, 5))
    assert names(study.near_copies_last(offered, 5)) == names(study.WAYS[study.IN_THE_APP](offered, 5)) == ["p0", "p1", "p2", "p3", "p4"]


def test_near_copies_only_get_places_that_nobody_else_needs():
    [first, second, third] = related(random.Random(2), 3, 5)
    offered = [passage("a", 0.9, first), passage("copy", 0.8, first + " more"), passage("b", 0.5, second), passage("c", 0.1, third)]
    assert names(study.near_copies_last(offered, 3)) == ["a", "b", "c"]
    assert names(study.near_copies_last(offered, 4)) == ["a", "b", "c", "copy"]
    assert names(study.near_copies_last(offered[:2], 5)) == ["a", "copy"]
    assert study.near_copies_last([], 5) == []


def test_stretched_scores_use_the_whole_range():
    texts = related(random.Random(3), 6, 16)
    close = [passage(f"p{n}", 0.14 - n / 100, text) for n, text in enumerate(texts)]
    wide = [passage(f"p{n}", 1 - n / 5, text) for n, text in enumerate(texts)]
    assert names(study.stretched_mmr(close, 5)) == names(study.stretched_mmr(wide, 5)) == names(study.mmr(wide, 5))
    equal = [passage(f"p{n}", 0.1, text) for n, text in enumerate(texts)]
    assert len(study.stretched_mmr(equal, 5)) == 5


def test_the_scores_of_a_result():
    [first, second] = related(random.Random(4), 2, 3)
    offered = [passage("a", 0.9, first), passage("copy", 0.8, first), passage("b", 0.1, second)]
    case = study.Case("q", "g", 2, offered, [frozenset(), frozenset({1}), frozenset({2})], {})
    scores = study.score(case, offered)
    assert scores == {"evidence_recall": 1.0, "mrr": 0.5, "read": 0.5, "copies": 1.0}
    assert study.score(case, offered[:1]) == {"evidence_recall": 0.0, "mrr": 0.0, "read": 0.0, "copies": 0.0}


def measured(recall, mrr=0.5, read=0.5, copies=0.1, count=200):
    return {
        "evidence_recall": {str(n): float(n < recall * count) for n in range(count)},
        "mrr": {str(n): mrr for n in range(count)}, "read": {str(n): read for n in range(count)},
        "copies": {str(n): copies for n in range(count)},
    }  # fmt: skip


GROUPS = {str(n): str(n) for n in range(200)}
TODAY = {"generated": measured(0.70), "dev": measured(0.70)}


@pytest.mark.parametrize(
    "new, allowed, reason",
    [
        ({"generated": measured(0.80), "dev": measured(0.70)}, True, "clearly more evidence"),
        ({"generated": measured(0.705), "dev": measured(0.90)}, False, "generated"),
        ({"generated": measured(0.80), "dev": measured(0.69)}, False, "dev"),
        ({"generated": measured(0.80, mrr=0.4), "dev": measured(0.70)}, False, "MRR"),
        ({"generated": measured(0.80), "dev": measured(0.70, read=0.4)}, False, "reaches the model"),
        ({"generated": measured(0.80, copies=0.2), "dev": measured(0.70)}, False, "copies"),
    ],
)
def test_the_rule_for_a_change(new, allowed, reason):
    decision = study.decide(TODAY, new, GROUPS)
    assert decision.replace is allowed and reason in decision.reason


def test_the_yardstick_can_never_be_chosen():
    """Without the step nothing holds back near-copies, so its numbers are only there to compare."""
    results = {way: TODAY for way in study.WAYS}
    results[study.ONLY_SCORE] = {"generated": measured(0.99), "dev": measured(0.99)}
    assert study.choose(results, GROUPS)[0] is None
    results[study.STRETCHED] = {"generated": measured(0.80), "dev": measured(0.75)}
    results[study.COPIES_LAST] = {"generated": measured(0.80), "dev": measured(0.75)}
    assert study.choose(results, GROUPS)[0] == study.COPIES_LAST, "with the same evidence the simpler one wins"


def test_the_test_questions_only_say_yes_or_no():
    assert study.confirmed(measured(0.7), measured(0.7)) and study.confirmed(measured(0.7), measured(0.8))
    assert not study.confirmed(measured(0.7), measured(0.6))
    assert not study.confirmed(measured(0.7), measured(0.8, read=0.4))


def simulated_cases(kind, count):
    """SIMULATED: the evidence is in the fifth passage, which today's step throws out."""
    cases = []
    for number in range(count):
        texts = [*related(random.Random(number), 5, 16), " ".join(WORDS[200:240])]
        offered = [passage(f"p{n}", 0.14 - n / 100, text) for n, text in enumerate(texts)]
        answers = [frozenset({1}) if n == 4 else frozenset() for n in range(6)]
        cases.append(study.Case(f"{kind}{number}", f"{kind}{number}", 1, offered, answers, {step: 1.0 for step in study.STEPS}))
    return cases


@pytest.mark.parametrize(
    "new, allowed",
    [(measured(0.80), True), (measured(0.705), False), (measured(0.80, mrr=0.4), False), (measured(0.80, read=0.4), False)],
)
def test_the_rule_of_the_second_round_only_looks_at_new_questions(new, allowed):
    results = {"everyday": new, "generated": measured(0.0), "dev": measured(0.0)}
    assert study.decide_second_round({**TODAY, "everyday": measured(0.70)}, results, GROUPS).replace is allowed


def test_the_report_names_the_decision_and_what_it_cannot_say():
    cases = {"dev": simulated_cases("d", 10), "generated": simulated_cases("g", 40), "everyday": simulated_cases("e", 40)}
    text = study.last_step_report(cases, 5, test=simulated_cases("t", 5), fallback={"dev": cases["dev"]})
    assert "## If the reranker is missing" in text and "a lead and not a result" in text
    assert "| Questions without any passage | 10 of 10 | 10 of 10 | |" in text
    assert "**The step goes**" in text and "They confirm it." in text
    assert "easier than a real question" in text and "What this round got wrong" in text
    worse = [study.Case(c.id, c.group, 1, c.offered, [frozenset({1}) if n == 5 else frozenset() for n in range(6)], c.steps) for c in simulated_cases("t", 5)]
    assert "do not confirm" in study.last_step_report(cases, 5, test=worse)


def test_the_study_sees_what_the_app_does(monkeypatch):
    """With the small CI substitutes for the models. The study stops by itself if its copy of the last step differs."""
    import sys

    from app.evaluation import experiment
    from app.evaluation.dataset import load_corpus

    monkeypatch.syspath_prepend(str(experiment.EVALS_DIR.parent / "scripts"))
    monkeypatch.setattr(sys.stdout, "reconfigure", lambda **_: None, raising=False)
    import search_study

    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.hybrid import retrieval_engine

    for name in ("_embeddings", "_embeddings_backend", "_reranker", "_reranker_backend"):
        monkeypatch.setattr(ModelRegistry, name, getattr(ModelRegistry, name))
    version = experiment.load_version("baseline")
    try:
        experiment.use_ci_substitutes()
        experiment.index_corpus(version, load_corpus()[:2])
        questions = [q for q in search_study.answerable("dev") if {e.doc for e in q.evidence} <= {d.id for d in load_corpus()[:2]}][:3]
        cases = search_study.last_step_cases(version, questions)
    finally:
        retrieval_engine.clear()
    assert len(cases) == len(questions) > 0
    for case in cases:
        steps = [case.steps[step] for step in study.STEPS]
        assert steps[0] >= steps[1] >= steps[2] >= max(steps[3:]), "a step can only lose evidence"


def test_a_new_version_does_not_push_the_old_one_out_of_the_result(monkeypatch):
    """The fault that the study found. The reranker puts both versions on top, so both must be in the result."""
    from app.evaluation.experiment import use_ci_substitutes
    from app.models import ChunkRecord
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.explain import SearchWatch
    from app.retrieval.hybrid import retrieval_engine

    for name in ("_embeddings", "_embeddings_backend", "_reranker", "_reranker_backend"):
        monkeypatch.setattr(ModelRegistry, name, getattr(ModelRegistry, name))
    use_ci_substitutes()
    rng, rule = random.Random(5), " ".join(WORDS[:30])
    texts = {
        "old": f"Look-up secrets {rule} have at least 20 bits.", "new": f"Look-up secrets {rule} have at least 64 bits.",
        **{f"other-{n}": f"Look-up secrets {' '.join(rng.sample(WORDS[40:], 30))}" for n in range(8)},
    }  # fmt: skip

    class Reranker:
        def predict(self, pairs):
            """The two versions fit a little better than the rest, as with real models: all scores are close."""
            return [-2.0 if rule in text else -2.4 for _, text in pairs]

    ModelRegistry._reranker = Reranker()
    retrieval_engine.clear()
    try:
        retrieval_engine.add_chunks([
            ChunkRecord(chunk_id=name, doc_id=name, parent_id=name, title=name, source="s", section="", content=text, parent_content=text)
            for name, text in texts.items()
        ])  # fmt: skip
        watch = SearchWatch()
        found = names(retrieval_engine.retrieve(["How many bits do look-up secrets have"], top_k=5, watch=watch))
    finally:
        retrieval_engine.clear()
    assert {"old", "new"} <= set(found)
    assert found == [name for name, _ in watch.reranked[:5]], "the search returns the best passages of the reranker"
