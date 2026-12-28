"""N10: test questions without users. A model writes them, and filters throw the bad ones away. First the filters are tried
on questions of which the truth is known."""

import inspect

import pytest
from app.evaluation import synthetic
from app.evaluation.dataset import EVALS_DIR, load_corpus, load_questions, read_question_file
from app.evaluation.synthetic import COPY, FILTERS, GOOD, NO_ANSWER, Draft, as_question, judge, known_drafts, measure_filters, synthetic_report

PASSAGE = "Tickets are handled daily. Each reset is written to the queue HD-RESET. The log is kept for 18 months."
DRAFT = Draft("How long does the help desk store its records of resets?", "For 18 months.", "The log is kept for 18 months.", PASSAGE, "a")


def never_similar(first, second):
    return [[0.0] * len(second) for _ in first]


def verdict(draft, known=(), similarity=never_similar, answer=lambda _: "18 months.", same=lambda *_: {"label": "same"}):
    return judge([draft], [list(known)], similarity, answer, same)[0]


def test_a_good_question_passes():
    assert verdict(DRAFT) is None


@pytest.mark.parametrize("quote", ["The log is kept for 20 months.", "", "18 months."])
def test_a_quote_must_be_in_the_passage_and_long_enough(quote):
    assert verdict(DRAFT._replace(quote=quote)) == FILTERS[0]


@pytest.mark.parametrize("question", [
    "What does the passage say about resets?", "How long is the log in the table below kept?", "Which queue is mentioned here?",
    "According to this section, how long is the log kept?", "What do the following paragraphs require?",
])  # fmt: skip
def test_a_question_must_not_point_at_a_text(question):
    assert verdict(DRAFT._replace(question=question)) == FILTERS[1]


def test_a_document_with_a_name_is_fine():
    assert verdict(DRAFT._replace(question="How long does the help desk runbook tell us to store the records of resets?")) is None


def test_a_question_must_not_hold_its_answer():
    assert verdict(DRAFT._replace(question="Are the records of resets stored for 18 months?")) == FILTERS[2]


def test_a_copy_of_another_question_is_rejected():
    assert verdict(DRAFT, known=["x"], similarity=lambda first, second: [[0.95]]) == COPY


@pytest.mark.parametrize("answer, label", [("NOT IN THE PASSAGE.", "same"), ("Two weeks.", "different")])
def test_another_model_must_find_the_same_answer(answer, label):
    assert verdict(DRAFT, answer=lambda _: answer, same=lambda *_: {"label": label}) == NO_ANSWER


def test_one_model_is_done_before_the_next_one_starts():
    """A small graphics card holds one model at a time, and loading takes seconds."""
    order = []
    judge([DRAFT] * 3, [[]] * 3, never_similar, lambda _: order.append("reader") or "18 months.", lambda *_: order.append("judge") or {"label": "same"})
    assert order == ["reader"] * 3 + ["judge"] * 3


def test_no_filter_uses_the_search_of_the_app():
    """Such a filter would keep only the questions that the search already finds."""
    assert not {"search", "retrieve", "engine"} & set(inspect.signature(judge).parameters)
    assert "retrieval" not in inspect.getsource(synthetic)


def test_the_known_bad_questions_each_have_one_mistake():
    queue = "Each reset is written to the queue HD-RESET."
    good = [DRAFT, Draft("Where are password resets of employees recorded?", "In HD-RESET.", queue, f"A plan. {queue}", "b")]
    cases = known_drafts(good, ["For 6 months.", "In a book."])
    assert all(len(items) == 2 for items in cases.values())

    def same(text, _):
        return {"label": "same" if any(d.answer in text and d.question in text for d in good) else "different"}

    def similarity(first, second):
        return [[1.0 if len(set(a.split()) & set(b.split())) >= len(a.split()) - 2 else 0.0 for b in second] for a in first]

    def reader(text):
        return "An answer." if any(d.passage in text and d.question in text for d in good) else "NOT IN THE PASSAGE"

    found = measure_filters(cases, similarity, reader, same)
    assert found[GOOD] == [None, None]
    assert all(all(verdicts) for kind, verdicts in found.items() if kind != GOOD)
    assert set(found["points at a text"]) == {FILTERS[1]} and set(found["answer in the question"]) == {FILTERS[2]}
    assert set(found["copy with typos"]) == {COPY}


def test_a_kept_question_says_that_it_is_synthetic():
    question = as_question(1, DRAFT, "a model")
    assert question.drafted_by == "a model (synthetic)" and question.notes.startswith("Synthetic") and question.review == "pending"


def test_the_passages_come_from_all_documents():
    items = [DRAFT._replace(doc=doc, passage=f"{doc}{n}") for doc, size in (("long", 50), ("short", 3)) for n in range(size)]
    chosen = synthetic.choose_passages(items, 6)
    assert [item.doc for item in chosen].count("short") == 3 and chosen == synthetic.choose_passages(items, 6)


def test_the_report_says_that_no_person_wrote_them():
    known = {GOOD: [None, None, COPY], "wrong answer": [NO_ANSWER, None]}
    found = {
        "dense": {"dev": {"a": 1.0, "b": 0.0}, "synthetic": {"s": 1.0, "t": 1.0}},
        "sparse": {"dev": {"a": 0.0, "b": 0.0}, "synthetic": {"s": 1.0, "t": 0.0}},
    }
    text = synthetic_report(known, [None, COPY], found, {"dev": 0.4, "synthetic": 0.7}, {n: n for n in "abst"}, {"writer": "w", "reader": "r"})
    assert "no person wrote or read them" in text and "wrongly reject 1 of 3 (33 %)" in text and "| wrong answer | 1 of 2 (50 %)" in text
    assert "A wrong answer is rejected in 50 % of the cases, and a good question in 33 %" in text
    assert "Both kinds of questions name `dense` as the best way and `sparse` as the worst." in text
    found["dense"]["synthetic"] = {"s": 0.0, "t": 0.0}
    text = synthetic_report(known, [None, COPY], found, {"dev": 0.4, "synthetic": 0.7}, {n: n for n in "abst"}, {"writer": "w", "reader": "r"})
    assert "The two kinds of questions do not agree on the best and the worst way." in text


def test_the_saved_questions_are_marked_and_separate_from_the_real_ones():
    path = EVALS_DIR / "synthetic" / "questions.jsonl"
    if not path.exists():
        pytest.skip("not written yet")
    questions, corpus = read_question_file(path), {doc.id: doc.text for doc in load_corpus()}
    assert questions and all(q.drafted_by.endswith("(synthetic)") and q.id.startswith("sy-") for q in questions)
    assert all(q.evidence[0].doc in corpus for q in questions)
    assert not {q.id for split in ("dev", "test", "tools") for q in load_questions(split)} & {q.id for q in questions}
