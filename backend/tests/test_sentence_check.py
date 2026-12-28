"""N37: every sentence of an answer is checked against the passages that it cites. The model is replaced here."""

import json

import pytest
from test_time_budget import QUESTION, FakeModel, passage, pipeline  # noqa: F401

from app.config import settings
from app.evaluation.dataset import EVALS_DIR
from app.evaluation.sentence_study import change_meaning, change_number, sentence_report, study
from app.guardrails import sentence_check
from app.guardrails.sentence_check import check_sentences, claims_of, places

NIGHT = "The backup of the database runs at night. It takes two hours. Nobody may stop it."
KEYS = "Each key is changed every 90 days. A lost key is replaced at once."


class Judge:
    """Proves a sentence if the place holds the given words, and remembers what it was asked."""

    def __init__(self, *needed):
        self.needed, self.pairs = needed, []

    def __call__(self, pairs):
        self.pairs += pairs
        return [0.9 if any(word in place for word in self.needed) else 0.1 for place, _ in pairs]


def texts(answer):
    return [claim.text for claim in claims_of(answer)]


# --- which sentences are checked ---


def test_a_sentence_keeps_the_passages_that_it_cites():
    claims = claims_of("The backup runs at night [Doc 1]. Keys change every 90 days. [Doc 2, Doc 3]\nNobody stops the job.")
    assert [(claim.text, claim.cited) for claim in claims] == [
        ("The backup runs at night.", (1,)), ("Keys change every 90 days.", (2, 3)), ("Nobody stops the job.", ()),
    ]  # fmt: skip


def test_abbreviations_do_not_end_a_sentence():
    text = "NIST SP 800-61 Rev. 2 describes this in Sec. 3 (e.g. The list of roles)."
    assert texts(text) == [text]


def test_words_around_the_claim_are_left_out():
    assert texts("[Doc 1] states that the backup runs at night.") == ["the backup runs at night."]
    assert texts("According to [Doc 1], the backup runs at night.") == ["the backup runs at night."]
    assert texts("- **The backup** runs at night.") == ["The backup runs at night."]


@pytest.mark.parametrize("no_claim", [
    "### According to internal documents:", "[Doc 1] Title: Backup | ChunkID: chk_1 | CalibratedRelevance: 0.4",
    "NIST SP 800-61 Rev. 2: Computer Security Incident Handling Guide", "Figure 4: The way of a backup",
    "The documents do not contain the name of the owner.", "Yes, it does.",
    "### According to the internet:\nThe backup of the moon runs every year.",
])  # fmt: skip
def test_headings_and_refusals_claim_nothing(no_claim):
    assert texts(no_claim) == []


def test_a_place_holds_the_sentences_around_it():
    assert list(places(NIGHT))[1] == NIGHT


# --- the check ---


def test_only_the_cited_passage_counts():
    (right,), (wrong,) = (
        check_sentences(f"Backups happen when it is dark [Doc {number}].", [NIGHT, KEYS], Judge("at night")) for number in (1, 2)
    )
    assert right.proven and not right.elsewhere
    assert not wrong.proven and wrong.elsewhere, "another passage proves it, so the citation is wrong"


def test_without_a_citation_any_passage_may_prove_it():
    (verdict,) = check_sentences("Backups happen when it is dark.", [KEYS, NIGHT], Judge("at night"))
    assert verdict.proven


def test_a_copied_sentence_needs_no_model():
    judge = Judge()
    copied, wrong = check_sentences(
        "The backup of the database runs at night [Doc 1]. Each key is changed every 90 days [Doc 1].", [NIGHT, KEYS], judge
    )
    assert copied.proven and not judge.pairs
    assert not wrong.proven and wrong.elsewhere


def test_a_copy_with_another_number_is_no_copy():
    (verdict,) = check_sentences("Each key is changed every 9 days [Doc 1].", [KEYS], Judge())
    assert not verdict.proven


def test_a_long_passage_does_not_make_the_check_endless():
    judge = Judge()
    check_sentences("Sentence number seven is about keys [Doc 1].", [" ".join(f"This is sentence {n}." for n in range(200))], judge)
    assert len(judge.pairs) <= 2 * sentence_check.PLACES


# --- in the pipeline ---


@pytest.fixture()
def judged(monkeypatch):
    judge = Judge("at night")
    monkeypatch.setattr(sentence_check.entailment, "prove", judge)
    monkeypatch.setattr(settings, "sentence_check", True)
    return judge


ANSWER = "Backups happen when it is dark [Doc 1]. The moon is made of cheese [Doc 1]. The backup runs at night [Doc 1]."


def test_the_trace_names_the_sentences_without_a_proof(pipeline, judged):  # noqa: F811
    pipeline.model = FakeModel(ANSWER)
    judged.needed = ()
    output = pipeline.ask(budget=None)
    assert output["trace"]["checked_sentences"] == 3
    assert [one["sentence"] for one in output["trace"]["unproven_sentences"]] == [
        "Backups happen when it is dark.", "The moon is made of cheese.",
    ]  # fmt: skip
    assert "made of cheese" in output["answer"], "the check is often wrong, so it only gives a hint"


def test_it_is_off_unless_somebody_turns_it_on(pipeline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sentence_check.entailment, "prove", None)
    trace = pipeline.ask(budget=None)["trace"]
    assert trace["checked_sentences"] is None and trace["unproven_sentences"] == []


def test_a_check_that_breaks_does_not_cost_the_answer(pipeline, judged, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sentence_check.entailment, "prove", lambda pairs: 1 / 0)
    pipeline.model = FakeModel(ANSWER)
    output = pipeline.ask(budget=None)
    assert "made of cheese" in output["answer"] and output["trace"]["checked_sentences"] is None


def test_a_slow_check_is_given_up(pipeline, judged, monkeypatch):  # noqa: F811
    import threading

    end = threading.Event()
    monkeypatch.setattr(sentence_check.entailment, "prove", lambda pairs: end.wait(20))
    pipeline.model = FakeModel(ANSWER)
    trace = pipeline.ask()["trace"]
    end.set()
    assert trace["skipped_steps"] == ["sentence_check"] and trace["checked_sentences"] is None and pipeline.seconds < 2


# --- the study ---


def test_simulated_errors_change_the_meaning():
    assert change_number("Keys change every 90 days.") == "Keys change every 181 days."
    assert change_number("SP 800-63 is a guide.") is None, "part of a name"
    assert change_meaning("Keys must change.") == "Keys must not change."
    assert change_meaning("Keys must not change.") is None


def test_the_report_counts_flags_against_labels():
    run = {
        "passages": {"c1": {"text": NIGHT}},
        "records": [{"id": "q1", "retrieved": [{"chunk": "c1", "in_prompt": True}],
                     "answer": "The backup of the database is at night. The moon is made of cheese."}],
    }  # fmt: skip
    labels = [{"id": "q1", "sentence": "The moon is made of cheese.", "label": "unsupported", "drawn": ["flagged", "random"]}]

    def prove(pairs):
        return [0.9 if "backup" in claim and "not" not in claim else 0.1 for _, claim in pairs]

    text = sentence_report(study(run, labels, prove) | {"seconds": [0.1]}, "test-model")
    assert "| entailment model | 1 | 1 | 100% | 1 of 1 |" in text
    assert '| an added "not" | 1 | 100% |' in text and "not from a person" in text


def test_the_labels_of_the_ai_say_that_they_are_not_from_a_person():
    rows = [json.loads(line) for line in (EVALS_DIR / "ai_grades" / "sentences.jsonl").read_text("utf-8").splitlines()]
    assert rows and all(row["graded_by"].startswith("AI") for row in rows)
    assert {row["label"] for row in rows} == {"supported", "unsupported", "wrong citation", "no claim", "unclear"}
