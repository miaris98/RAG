"""The same question in other words must find the same passages. These tests check the changes and the scores."""

import random
import re

import pytest

from app.evaluation import stability
from app.evaluation.dataset import load_questions
from app.evaluation.stability import KINDS, Found, change_question, other_order, typos
from app.retrieval.spelling import Vocabulary

QUESTION = "According to SP 800-171 Rev. 3, what does ERR_LEDGER_9042 mean for the WebAuthn gateway, please?"


def dev_questions():
    return [q for q in load_questions("dev") if q.expected == "answer" and q.evidence]


def test_the_same_seed_gives_the_same_change():
    for kind in KINDS:
        assert change_question(kind, QUESTION, 3) == change_question(kind, QUESTION, 3)
    assert len({change_question("one typo", QUESTION, seed).text for seed in range(20)}) > 10


def test_typos_hit_long_words_only_and_never_an_id():
    for question in [QUESTION, *(q.question for q in dev_questions())]:
        for seed in range(20):
            for count in (1, 2):
                result = typos(question, count, random.Random(seed))
                if result is None:
                    assert len(re.findall(r"\b[A-Za-z]{5,}\b", question)) < count
                    continue
                changed, made = result
                assert len(made) == count
                before, after = question.split(), changed.split()
                different = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
                assert 1 <= len(different) <= count
                assert not any(re.search(r"[\d_]", a) for a, _ in different)
                for right, typed in made.items():
                    assert len(right) >= 5 and typed != right and abs(len(typed) - len(right)) <= 1
                    assert sum(a != b for a, b in zip(right, typed)) >= 1 or len(right) != len(typed)


def test_all_four_kinds_of_typos_occur():
    lengths = {len(typed) - len(right) for seed in range(60)
               for right, typed in typos("gateway", 1, random.Random(seed))[1].items()}
    assert lengths == {-1, 0, 1}
    same = [typed for seed in range(60) for typed in typos("gateway", 1, random.Random(seed))[1].values()
            if len(typed) == 7]
    assert any(sorted(typed) == sorted("gateway") for typed in same)
    assert any(sorted(typed) != sorted("gateway") for typed in same)


def test_a_question_without_a_long_word_is_left_out():
    assert typos("What is ERR_1 in 800-171?", 1, random.Random(0)) is None
    assert change_question("two typos", "Which key?", 0) is None


def test_the_simple_changes():
    def changed(kind, text=QUESTION):
        return change_question(kind, text, 0).text

    assert changed("upper case") == QUESTION.upper() and changed("lower case") == QUESTION.lower()
    assert changed("no punctuation", "In 800-63B, is Rev. 3.1 of NIST's plan fine?") == (
        "In 800-63B is Rev 3.1 of NIST's plan fine"
    )
    assert changed("polite words around it", "What is it?") == "Hi, could you tell me: What is it? Thanks!"


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("According to SP 800-171 Rev. 3, what is it?", "What is it, according to SP 800-171 Rev. 3?"),
        ("I called. Per NIST's guide, what is it?", "I called. What is it, per NIST's guide?"),
        ("What is it, according to the guide?", "According to the guide, what is it?"),
        ("What is it?", None),
        ("In the plan, what is a, and what is b?", None),  # the part would only belong to the end
        ("For what time is it, and which one is it?", None),
        ("In May, we moved. What is it?", None),
    ],
)
def test_only_a_safe_part_is_moved(before, after):
    assert other_order(before) == after


def test_moving_a_part_keeps_all_words():
    moved = 0
    for question in dev_questions():
        if changed := other_order(question.question):
            moved += 1
            assert sorted(re.findall(r"\w+", changed.lower())) == sorted(re.findall(r"\w+", question.question.lower()))
    assert moved >= 5


# --- the measurement ---


class Asked:
    def __init__(self, number):
        self.id, self.group, self.question = f"q{number}", f"g{number // 2}", f"What about the gateway number {number}?"


def simulated_search(asked, text, way):
    """SIMULATED: finds everything, but only two of four passages if a word is wrong and nobody corrects it."""
    wrong = not {"about", "gateway", "number"} <= set(text.split())
    if wrong and way == "off" and text == text.lower().capitalize():
        return Found(("a", "b", "x", "y"), 0.0, 0.5, {})
    return Found(("a", "b", "c", "d"), 1.0, 1.0, {})


def test_the_scores_compare_with_the_unchanged_question():
    asked = [Asked(number) for number in range(12)]
    result = stability.measure(asked, simulated_search, ways=("off", "on"), seeds=3)
    off, on = result["off"], result["on"]
    assert off["unchanged"].same == {q.id: 1.0 for q in asked}
    assert off["upper case"].score("same").mean == 1.0
    assert off["one typo"].score("same").mean == pytest.approx(0.5)
    assert off["one typo"].score("recall").mean == 0.0 and off["one typo"].score("mrr").mean == 0.5
    assert off["one typo"].gain(off["unchanged"], "recall").mean == -1.0
    assert on["one typo"].gain(off["one typo"], "recall").mean == 1.0
    assert "other word order" not in off  # no question has a part that can be moved


def test_the_right_and_wrong_corrections_are_counted():
    made = {"gateway": "gatewya", "number": "numbre"}
    counts = stability.judge_corrections(made, {"gatewya": "gateway", "numbre": "numbers", "about": "abort"})
    assert counts == {"right": 1, "wrong": 1, "left": 0, "harmed": 1}
    assert stability.judge_corrections(made, {}) == {"right": 0, "wrong": 0, "left": 2, "harmed": 0}


def test_words_of_a_new_document_are_corrected_with_the_others():
    documents = {"one": ["the table and the zebra"], "two": ["the cable and the lable"], "three": ["cable cable"]}
    harm = stability.words_of_new_documents(
        documents, lambda passages: Vocabulary(range(len(passages)), passages), str.split
    )
    assert (harm["documents"], harm["words"], harm["unknown"]) == (3, 5, 3)  # only cable is in two documents
    assert harm["changed"] == len(harm["examples"]) > 0 and ("table", "cable") in harm["examples"]


def test_the_decision_needs_a_clear_gain_and_no_change_without_typos():
    asked = [Asked(number) for number in range(12)]
    result = stability.measure(asked, simulated_search, ways=("off", "on"), seeds=3)
    assert stability.decide(result) == ("on", [])

    def harmful(question, text, way):
        found = simulated_search(question, text, way)
        return found._replace(passages=("a", "b", "c", "z")) if way == "on" and text == question.question else found

    way, against = stability.decide(stability.measure(asked, harmful, ways=("off", "on"), seeds=3))
    assert way == "on" and against == ["unchanged"]

    def useless(question, text, way):
        return simulated_search(question, text, "off")

    way, against = stability.decide(stability.measure(asked, useless, ways=("off", "on"), seeds=3))
    assert "one typo" in against


def test_the_report_names_the_right_words_that_were_changed():
    asked = [Asked(number) for number in range(12)]

    def careless(question, text, way):
        return simulated_search(question, text, way)._replace(corrections={"about": "abort"} if way == "on" else {})

    result = stability.measure(asked, careless, ways=("off", "on"), seeds=3)
    assert result["on"]["unchanged"].harmed == {"about": "abort"}
    assert "about -> abort" in "\n".join(stability._meaning(result))


def test_the_report_holds_every_kind_and_the_decision():
    asked = [Asked(number) for number in range(12)]
    result = stability.measure(asked, simulated_search, ways=("off", "on"), seeds=3)
    extra = {"passages": 9, "words": 7, "ms": [1.0, 2.0], "build_ms": 3.0,
             "held_out": {"documents": 2, "words": 10, "unknown": 4, "changed": 1, "examples": [("a", "b")]}}
    text = stability.stability_report(result, 65, 3, extra)
    for kind in off_kinds(result):
        assert f"| {kind} |" in text
    assert "## How far to trust this" in text and "clear" in text.lower()


def off_kinds(result):
    return list(result["off"])
