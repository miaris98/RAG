"""N08: does more context help? The right passage stays, and useless ones are added around it."""

from app.evaluation.dataset import load_questions
from app.evaluation.useless_passages import ALONE, MOST, PLACES, SETTINGS, Setting, arrange, context_report, make_case, measure

QUESTION = next(q for q in load_questions("dev") if q.expected == "answer" and len(q.evidence) == 1)
QUOTE = QUESTION.evidence[0].quote


def passage(text, score=0.2):
    return {"chunk_id": f"chk_{abs(hash(text))}", "title": "A guide", "parent_content": text, "calibrated_prob": score}


RIGHT = passage(f"Before. {QUOTE} After.", score=0.8)
FOUND = [RIGHT, *(passage(f"Related passage {n}") for n in range(12)), passage("Related passage 0")]
EVERYTHING = [*FOUND, *(passage(f"Another passage {n}") for n in range(30))]
CASE = make_case(QUESTION, FOUND, EVERYTHING)


def test_the_useless_passages_are_the_best_of_the_search_without_the_answer():
    assert CASE.right == RIGHT
    assert [p["parent_content"] for p in CASE.related] == [f"Related passage {n}" for n in range(MOST)]


def test_passages_with_the_answer_in_other_words_are_not_called_useless():
    words = " ".join(options[0] for options in QUESTION.key_facts)
    case = make_case(QUESTION, [passage(f"In short: {words}."), *FOUND], EVERYTHING)
    assert not any(words in p["parent_content"] for p in [*case.related, *case.other])


def test_other_passages_were_not_found_by_the_search_and_are_the_same_in_each_run():
    texts = [p["parent_content"] for p in CASE.other]
    assert len(set(texts)) == MOST and not set(texts) & {p["parent_content"] for p in CASE.related} and RIGHT["parent_content"] not in texts
    assert make_case(QUESTION, FOUND, EVERYTHING).other == CASE.other


def test_a_question_without_one_passage_for_the_whole_answer_is_left_out():
    assert make_case(QUESTION, FOUND[1:], EVERYTHING[1:]) is None
    assert make_case(QUESTION, FOUND[:4], EVERYTHING) is None, "too few useless passages"


def test_the_right_passage_takes_each_place_and_no_score_gives_it_away():
    for extra in (2, 5, MOST):
        for place in PLACES:
            passages = arrange(CASE, Setting("related", extra, place))
            texts = [p["parent_content"] for p in passages]
            assert len(texts) == extra + 1
            assert texts.index(RIGHT["parent_content"]) == {"first": 0, "middle": extra // 2, "last": extra}[place]
            assert len({p["calibrated_prob"] for p in passages}) == 1
    assert len(arrange(CASE, ALONE)) == 1


def test_a_model_that_overlooks_the_middle_is_found():
    facts = " and ".join(options[0] for options in QUESTION.key_facts)

    def ask(question, passages):
        texts = [p["parent_content"] for p in passages]
        place = texts.index(RIGHT["parent_content"])
        seen = place in (0, len(texts) - 1)
        if len(texts) == 6 and not seen:  # the model got stuck in a loop, so nobody knows the number of tokens
            return {"answer": "", "tokens_in": None, "seconds": 9.0, "stuck": True}
        answer = facts if seen else "The documents do not contain this."
        return {"answer": answer, "tokens_in": 100 * len(texts), "seconds": 1.0, "stuck": False}

    rows = measure([CASE], ask, log=lambda _: None)
    assert len(rows) == len(SETTINGS)
    text = context_report(rows, {QUESTION.id: "group"}, "a model", asked=48)
    line = {row.split("|")[1].strip() + row.split("|")[2].strip(): row for row in text.splitlines() if row.startswith("| ")}
    assert "| 100 % " in line["10 that the search foundfirst"] and "| 0 % " in line["10 that the search foundmiddle"]
    assert "-100 points" in next(row for row in text.splitlines() if row.startswith("| Right passage in the middle"))
    assert "1 of the 48" in text
    assert "| 0 % " in line["5 that the search foundmiddle"] and "| 1 | n/a |" in line["5 that the search foundmiddle"]
    assert "| 0 | 1,100 |" in line["10 that the search foundfirst"]
