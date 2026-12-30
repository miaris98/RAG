"""The study of the two bonus rules. All cases here are SIMULATED."""

from datetime import datetime, timezone

import numpy as np
import pytest

from app.evaluation import bonus_study as study
from app.evaluation.dataset import EVALS_DIR, contains_quote, find_problems, load_corpus, load_questions
from app.evaluation.fusion_weights import Candidate, Case

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
YEAR = 365 * 86400
OLD_EDITION = {"sp800-63b-4": "sp800-63b-3", "sp800-61r3": "sp800-61r2", "csf-2.0": "csf-1.1"}


def case(right_rank):
    """20 passages in one ranking. One of them is right."""
    passages = [
        Candidate(id=f"p{rank}", parent=f"p{rank}", text=f"text {rank}", ranks=(rank, None, None),
                  parts=frozenset({0} if rank == right_rank else ()))
        for rank in range(1, 21)
    ]
    return Case(f"q{right_rank}", f"g{right_rank}", 1, passages, (1.0, 1.0, 0.85))


def about(**special):
    return {f"p{rank}": special.get(f"p{rank}", study.About(NOW - 3 * YEAR, 1)) for rank in range(1, 21)}


def test_the_formulas_are_the_ones_that_the_app_had():
    assert [study.version_bonus(number) for number in (0, 1, 2, 5, 11, 1000)] == [1.0, 1.0, 1.04, 1.16, 1.4, 1.4]
    assert study.age_bonus(NOW, NOW) == 1.0 and study.age_bonus(NOW + YEAR, NOW) == 1.0
    assert study.age_bonus(NOW - YEAR, NOW) == study.age_bonus(NOW - 9 * YEAR, NOW) == 0.8848


@pytest.mark.parametrize("way, found", [("Both rules", 1), ("Only the version", 1), ("Only the age", 0), ("No bonus", 0)])
def test_only_the_named_rule_works(way, found):
    result = study.compare([case(18)], about(p18=study.About(NOW - 3 * YEAR, 11)), NOW)
    assert result[way][0][0] == found


def test_the_age_counts_from_the_given_date():
    documents = about(p17=study.About(NOW - 2 * YEAR, 1))
    assert study.compare([case(17)], documents, NOW)["Only the age"][0][0] == 0, "after a year all are equally old"
    assert study.compare([case(17)], documents, NOW - 2 * YEAR)["Only the age"][0][0] == 1


def test_the_report_says_if_a_rule_is_clearly_better():
    cases = [case(rank) for rank in range(16, 21)]
    documents = about(**{f"p{rank}": study.About(NOW - 3 * YEAR, 11) for rank in range(16, 21)})
    result = study.compare(cases, documents, NOW)
    text = study.bonus_report([("Made-up questions", cases, "2026-01-01", result)])
    row = next(line for line in text.splitlines() if line.startswith("| Only the version"))
    assert "**better**" in row and "| 1.000 | +1.000" in row
    assert "| Only the age | 0.000 | the same for every question | no | " in text
    assert len({line.count("|") for line in text.splitlines() if line.startswith("|")}) == 1, "each row has all cells"
    assert study.changed_questions(cases, result, "Only the version") == [one.id for one in cases]
    assert np.all(result["No bonus"][:, 0] == 0)


def test_each_question_about_the_newest_edition_needs_the_newest_edition():
    questions, documents = load_questions("latest"), load_corpus()
    texts = {document.id: document.text for document in documents}
    assert len(questions) == 20 and find_problems(questions, documents) == []
    assert {question.review for question in questions} == {"ai_checked"}, "no person has read them"
    others = {question.group for split in ("dev", "test", "tools") for question in load_questions(split)}
    assert not {question.group for question in questions} & others
    for question in questions:
        for evidence in question.evidence:
            assert not contains_quote(texts[OLD_EDITION[evidence.doc]], evidence.quote), question.id
    assert EVALS_DIR.joinpath("questions", "latest.jsonl").exists()
