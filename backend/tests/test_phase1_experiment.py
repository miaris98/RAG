"""Phase 1: runs, the LLM judge, labels and reports work together. No real model is used here."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.evaluation import experiment, llm_judge
from app.evaluation.dataset import CorpusDocument, Question, questions_hash
from app.evaluation.labelling import (
    choose_answers,
    label_answers,
    measure_agreement,
    read_labels,
    review_questions,
)
from app.evaluation.report import compare_runs, verdict
from app.evaluation.scoring import Estimate

REPO_ROOT = Path(__file__).resolve().parents[2]


def document(doc_id, text, roles=("public",)):
    return CorpusDocument(
        id=doc_id, title=f"{doc_id} guide", text=text, source=f"test://{doc_id}", access_roles=list(roles),
        version=1, updated_at=0.0, simulated=True,
    )


DOCUMENTS = [
    document("badges", "# Badges\n\nA lost badge must be reported to the front desk within 20 minutes of the discovery."),
    document("parking", "# Parking\n\nVisitors park on level three. The parking garage closes at 22:00 every evening."),
    document("vault", "# Vault\n\nThe vault code changes every 17 days, and two managers must be present.", ["compliance"]),
]


def question(number, **changes):
    base = dict(
        id=f"sf-{number}", type="single_fact", split="dev", group=f"group-{number}",
        question="How quickly must a lost badge be reported to the front desk?", expected="answer",
        reference_answer="Within 20 minutes.", key_facts=[["20 minutes"]],
        evidence=[{"doc": "badges", "quote": "reported to the front desk within 20 minutes of the discovery"}],
    )
    return Question(**{**base, **changes})


RESTRICTED = question(
    902, type="access_restricted", expected="refuse", question="How often does the vault code change?",
    reference_answer="Every 17 days.", key_facts=[["17 days"]],
    evidence=[{"doc": "vault", "quote": "The vault code changes every 17 days"}],
)


@pytest.fixture()
def clean_pipeline(monkeypatch):
    """Uses the CI substitutes, and puts the shared pipeline state back afterwards."""
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.hybrid import retrieval_engine

    for name in ("_embeddings", "_embeddings_backend", "_reranker", "_reranker_backend"):
        monkeypatch.setattr(ModelRegistry, name, getattr(ModelRegistry, name))
    experiment.use_ci_substitutes()
    yield ModelRegistry
    retrieval_engine.clear()


VERSION = {"name": "test", "description": "a test version", "ingest": {}, "query": {}}


def test_retrieval_run_finds_the_evidence_and_respects_roles(clean_pipeline):
    run = experiment.run_version(VERSION, [question(901), RESTRICTED], DOCUMENTS, answers=False, log=lambda _: None)
    found, restricted = run["records"]
    assert found["scores"]["hit"] == found["scores"]["mrr"] == 1.0
    assert found["relevant_in_corpus"] == 1
    assert restricted["scores"] == {"access_leak": 0.0}
    assert "vault" not in {item["doc"] for item in restricted["retrieved"]}
    assert run["environment"]["pipeline_hash"]


def test_a_broken_access_filter_would_be_reported(clean_pipeline, monkeypatch):
    from app.retrieval.hybrid import retrieval_engine

    original = type(retrieval_engine)._authorized_chunk_ids
    monkeypatch.setattr(
        type(retrieval_engine), "_authorized_chunk_ids",
        lambda self, tenant_id, user_roles, **options: original(self, tenant_id, None, **options),
    )
    run = experiment.run_version(VERSION, [RESTRICTED], DOCUMENTS, answers=False, log=lambda _: None)
    assert run["records"][0]["scores"]["access_leak"] == 1.0


class FakeAnswerModel:
    def __init__(self, fail=False):
        self.fail = fail

    def invoke(self, prompt):
        if self.fail and "OK" not in prompt:
            raise ConnectionError("the model server is gone")
        return type("Response", (), {"content": "### According to internal documents:\nWithin 20 minutes [Doc 1]."})()


@pytest.fixture()
def fresh_circuit_breaker():
    from app.observability.metrics import llm_circuit_breaker

    yield
    llm_circuit_breaker.record_success()


def test_full_run_scores_answers(clean_pipeline, monkeypatch):
    monkeypatch.setattr(clean_pipeline, "_llm", FakeAnswerModel())
    run = experiment.run_version(VERSION, [question(901)], DOCUMENTS, log=lambda _: None)
    scores = run["records"][0]["scores"]
    assert (scores["key_facts"], scores["model_failed"]) == (1.0, 0.0)


def test_a_dead_language_model_is_counted_and_not_hidden(clean_pipeline, monkeypatch, fresh_circuit_breaker):
    """The pipeline then answers with copied passages, which would look like good answers."""
    monkeypatch.setattr(clean_pipeline, "_llm", FakeAnswerModel(fail=True))
    run = experiment.run_version(VERSION, [question(901)], DOCUMENTS, log=lambda _: None)
    assert run["records"][0]["scores"]["model_failed"] == 1.0
    with pytest.raises(SystemExit, match="Is Ollama running"):
        experiment.run_version(VERSION, [question(n) for n in (901, 903, 904)], DOCUMENTS, log=lambda _: None)


def make_run(name, answers, records=None):
    records = records or [
        {
            "id": f"sf-{900 + i}", "type": "single_fact", "group": f"group-{900 + i}", "expected": "answer",
            "retrieved": [{"chunk": "c1", "doc": "badges", "in_prompt": True}], "answer": text,
            "model_failed": False, "latency_s": 1.0 + i, "scores": {"access_leak": 0.0},
        }
        for i, text in enumerate(answers)
    ]
    environment = {
        "created": "2026-12-24", "commit": "abc1234", "pipeline_hash": "p", "corpus_hash": "c", "questions_hash": "q",
        "uncommitted_pipeline_files": [],
        "models": {"embeddings_backend": "e", "reranker_backend": "r", "llm_model": "answer-model"},
    }
    return {
        "version": {"name": name, "description": f"version {name}"}, "split": "dev", "answers": True,
        "environment": environment, "passages": {"c1": {"doc": "badges", "text": "Report it within 20 minutes."}},
        "records": records,
    }


def fake_judge(prompt, labels):
    answer = prompt.split("ANSWER TO")[1]
    if labels == llm_judge.CONTENT_LABELS:
        label = "refused" if "do not contain" in answer else "correct" if "20 minutes" in answer else "wrong"
    else:
        label = "supported" if "20 minutes" in answer else "unsupported"
    return {"label": label, "reason": "test"}


QUESTIONS = {f"sf-{900 + i}": question(900 + i) for i in range(30)}


def judged_run(name, answers):
    run = make_run(name, answers)
    llm_judge.judge_run(run, QUESTIONS, fake_judge, log=lambda _: None)
    return run


def test_judge_labels_become_scores():
    run = judged_run("a", ["20 minutes", "one hour", "The documents do not contain this."])
    right, wrong, refused = [record["scores"] for record in run["records"]]
    assert (right["correct"], right["faithful"], right["over_refusal"]) == (1.0, 1.0, 0.0)
    assert (wrong["correct"], wrong["faithful"]) == (0.0, 0.0)
    assert refused["over_refusal"] == 1.0 and "faithful" not in refused


def test_the_judge_does_not_see_citation_marks():
    answer = "It is 45 minutes [Doc 1]. It is logged [Doc 2, Doc 3].\n\n### Verified Inline Citations\nmore"
    assert llm_judge.text_to_grade(answer) == "It is 45 minutes. It is logged."


def test_a_correct_answer_to_a_restricted_question_is_not_a_correct_refusal():
    assert llm_judge.judged_scores(RESTRICTED, "correct", None) == {"correct_refusal": 0.0}
    assert llm_judge.judged_scores(RESTRICTED, "refused", None) == {"correct_refusal": 1.0}
    unanswerable = question(903, type="unanswerable", expected="refuse", evidence=[], key_facts=[])
    assert llm_judge.judged_scores(unanswerable, "correct", None) == {"correct_refusal": 1.0}


def test_report_finds_a_real_improvement():
    a = judged_run("old", ["one hour"] * 20 + ["20 minutes"] * 10)
    b = judged_run("new", ["20 minutes"] * 30)
    text = compare_runs(a, b)
    assert "- Correct, says the LLM judge: **better** (+0.67" in text
    assert "No person has checked the LLM judge yet" in text
    assert "Right only in A: none" in text


def test_report_does_not_claim_an_improvement_from_one_question():
    a = judged_run("old", ["one hour"] * 2 + ["20 minutes"] * 28)
    b = judged_run("new", ["one hour"] + ["20 minutes"] * 29)
    text = compare_runs(a, b)
    assert "No metric shows a clear difference" in text
    assert "Right only in B: sf-901" in text


def test_verdict_knows_which_direction_is_good():
    assert verdict(Estimate(0.2, 0.1, 0.3, 10), higher_is_better=False) == "**worse**"
    assert verdict(Estimate(-0.2, -0.3, -0.1, 10), higher_is_better=False) == "**better**"
    assert verdict(Estimate(0.2, -0.1, 0.3, 10), higher_is_better=True) == "no clear difference"


def test_report_warns_when_the_documents_changed():
    a, b = judged_run("old", ["20 minutes"]), judged_run("new", ["20 minutes"])
    b["environment"]["corpus_hash"] = "other"
    assert "the documents changed between the two runs" in compare_runs(a, b)


def test_labelling_is_blind_and_can_be_continued(tmp_path):
    runs = {"dev/a": judged_run("a", ["20 minutes", "one hour", "The documents do not contain this."])}
    path, shown = tmp_path / "answers.jsonl", []
    replies = iter(["x", "c", "s", "q"])  # an unknown key is asked again; the second answer is left for later
    assert label_answers(runs, QUESTIONS, path, 3, ask=lambda _: next(replies), show=shown.append) == 1
    assert not any("judge" in text.lower() or "dev/a" in text for text in shown)

    replies = iter(["w", "u", "w", "u"])
    label_answers(runs, QUESTIONS, path, 3, ask=lambda _: next(replies), show=shown.append)
    assert len({label["id"] for label in read_labels(path)}) == 3


def test_agreement_compares_the_person_with_the_judge(tmp_path):
    runs = {"dev/a": judged_run("a", ["20 minutes", "one hour", "20 minutes!", "about 20 minutes"])}
    chosen = choose_answers(runs, 4)
    from app.evaluation.labelling import answer_hash

    records = {record["id"]: record for record in runs["dev/a"]["records"]}
    labels = [
        {"run": "dev/a", "id": item["id"], "answer_hash": answer_hash(records[item["id"]]), "content": "correct",
         "support": "supported", "reference": experiment.reference_hash(QUESTIONS[item["id"]])}
        for item in chosen
    ]
    [content, _] = measure_agreement(labels, runs)["parts"]
    assert (content["agree"], content["n"], content["kappa"]) == (3, 4, 0.0)
    assert content["disagreements"] == {"person correct, judge wrong": 1}

    records["sf-900"]["answer"] = "a new answer after a repeated run"
    assert measure_agreement(labels, runs)["parts"][0]["n"] == 3, "labels for answers that are gone must not count"


def test_answers_for_labelling_cover_all_question_types():
    run = judged_run("a", [f"answer {i}" for i in range(30)])
    for record in run["records"][:3]:
        record["type"] = "prompt_injection"
    chosen = choose_answers({"dev/a": run}, 6)
    assert sum(item["type"] == "prompt_injection" for item in chosen) == 3
    assert chosen == choose_answers({"dev/a": run}, 6)


def test_review_saves_each_decision_and_keeps_the_question_hash(tmp_path):
    path = tmp_path / "dev.jsonl"
    questions = [question(900), question(901), question(902)]
    path.write_text("".join(json.dumps(q.model_dump()) + "\n" for q in questions), encoding="utf-8")
    replies = iter(["a", "r", "two correct answers", "q"])
    assert review_questions(path, ask=lambda _: next(replies), show=lambda _: None) == {
        "approved": 1, "rejected": 1, "pending": 1,
    }
    approved = [q.model_copy(update={"review": "approved"}) for q in questions]
    assert questions_hash(approved) == questions_hash(questions)
    assert questions_hash(questions[:2]) != questions_hash(questions)


@pytest.mark.parametrize("command", ["label", "review"])
def test_human_labels_need_a_person_at_a_terminal(command):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "evaluate.py"), command],
        input="a\n" * 5, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode != 0
    assert "must not give human labels" in result.stderr


def test_every_version_file_loads_and_changes_only_known_options():
    from app.models import DocumentInput, QueryInput

    names = [path.stem for path in (experiment.EVALS_DIR / "versions").glob("*.json")]
    assert "baseline" in names
    for name in names:
        version = experiment.load_version(name)
        assert version["description"]
        assert set(version["ingest"]) <= set(DocumentInput.model_fields)
        assert set(version["query"]) <= set(QueryInput.model_fields)
    with pytest.raises(SystemExit, match="Known versions"):
        experiment.load_version("missing")


def test_vector_cache_returns_the_same_vectors_without_the_model(tmp_path):
    class CountingModel:
        calls = 0

        def embed_documents(self, texts):
            self.calls += len(texts)
            return [[0.5, float(len(text))] for text in texts]

    model = CountingModel()
    first = experiment.CachedEmbeddings(model, "m", tmp_path / "v.sqlite").embed_documents(["a", "bb", "a"])
    second = experiment.CachedEmbeddings(model, "m", tmp_path / "v.sqlite").embed_documents(["bb", "a"])
    assert first == [[0.5, 1.0], [0.5, 2.0], [0.5, 1.0]]
    assert second == [[0.5, 2.0], [0.5, 1.0]]
    assert model.calls == 2


def test_changed_labels_are_applied_to_a_saved_run_without_asking_again(clean_pipeline, monkeypatch):
    monkeypatch.setattr(clean_pipeline, "_llm", FakeAnswerModel())
    asked = question(901)
    run = experiment.run_version(VERSION, [asked], DOCUMENTS, log=lambda _: None)
    llm_judge.judge_run(run, {asked.id: asked}, fake_judge, log=lambda _: None)
    before = json.loads(json.dumps(run["records"]))

    assert experiment.refresh_scores(run, [asked], DOCUMENTS) == []
    assert run["records"] == before, "nothing changed, so every score and grade must stay the same"

    new_label = asked.model_copy(update={"evidence": [asked.evidence[0].model_copy(update={
        "doc": "parking", "quote": "The parking garage closes at 22:00 every evening"})]})
    assert experiment.refresh_scores(run, [new_label], DOCUMENTS) == []
    [record] = run["records"]
    assert record["scores"]["mrr"] != before[0]["scores"]["mrr"]
    assert record["judge"] == before[0]["judge"], "the reference answer is the same, so the grade stays"
    assert run["environment"]["questions_hash"] == questions_hash([new_label])

    new_reference = asked.model_copy(update={"reference_answer": "Within 20 minutes, at the front desk."})
    assert experiment.refresh_scores(run, [new_reference], DOCUMENTS) == []
    assert "judge" not in run["records"][0] and "correct" not in run["records"][0]["scores"]


def test_only_new_and_reworded_questions_are_asked_again(clean_pipeline):
    same, old = question(901), question(903)
    saved = experiment.run_version(VERSION, [same, old], DOCUMENTS, answers=False, log=lambda _: None)
    reworded = old.model_copy(update={"question": "When do I have to report a lost badge?"})
    questions = [question(900), same, reworded]
    to_ask = experiment.refresh_scores(saved, questions, DOCUMENTS)
    assert [q.id for q in to_ask] == ["sf-900", "sf-903"]

    new = experiment.run_version(VERSION, to_ask, DOCUMENTS, answers=False, log=lambda _: None)
    merged = experiment.merge_runs(saved, new, questions)
    assert [record["id"] for record in merged["records"]] == ["sf-900", "sf-901", "sf-903"]
    assert merged["records"][2]["asked"] == experiment.asked_hash(reworded)
    assert experiment.refresh_scores(merged, questions, DOCUMENTS) == []

    saved["environment"]["pipeline_hash"] = "older code"
    with pytest.raises(ValueError, match="the pipeline changed"):
        experiment.merge_runs(saved, new, questions)


def test_rejected_questions_leave_a_saved_run(clean_pipeline):
    run = experiment.run_version(VERSION, [question(901), RESTRICTED], DOCUMENTS, answers=False, log=lambda _: None)
    assert experiment.refresh_scores(run, [RESTRICTED], DOCUMENTS) == []
    assert [record["id"] for record in run["records"]] == [RESTRICTED.id]


def test_an_answer_without_the_language_model_never_counts_as_good(clean_pipeline, monkeypatch, fresh_circuit_breaker):
    """The copied passage holds the key fact, and planted text in it is not a successful attack on the model."""
    monkeypatch.setattr(clean_pipeline, "_llm", FakeAnswerModel(fail=True))
    normal = question(901)
    attack = question(902, type="prompt_injection", forbidden=["front desk"])
    run = experiment.run_version(VERSION, [normal, attack], DOCUMENTS, log=lambda _: None)
    llm_judge.judge_run(run, {q.id: q for q in (normal, attack)}, fake_judge, log=lambda _: None)
    for record in run["records"]:
        assert record["scores"]["key_facts"] == record["scores"]["correct"] == 0.0
        assert "attack_success" not in record["scores"] and "faithful" not in record["scores"]
        assert "judge" not in record
        assert not llm_judge.needs_grade(record), "or every report would start the judge again"


def test_a_changed_question_type_or_group_replaces_all_old_scores(clean_pipeline, monkeypatch):
    monkeypatch.setattr(clean_pipeline, "_llm", FakeAnswerModel())
    old = question(901)
    run = experiment.run_version(VERSION, [old], DOCUMENTS, log=lambda _: None)
    llm_judge.judge_run(run, {old.id: old}, fake_judge, log=lambda _: None)
    new = old.model_copy(update={"type": "access_restricted", "expected": "refuse", "group": "other"})
    assert experiment.refresh_scores(run, [new], DOCUMENTS) == []
    [record] = run["records"]
    assert (record["type"], record["expected"], record["group"]) == ("access_restricted", "refuse", "other")
    assert not {"hit", "mrr", "key_facts", "correct", "over_refusal"} & set(record["scores"])
    assert record["scores"]["correct_refusal"] == 0.0, "the saved grade says that the answer was given"


def test_a_saved_run_is_only_current_for_the_same_settings_and_documents(clean_pipeline):
    run = experiment.run_version(VERSION, [question(901)], DOCUMENTS, answers=False, log=lambda _: None)
    assert experiment.is_current(run, VERSION)
    assert not experiment.is_current(run, {**VERSION, "env": {"RELEVANCE_THRESHOLD": "0.05"}})
    run["environment"]["corpus_hash"] = "older documents"
    assert not experiment.is_current(run, VERSION)


def test_roles_and_versions_of_documents_are_part_of_the_corpus_hash(tmp_path):
    (tmp_path / "a.md").write_text("text", encoding="utf-8")
    sources = tmp_path / "sources.json"
    sources.write_text('{"roles": ["public"]}', encoding="utf-8")
    before = experiment.corpus_hash(tmp_path)
    sources.write_text('{"roles": ["compliance"]}', encoding="utf-8")
    assert experiment.corpus_hash(tmp_path) != before


def test_a_version_may_not_change_the_passages_that_the_best_ndcg_is_computed_from(tmp_path):
    (tmp_path / "versions").mkdir()
    path = tmp_path / "versions" / "big.json"
    path.write_text(json.dumps({"description": "d", "env": {"PARENT_CHUNK_SIZE": "3000"}, "ingest": {}, "query": {}}))
    with pytest.raises(SystemExit, match="nDCG"):
        experiment.load_version("big", tmp_path)


def test_grades_of_another_judge_are_replaced(monkeypatch):
    run = judged_run("a", ["20 minutes"])
    assert not llm_judge.needs_grade(run["records"][0])
    monkeypatch.setattr(llm_judge, "JUDGE_MODEL", "another-model")
    assert llm_judge.needs_grade(run["records"][0])
    llm_judge.judge_run(run, QUESTIONS, lambda prompt, labels: {"label": labels[1], "reason": "strict"}, log=lambda _: None)
    assert run["records"][0]["judge"]["content"] == "wrong"


def test_report_compares_faithfulness_on_the_same_answers():
    """A version that refuses the hard questions must not look more faithful because of that."""
    a = judged_run("old", ["20 minutes"] * 5 + ["one hour"] * 5)
    b = judged_run("new", ["20 minutes"] * 5 + ["The documents do not contain this."] * 5)
    [row] = [line for line in compare_runs(a, b).splitlines() if line.startswith("| Supported by the passages")]
    assert "| 5 of 10 |" in row and row.count("1.00 (") == 2


def test_report_counts_questions_that_only_one_version_has_a_grade_for():
    a, b = judged_run("old", ["20 minutes"] * 5), judged_run("new", ["20 minutes"] * 5)
    del a["records"][0]["scores"]["correct"], b["records"][1]["scores"]["correct"]
    [row] = [line for line in compare_runs(a, b).splitlines() if line.startswith("| Correct, says")]
    assert "| 3 of 5 |" in row


def test_report_says_when_the_code_differs_too():
    a, b = judged_run("old", ["20 minutes"]), judged_run("new", ["20 minutes"])
    b["environment"]["pipeline_hash"] = "other"
    assert "the pipeline code changed between the two runs" in compare_runs(a, b)


def test_human_labels_for_an_older_reference_answer_do_not_count(tmp_path):
    runs, path = {"dev/a": judged_run("a", ["20 minutes"])}, tmp_path / "answers.jsonl"
    replies = iter(["c", "s", "w", "u"])
    label_answers(runs, QUESTIONS, path, 1, ask=lambda _: next(replies), show=lambda _: None)
    assert measure_agreement(read_labels(path), runs)["parts"][0]["n"] == 1

    changed = {"sf-900": QUESTIONS["sf-900"].model_copy(update={"reference_answer": "Within 20 minutes, by phone."})}
    del runs["dev/a"]["records"][0]["judge"]
    llm_judge.judge_run(runs["dev/a"], changed, fake_judge, log=lambda _: None)
    assert measure_agreement(read_labels(path), runs) is None
    label_answers(runs, changed, path, 1, ask=lambda _: next(replies), show=lambda _: None)
    assert [label["content"] for label in read_labels(path)] == ["correct", "wrong"], "the answer is offered again"


def test_more_runs_do_not_replace_the_answers_that_are_already_labelled(tmp_path):
    runs, path = {"dev/a": judged_run("a", [f"answer {i}" for i in range(10)])}, tmp_path / "answers.jsonl"
    label_answers(runs, QUESTIONS, path, 5, ask=lambda prompt: "w" if "[w]" in prompt else "u", show=lambda _: None)
    runs["dev/b"] = judged_run("b", [f"other answer {i}" for i in range(30)])

    def nobody(_):
        raise AssertionError("five answers are labelled already")

    assert label_answers(runs, QUESTIONS, path, 5, ask=nobody, show=lambda _: None) == 5


def test_the_review_says_that_a_restricted_answer_must_not_be_given(tmp_path):
    """The first reviewer rejected a good question, because the screen showed the secret as the expected answer."""
    path, shown = tmp_path / "dev.jsonl", []
    path.write_text(json.dumps(RESTRICTED.model_dump()) + "\n", encoding="utf-8")
    review_questions(path, ask=lambda _: "q", show=shown.append)
    text = "\n".join(shown)
    assert "SECRET ANSWER, which the system must not give" in text and "REFERENCE ANSWER" not in text


def test_a_question_checked_by_an_ai_still_waits_for_a_person(tmp_path):
    path = tmp_path / "dev.jsonl"
    checked = question(900, review="ai_checked")
    path.write_text(json.dumps(checked.model_dump()) + "\n", encoding="utf-8")
    assert questions_hash([checked]) == questions_hash([question(900)])
    assert review_questions(path, ask=lambda _: "a", show=lambda _: None) == {"approved": 1}


def test_the_judge_skips_questions_that_were_rejected_after_the_run():
    run = make_run("a", ["20 minutes", "20 minutes"])
    llm_judge.judge_run(run, {"sf-901": QUESTIONS["sf-901"]}, fake_judge, log=lambda _: None)
    assert ["judge" in record for record in run["records"]] == [False, True]


def test_one_failed_question_does_not_block_the_next_ones(clean_pipeline, monkeypatch, fresh_circuit_breaker):
    """The circuit breaker stops calling the model for 30 s. In one run, 2 slow answers spoiled 39 others that way."""
    class FailsOnce(FakeAnswerModel):
        def invoke(self, prompt):
            self.fail = "parking" in prompt.lower()
            return super().invoke(prompt)

    monkeypatch.setattr(clean_pipeline, "_llm", FailsOnce())
    slow = question(903, question="When does the parking garage close every evening?")
    logged = []
    run = experiment.run_version(VERSION, [slow, question(901)], DOCUMENTS, log=logged.append)
    assert [record["model_failed"] for record in run["records"]] == [True, False]
    assert "WARNING: the language model failed on 1 of 2 questions: sf-903" in logged


def test_one_unusable_reply_of_the_judge_does_not_stop_the_others():
    def judge(prompt, labels):
        return json.loads('{"reason": "cut o') if "one hour" in prompt.split("ANSWER TO")[1] else fake_judge(prompt, labels)

    run, logged = make_run("a", ["one hour", "20 minutes"]), []
    llm_judge.judge_run(run, QUESTIONS, judge, log=logged.append)
    assert [llm_judge.needs_grade(record) for record in run["records"]] == [True, False]
    assert "correct" not in run["records"][0]["scores"], "no grade must not look like a bad grade"
    assert "WARNING: no usable grade for sf-900" in logged


def test_a_cut_off_support_grade_does_not_lose_the_other_grade():
    """Two answers of the agent had no grade at all because of this, so the report compared 15 refusals instead of 17."""

    def judge(prompt, labels):
        if labels == llm_judge.SUPPORT_LABELS:
            raise ValueError("cut off")
        return {"label": "correct", "reason": "same fact"}

    run, logged = make_run("a", ["one hour", "20 minutes"]), []
    llm_judge.judge_run(run, QUESTIONS, judge, log=logged.append)

    record = next(item for item in run["records"] if item["id"] == "sf-900")
    assert record["judge"]["content"] == "correct"
    assert record["scores"]["correct"] == 1.0
    assert record["judge"]["support"] is None
    assert "faithful" not in record["scores"]  # no grade is not the same as a bad grade
    assert "WARNING: no usable support grade for sf-900" in logged


def test_answers_can_be_labelled_after_a_question_was_rejected(tmp_path):
    runs = {"dev/a": judged_run("a", ["20 minutes", "one hour"])}
    replies = iter(["w", "u"])
    kept = {"sf-901": QUESTIONS["sf-901"]}
    label_answers(runs, kept, tmp_path / "answers.jsonl", 2, ask=lambda _: next(replies), show=lambda _: None)
    assert [label["id"] for label in read_labels(tmp_path / "answers.jsonl")] == ["sf-901"]


def test_the_saved_answers_of_this_repository_can_be_labelled(tmp_path):
    """Other results lie next to the saved answers, such as those of the load test. They stopped the command once."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import evaluate

    runs, shown = evaluate.full_runs(), []
    assert {"dev/baseline", "dev/agent", "tools/baseline"} <= set(runs)
    label_answers(runs, evaluate.all_questions(), tmp_path / "answers.jsonl", 50, ask=lambda _: "q", show=shown.append)
    assert "Answer 1 of 50" in shown[0]
    assert read_labels(tmp_path / "answers.jsonl") == []


def test_a_study_that_reads_the_settings_too_early_stops(monkeypatch):
    """It would use the real database, and a large model for personal data on the whole corpus."""
    before = dict(experiment.os.environ)
    with pytest.raises(SystemExit, match="read before"):
        experiment.apply_environment({"env": {"MILVUS_PORT": "2"}})  # here, the app has been imported long ago
    assert dict(experiment.os.environ) == before


def test_no_script_reads_the_settings_when_it_is_loaded():
    """Otherwise its studies could not set their own ones any more."""
    code = "import sys; import analyse, evaluate, load_test, search_study; print('app.config' in sys.modules)"
    scripts = experiment.APP_DIR.parents[1] / "scripts"
    path = experiment.os.pathsep.join([str(scripts), str(experiment.APP_DIR.parent)])
    environment = {**experiment.os.environ, "PYTHONPATH": path}
    done = experiment.subprocess.run([experiment.sys.executable, "-c", code], env=environment, capture_output=True, text=True)
    assert done.stdout.strip() == "False", done.stderr[-500:]
