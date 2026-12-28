"""N40: what if the documents know only half of a question? The app names the part for which it found nothing."""

import re

import pytest
from test_time_budget import QUESTION, pipeline  # noqa: F401

from app.agent import graph, nodes
from app.config import settings
from app.evaluation.dataset import load_questions
from app.evaluation.parts_study import BOTH, HALF, NOTHING, admits, join_questions, measure, parts_report, why_open
from app.guardrails.open_parts import MOST_PARTS, SENTENCE_RE, find_open_parts, note, split_parts
from app.models import QueryInput
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.semantic_cache import semantic_cache


@pytest.mark.parametrize("question, parts", [
    ("How long is the log kept?", ["How long is the log kept"]),
    ("How long is the log kept, and who may read it?", ["How long is the log kept", "who may read it"]),
    ("How long is the log kept and who may read it?", ["How long is the log kept", "who may read it"]),
    ("Who approves the plan? When does it start?", ["Who approves the plan", "When does it start"]),
    ("Where are backups and logs stored?", ["Where are backups and logs stored"]),
    ("If a laptop is lost, who do I call?", ["If a laptop is lost, who do I call"]),
    ("When a laptop is lost, who do I call and what do I tell them?", ["When a laptop is lost, who do I call", "what do I tell them"]),
    ("When must I call, and who answers?", ["When must I call", "who answers"]),
    ("Do we encrypt backups, logs and mails, or only backups?", ["Do we encrypt backups, logs and mails, or only backups"]),
    ("Tell me about backups.", ["Tell me about backups."]),
    ("", []),
])  # fmt: skip
def test_a_question_is_split_where_a_new_one_begins(question, parts):
    assert [part.text for part in split_parts(question)] == parts


def test_each_part_can_be_understood_alone():
    parts = split_parts("We run a small shop. How long is the log kept, and who may read it?")
    assert parts[0].search == "We run a small shop. How long is the log kept?"
    assert parts[1].search == "We run a small shop. How long is the log kept? who may read it?"


@pytest.mark.parametrize("question, searches", [
    # Two topics: the search for one must not hold the situation of the other
    ("A laptop was lost. Who do I call? Guests use our wifi. How is it kept apart?",
     ["A laptop was lost. Who do I call?", "Guests use our wifi. How is it kept apart?"]),
    # The second sentence goes on with the first topic, as its first word shows
    ("A laptop was lost. Who do I call? It was encrypted. Is a report needed?",
     ["A laptop was lost. Who do I call?", "A laptop was lost. It was encrypted. Is a report needed?"]),
    # What stands after the last question belongs to it
    ("Who do I call? How soon? I work at a bank.", ["I work at a bank. Who do I call?", "I work at a bank. How soon?"]),
    ("Guests use our wifi. How is it kept apart? Is that enough?",
     ["Guests use our wifi. How is it kept apart?", "Guests use our wifi. How is it kept apart? Is that enough?"]),
    # "they" means the rules of its own sentence, not the call
    ("Who do I call? How many rules exist, and how are they grouped?",
     ["Who do I call?", "How many rules exist?", "How many rules exist? how are they grouped?"]),
])  # fmt: skip
def test_each_part_gets_only_the_situation_that_belongs_to_it(question, searches):
    assert [part.search for part in split_parts(question)] == searches


def test_a_second_question_with_its_own_situation_is_searched_as_if_it_stood_alone():
    """Without one, nobody can tell if the situation of the first question still counts."""
    questions = {q.id: q.question for q in load_questions("dev")}
    tells = {name for name, text in questions.items() if not SENTENCE_RE.split(text)[0].endswith("?") and text.endswith("?")}
    pairs = [item for item in join_questions(load_questions("dev")) if "+" in item.id]
    checked = [item for item in pairs if item.id.split("+")[1] in tells and questions[item.id.split("+")[0]].endswith("?")]
    for item in checked:
        alone = [part.search for one in item.id.split("+") for part in split_parts(questions[one])]
        assert [part.search for part in split_parts(item.question)] == alone, item.id
    assert len(checked) > 20


def test_a_very_long_question_does_not_start_many_searches():
    assert len(split_parts(" ".join(f"What is number {n}?" for n in range(20)))) == MOST_PARTS


def documents(part):
    return [{"parent_content": "The log is kept for 18 months."}] if "log" in part else []


def test_only_the_part_without_an_answer_is_named():
    reads = lambda text: "Yes." if "18 months" in text and text.endswith("log kept?") else "No."  # noqa: E731
    assert find_open_parts("How long is the log kept? What is the fine for losing the log?", documents, reads) == ["What is the fine for losing the log"]
    assert find_open_parts("How long is the log kept? Who pays the rent?", documents, reads) == ["Who pays the rent"]


def test_a_simple_question_costs_nothing():
    def never(_):
        raise AssertionError("not needed")

    assert find_open_parts("Who pays the rent?", never, never) == [] and note([]) == ""


def test_a_wordy_reply_of_the_model_still_counts():
    for reply, is_open in (("Yes, a passage states it.", False), ("**yes**", False), ("No.", True), ("The passages say yes and no.", True)):
        assert bool(find_open_parts("How long is the log kept? How long is the log?", documents, lambda _: reply)) is is_open  # noqa: B023


# --- in the app ---


class Model:
    """Answers the question, and says for each part if the passage answers it."""

    def __init__(self):
        self.prompts = []

    def invoke(self, prompt, **_):
        self.prompts.append(prompt)
        text = ("no" if "fine" in prompt.split("QUESTION:")[-1] else "yes") if prompt.startswith("Read the passages") else "At night [Doc 1]."
        return type("Reply", (), {"content": text, "usage_metadata": {"input_tokens": 100, "output_tokens": 10}})()


TWO = f"{QUESTION} What is the fine for a missing backup?"


def ask(monkeypatch, on=True, **more):
    model = Model()
    monkeypatch.setattr(settings, "open_parts", on)
    monkeypatch.setattr(ModelRegistry, "get_llm", classmethod(lambda cls: model))
    semantic_cache.clear()
    output = graph.execute_rag_pipeline(QueryInput(text=TWO, enable_web_search=False, enable_semantic_cache=False, **more))
    return output, model


def test_the_answer_ends_with_the_open_part(pipeline, monkeypatch):  # noqa: F811
    output, model = ask(monkeypatch)
    assert output["trace"]["open_parts"] == ["What is the fine for a missing backup"]
    assert "I found nothing in the documents about this part" in output["answer"]
    assert output["trace"]["prompts"].keys() == {"pipeline_answer", "part_check"}
    assert output["trace"]["tokens_in"] == 100 * len(model.prompts), "the extra calls cost money too"


def test_it_is_off_by_default_and_then_costs_nothing(pipeline, monkeypatch):  # noqa: F811
    output, model = ask(monkeypatch, on=False)
    assert output["trace"]["open_parts"] is None and "I found nothing" not in output["answer"] and len(model.prompts) == 1


def test_a_failure_does_not_cost_the_answer(pipeline, monkeypatch):  # noqa: F811
    from app.guardrails import open_parts

    def broken(*_):
        raise RuntimeError("no connection")

    monkeypatch.setattr(open_parts, "is_open", broken)
    output, _ = ask(monkeypatch)
    assert output["trace"]["open_parts"] is None and "At night" in output["answer"]


def test_the_search_for_a_part_keeps_the_rights_of_the_user(pipeline, monkeypatch):  # noqa: F811
    seen = []
    usual = nodes.retrieval_engine.retrieve
    monkeypatch.setattr(nodes.retrieval_engine, "retrieve", lambda **options: seen.append(options) or usual(**options))
    ask(monkeypatch, user_roles=["public"])
    assert len(seen) == 3 and {tuple(options["user_roles"]) for options in seen} == {("public",)}
    assert len({options["tenant_id"] for options in seen}) == 1


# --- the study ---


def test_for_each_part_it_is_known_if_the_documents_answer_it():
    questions = load_questions("dev")
    joined = join_questions(questions)
    assert joined == join_questions(questions) and len({item.id for item in joined}) == len(joined)
    for item in joined:
        assert len(item.unknown) == len(split_parts(item.question)), item.id
        assert {BOTH: not any(item.unknown), HALF: len(set(item.unknown)) == 2, NOTHING: all(item.unknown)}.get(item.kind, True)
    first = [item.unknown[0] for item in joined if item.kind == HALF]
    assert 0.3 < sum(first) / len(first) < 0.7, "the open part must not always stand at the same place"


def test_a_wrong_hint_is_blamed_on_the_search_or_on_the_model():
    questions = [q for q in load_questions("dev") if q.expected == "answer" and q.user_roles == ["public"] and len(split_parts(q.question)) == 1]
    lost, empty, seen, blind = questions[:4]
    proof = " ".join(evidence.quote for q in (seen, blind) for evidence in q.evidence)
    places = {split_parts(q.question)[0].search: text for q, text in ((lost, "Something else."), (empty, ""), (seen, proof), (blind, proof))}
    causes = why_open([lost, empty, seen, blind], lambda part: places[part.search], lambda part, _: part.search == split_parts(seen.question)[0].search)
    assert causes == {"no passage": 1, "answer missing": 1, "answer overlooked": 1, "right": 1}


def test_an_answer_that_admits_a_gap_is_noticed():
    assert admits("The log is kept for 18 months. The documents do not mention a fine.")
    assert not admits("The log is kept for 18 months.\n\n### According to the internet:\nNo information was found.")


def test_the_report_counts_parts_and_questions():
    joined = join_questions(load_questions("dev"))
    truth = {part.search: unknown for item in joined for part, unknown in zip(split_parts(item.question), item.unknown)}
    rows = measure(joined, lambda _: "It is so.", lambda part: {"search": False, "model": truth[part.search]}, log=lambda _: None)
    text = parts_report(rows, {"no passage": 1, "answer missing": 2, "answer overlooked": 3, "right": 4, "luck": 1}, "a model")
    assert "Of 11 parts that the documents answer, the check calls 6 open" in text
    assert "| The passages hold the answer, and the model does not see it | 3 |" in text
    assert "it is right in 4 of 5 cases" in text
    used = next(line for line in text.splitlines() if line.startswith("| One of the two"))
    assert len(re.findall(r"\(100 %\)", used)) == 2 and "| 0 % (0 to" in used
    assert "names exactly the open one in 100 %" in text
    assert re.search(r"\| one of two parts \| 0 % \(0 to \d+\) \| always \|", text)
