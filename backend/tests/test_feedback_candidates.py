"""N49: a bad rating becomes a candidate for a test question. Only a person at a terminal can accept it."""

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from api_client import signed_client
from test_phase1_experiment import clean_pipeline  # noqa: F401

import main
from app.agent.operations import Caller
from app.agent.sessions import AgentSessions
from app.config import settings
from app.data import erasure
from app.data.erasure import erase_document, erase_person
from app.evaluation import candidates
from app.evaluation.candidates import CandidateStore, review_candidates
from app.evaluation.dataset import EVALS_DIR, load_corpus, load_questions, read_question_file
from app.evaluation.labelling import review_questions
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput
from app.observability.tracing import trace_collector
from app.retrieval.hybrid import retrieval_engine

ROOT = Path(__file__).resolve().parents[2]
RITA = Caller("rita", "default", ("public",))
MO = Caller("mo", "default", ("public",))
QUESTION = "How long are backups of the wiki kept?"


@pytest.fixture
def store(tmp_path, monkeypatch, clean_pipeline):  # noqa: F811
    one = CandidateStore(str(tmp_path / "candidates.sqlite"))
    monkeypatch.setattr(candidates, "candidate_store", one)
    monkeypatch.setattr(erasure, "agent_sessions", AgentSessions(":memory:"))  # else erasing a person creates a real file
    monkeypatch.setattr(settings, "feedback_candidates", True)
    retrieval_engine.clear()
    yield one
    one.close()
    retrieval_engine.clear()


@pytest.fixture
def document():
    return ingestion_pipeline.ingest(DocumentInput(title="Wiki", content="Backups of the wiki are kept for 35 days."))["doc_id"]


def trace(question=QUESTION, documents=(), tenant="default", roles=("public",)):
    """What a real answer leaves behind. See the test of the endpoint for the whole way."""
    record = {
        "trace_id": f"t{len(trace_collector._by_id)}-{question[:5]}", "query": question, "tenant_id": tenant,
        "user_roles": list(roles), "retrieved_doc_ids": list(documents),
    }  # fmt: skip
    trace_collector._by_id[record["trace_id"]] = record
    return record["trace_id"]


@pytest.fixture(autouse=True)
def own_traces(monkeypatch):
    monkeypatch.setattr(trace_collector, "_by_id", {})


def on_disk(folder):
    return b"".join(file.read_bytes() for file in folder.rglob("*") if file.is_file()).decode("utf-8", "replace")


# --- a bad rating becomes a candidate ---


def test_a_bad_rating_over_the_api_becomes_a_candidate_with_its_documents(store, document):
    client = signed_client(main.app, "public", subject="rita")
    events = client.post("/query-stream", json={"text": QUESTION, "enable_web_search": False}).text
    last = json.loads(events.strip().splitlines()[-1].removeprefix("data: "))
    body = {"rating": "down", "query": "something else", "trace_id": last["trace"]["trace_id"], "comment": "It is 40 days."}
    before = client.post("/feedback", json={**body, "rating": "up"}).json()
    assert store.groups() == [], "a good rating is no candidate"
    after = client.post("/feedback", json=body).json()
    assert set(before) == set(after), "the answer does not change"
    [found] = store.groups()
    assert found.wordings == [QUESTION], "the question comes from the trace, not from the request"
    assert (found.count, found.reasons, found.documents) == (1, ["It is 40 days."], [document])
    client.post("/feedback", json={**body, "rating": "up"})
    assert store.groups() == [], "the user changed their mind"


def test_nobody_else_can_withdraw_or_change_a_rating(store):
    trace_id = trace()
    candidates.rated(trace_id, "down", "says rita", RITA)
    for who in (MO, Caller()):
        candidates.rated(trace_id, "up", "", who)
        candidates.rated(trace_id, "down", "changed", who)
    assert store.groups()[0].reasons == ["says rita"]


def test_nothing_is_kept_unless_the_operator_wants_it(store, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "feedback_candidates", False)
    candidates.rated(trace(), "down", "wrong", RITA)
    assert list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    assert settings.feedback_candidates is False, "off is the default"


@pytest.mark.parametrize("who, record", [
    (RITA, None),
    (RITA, {"tenant": "acme"}),
    (RITA, {"roles": ("public", "admin")}),
    (RITA, {"question": ""}),
    (RITA, {"documents": ["doc_erased"]}),
])  # fmt: skip
def test_a_rating_without_an_answer_that_this_caller_could_get_is_ignored(store, who, record):
    trace_id = "unknown" if record is None else trace(**record)
    candidates.rated(trace_id, "down", "", who)
    candidates.rated(None, "down", "", who)
    assert store.groups() == []


def test_a_problem_with_the_file_never_stops_the_feedback(store, tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "candidate_store", CandidateStore(str(tmp_path)))  # a folder
    body = {"rating": "down", "query": QUESTION, "trace_id": trace()}
    assert signed_client(main.app, "public").post("/feedback", json=body).status_code == 200


def test_the_file_does_not_grow_without_limit(store, monkeypatch):
    monkeypatch.setattr(candidates, "MAX_RATINGS", 3)
    for n in range(5):
        candidates.rated(trace(f"What is the number of building {n}?"), "down", "", Caller())
    assert len(store.groups()) == 3


# --- near-equal questions are one candidate ---


def test_ten_people_with_the_same_problem_give_one_candidate_with_a_count_of_ten(store):
    same = (QUESTION, "how long are wiki backups kept", "How long do you keep the backup of the wiki??", "WIKI BACKUPS: kept how long?")
    for n in range(10):
        candidates.rated(trace(same[n % 4]), "down", "", Caller(f"user{n}", "default", ("public",)))
    candidates.rated(trace("Who approves access to the vault?"), "down", "", RITA)
    first, second = store.groups()
    assert (first.count, second.count) == (10, 1)
    assert set(first.wordings) == set(same)


def test_one_person_who_clicks_ten_times_counts_once(store):
    for _ in range(10):
        candidates.rated(trace(), "down", "", RITA)
    candidates.rated(trace(), "down", "", MO)
    candidates.rated(trace(), "down", "", Caller())
    candidates.rated(trace(), "down", "", Caller())
    assert store.groups()[0].count == 4, "rita, mo, and two ratings without a name, which cannot be told apart"


@pytest.mark.parametrize("a, b", [
    ("How long are backups kept in version 1.1?", "How long are backups kept in version 2.0?"),
    ("What does assurance level 2 need?", "What does assurance level 3 need?"),
    ("Which users must rotate their password?", "Which users must not rotate their password?"),
    ("How do I reset my VPN password?", "How do I reset my email password?"),
    ("Who?", "Why?"),
])  # fmt: skip
def test_questions_that_need_other_answers_stay_apart(store, a, b):
    candidates.rated(trace(a), "down", "", RITA)
    candidates.rated(trace(b), "down", "", MO)
    assert len(store.groups()) == 2


def test_questions_of_the_evaluation_set_are_not_put_together():
    """135 real questions, each asked for a reason of its own. The few that share almost all words are listed."""
    questions = [q for split in ("dev", "tools") for q in load_questions(split)]
    joined = [(a.id, b.id) for n, a in enumerate(questions) for b in questions[n + 1:] if candidates.same_question(a.question, b.question)]
    assert joined == []


def test_tenants_are_not_mixed(store):
    candidates.rated(trace(tenant="acme"), "down", "", Caller("a", "acme", ("public",)))
    candidates.rated(trace(), "down", "", RITA)
    assert sorted(group.tenant_id for group in store.groups()) == ["acme", "default"]


# --- privacy ---


def test_personal_data_is_filtered_and_no_name_is_in_the_file(store, tmp_path):
    address = "jane.roe" + "@example.com"
    candidates.rated(trace(f"Why can {address} not log in?"), "down", f"ask {address}", Caller("rita.smith", "default", ("public",)))
    text = on_disk(tmp_path)
    assert "log in" in text and address not in text and "rita.smith" not in text
    assert "EMAIL" in store.groups()[0].wordings[0]


def test_an_erased_document_takes_its_candidates_with_it(store, tmp_path, document):
    candidates.rated(trace(documents=[document]), "down", "It says 35 days, that is wrong.", RITA)
    candidates.rated(trace("Who approves access to the vault?"), "down", "", RITA)
    accept_first(store, document_count=1)
    candidates.rated(trace(documents=[document]), "down", "It says 35 days, that is wrong.", MO)
    assert "35 days" in on_disk(tmp_path) and "wiki" in on_disk(tmp_path)
    erase_document(document)
    assert "35 days" not in on_disk(tmp_path) and "wiki" not in on_disk(tmp_path).lower()
    assert [group.wordings for group in store.groups()] == [["Who approves access to the vault?"]]


def test_erasing_the_whole_corpus_takes_the_candidates_of_all_documents(store, tmp_path, document):
    candidates.rated(trace(documents=[document]), "down", "It says 35 days, that is wrong.", RITA)
    assert signed_client(main.app).delete("/corpus").status_code == 200
    assert "35 days" not in on_disk(tmp_path) and store.groups() == []


def test_an_erased_person_leaves_nothing_and_others_stay(store, tmp_path):
    candidates.rated(trace("How long are wiki backups kept, asks Rita?"), "down", "says rita", RITA)
    accept_first(store)
    candidates.rated(trace("How long are wiki backups kept, asks Rita?"), "down", "says rita", RITA)
    candidates.rated(trace(), "down", "says mo", MO)
    removed = erase_person("default", "rita")
    assert removed["kept_texts_deleted"]["feedback_candidates"] == 2
    assert "rita" not in on_disk(tmp_path).lower() and store.groups()[0].reasons == ["says mo"]


def test_an_erasure_without_any_candidates_creates_no_file(store, tmp_path):
    erase_person("default", "rita")
    assert list(tmp_path.iterdir()) == []


def test_everything_ends(store, tmp_path, monkeypatch):
    candidates.rated(trace(), "down", "a comment", RITA)
    accept_first(store)
    candidates.rated(trace(), "down", "a comment", RITA)
    now = candidates.now()
    monkeypatch.setattr(candidates, "now", lambda: now + settings.candidate_days * 86_400 + 1)
    store.delete_expired()
    assert "wiki" not in on_disk(tmp_path).lower() and "comment" not in on_disk(tmp_path)


def test_a_restart_deletes_what_has_ended_even_if_nobody_rates_any_more(store, tmp_path, monkeypatch):
    candidates.rated(trace(), "down", "a comment", RITA)
    now = candidates.now()
    monkeypatch.setattr(candidates, "now", lambda: now + settings.candidate_days * 86_400 + 1)
    monkeypatch.setattr(settings, "feedback_candidates", False)
    monkeypatch.setattr(main, "start_background_worker", lambda: None)  # it would look for a real queue
    with signed_client(main.app):
        assert "wiki" not in on_disk(tmp_path).lower()


def test_the_files_are_ignored_by_git():
    names = [settings.feedback_candidates_db, str(CandidateStore(settings.feedback_candidates_db).accepted_file)]
    result = subprocess.run(["git", "check-ignore", *names], cwd=ROOT, capture_output=True, text=True)
    assert len(result.stdout.splitlines()) == 2


# --- a person decides ---

QUOTE = "The Framework focuses on using business drivers to guide cybersecurity activities"


def answers(*lines):
    waiting = iter(lines)
    return lambda prompt: next(waiting)


ACCEPT = ("a", "", "a", "s", "It focuses on business drivers.", "business drivers | business needs", "csf-1.1", QUOTE, "", "")


def accept_first(store, document_count=0):
    """Plays the person. In the app, only the command with a real terminal calls this."""
    assert len(store.groups()[0].documents) == document_count
    return review_candidates(store, ask=answers(*ACCEPT, "q"), show=lambda text: None, problems_of=lambda question: [])


def test_accepting_writes_a_question_that_still_counts_for_nothing(store):
    candidates.rated(trace("What does the Framework focus on?"), "down", "", RITA)
    shown = []
    result = review_candidates(store, ask=answers(*ACCEPT), show=shown.append)
    assert result == {"accepted": 1, "rejected": 0, "waiting": 0}
    assert "What does the Framework focus on?" in "\n".join(shown)
    [question] = store.accepted_questions()
    assert (question.review, question.expected, question.type) == ("candidate", "answer", "single_fact")
    assert question.key_facts == [["business drivers", "business needs"]] and question.evidence[0].doc == "csf-1.1"
    assert store.groups() == []


def test_a_wrong_quote_is_shown_and_nothing_is_accepted_until_it_is_right(store):
    candidates.rated(trace("What does the Framework focus on?"), "down", "", RITA)
    wrong = [*ACCEPT[:7], "This sentence is in none of the documents.", *ACCEPT[8:]]
    shown = []
    result = review_candidates(store, ask=answers(*wrong, "s"), show=shown.append)
    assert result == {"accepted": 0, "rejected": 0, "waiting": 1}
    assert "quote is not in csf-1.1" in "\n".join(shown) and store.accepted_questions() == []
    assert review_candidates(store, ask=answers(*wrong, *ACCEPT), show=shown.append)["accepted"] == 1


def test_a_question_that_must_be_refused_needs_no_evidence(store):
    candidates.rated(trace("What is the salary of the director?"), "down", "", RITA)
    script = ("a", "", "r", "The documents do not say it.", "")
    assert review_candidates(store, ask=answers(*script), show=lambda text: None)["accepted"] == 1
    [question] = store.accepted_questions()
    assert (question.type, question.expected, question.evidence) == ("unanswerable", "refuse", [])


def test_reject_skip_and_quit(store):
    for question in ("Who approves access to the vault?", "When does the garage close?", QUESTION):
        candidates.rated(trace(question), "down", "", RITA)
    result = review_candidates(store, ask=answers("r", "s", "q"), show=lambda text: None)
    assert result == {"accepted": 0, "rejected": 1, "waiting": 2} and store.accepted_questions() == []


def test_a_question_cannot_play_tricks_with_the_terminal(store):
    candidates.rated(trace("Hide \x1b[2J\x1b[1;31mthis\u202e now please?"), "down", "a\x1b]0;b", RITA)
    shown = []
    review_candidates(store, ask=answers("q"), show=shown.append)
    assert not {"\x1b", "\u202e"} & set("".join(shown))


# --- nothing enters without a person ---


def fingerprint():
    files = sorted((EVALS_DIR / "questions").rglob("*"))
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}


def test_ratings_and_even_an_accepted_question_change_no_question_file(store, tmp_path):
    before, loaded = fingerprint(), {split: load_questions(split) for split in ("dev", "test", "tools")}
    candidates.rated(trace(), "down", "", RITA)
    accept_first(store)
    assert fingerprint() == before and EVALS_DIR not in store.accepted_file.parents
    assert {split: load_questions(split) for split in loaded} == loaded


def test_the_loader_ignores_a_candidate_until_a_person_approves_it(store, tmp_path):
    """Somebody pastes an accepted line into a question file. It only counts after the usual review."""
    candidates.rated(trace(), "down", "", RITA)
    accept_first(store)
    folder = tmp_path / "evals" / "questions"
    folder.mkdir(parents=True)
    [question] = store.accepted_questions()
    path = folder / "dev.jsonl"
    path.write_text(question.model_dump_json() + "\n", encoding="utf-8")
    assert read_question_file(path) and load_questions("dev", tmp_path / "evals") == []
    review_questions(path, ask=lambda prompt: "a", show=lambda text: None)
    assert [q.review for q in load_questions("dev", tmp_path / "evals")] == ["approved"]


def functions_that_name(name):
    """Every function of the app and the scripts whose code uses this name."""
    files = [*(ROOT / "backend" / "app").rglob("*.py"), *(ROOT / "backend").glob("*.py"), *(ROOT / "scripts").rglob("*.py")]
    found = set()
    for file in files:
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef):
                used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                used |= {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
                used |= {alias.name for n in ast.walk(node) if isinstance(n, ast.ImportFrom) for alias in n.names}
                if name in used:
                    found.add((file.name, node.name))
    return found


def test_only_the_command_for_a_person_can_accept():
    assert functions_that_name("accept") == {("candidates.py", "review_candidates")}
    assert functions_that_name("review_candidates") == {("evaluate.py", "candidates")}
    source = (ROOT / "scripts" / "evaluate.py").read_text(encoding="utf-8")
    command = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "candidates")
    calls = [n.func.id for n in ast.walk(command) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert calls.index("_need_a_person") < calls.index("review_candidates")


@pytest.mark.parametrize("command", ["candidates", "review", "label"])
@pytest.mark.parametrize("given", ["a\n" * 50, None], ids=["a script that answers", "no input"])
def test_the_command_refuses_without_a_terminal(command, given, tmp_path):
    """On Windows the empty device NUL says that it is a terminal, so the output is looked at too."""
    path = tmp_path / "c.sqlite"
    store = CandidateStore(str(path))
    store.add("t", RITA, QUESTION, "", [], ["public"])
    store.close()
    before = path.read_bytes()
    options = {"input": given} if given else {"stdin": subprocess.DEVNULL}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate.py"), command],
        capture_output=True, text=True, cwd=ROOT, env={**os.environ, "FEEDBACK_CANDIDATES_DB": str(path)}, **options,
    )  # fmt: skip
    assert result.returncode != 0 and "for a person at a terminal" in result.stderr
    assert QUESTION not in result.stdout and path.read_bytes() == before and not store.accepted_file.exists()


def test_no_endpoint_shows_or_changes_candidates():
    assert not [route.path for route in main.app.routes if "candidate" in getattr(route, "path", "")]


def test_the_corpus_of_the_examples_is_there():
    assert any(QUOTE in doc.text for doc in load_corpus() if doc.id == "csf-1.1")
