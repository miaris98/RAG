"""An old session of the agent is gone for good, and an old approval changes nothing any more."""

import threading
import time

import pytest
from fastapi.testclient import TestClient
from test_agent_crash import NOTE
from test_phase2_agent import READER, WRITER, call, documents, model, reply, sessions, small_models, stored  # noqa: F401

import main
from app.agent import tool_agent
from app.agent.sessions import AgentSessions
from app.agent.tool_agent import ApprovalExpired, SessionNotFound, answer_approval, run_agent

HOUR, DAY = 3_600, 86_400


def make_older(store, seconds):
    store.execute("UPDATE sessions SET used_at = used_at - ?", seconds)


def waiting_for_approval(model, *after):  # noqa: F811
    model(reply("", call("add_document", **NOTE)), *after)
    result = run_agent("Please store a note about lunch.", WRITER)
    assert result["status"] == "needs_approval"
    return result["session_id"], result["approval"]["id"]


def test_nobody_can_go_on_with_an_expired_session(model, documents, sessions):  # noqa: F811
    llm = model(reply("", call("query_inventory", sql="SELECT 1 FROM service_inventory")), reply("One."), reply("Again."))
    session = run_agent("Is there a service?", READER)["session_id"]
    make_older(sessions, 31 * DAY)
    with pytest.raises(SessionNotFound):
        run_agent("And now?", READER, session)
    assert len(llm.prompts) == 2 and not sessions.exists(tool_agent.thread_id_of(READER, session))


def test_an_expired_session_accepts_no_approval(model, documents, sessions):  # noqa: F811
    session, approval = waiting_for_approval(model)
    make_older(sessions, 31 * DAY)
    with pytest.raises(SessionNotFound):
        answer_approval(session, approval, True, WRITER)
    assert stored() == {"handbook", "vault"}


def test_an_approval_ends_after_a_day_but_the_session_goes_on(model, documents, sessions):  # noqa: F811
    session, approval = waiting_for_approval(model, reply("What do you want to store?"), reply("What do you want to store?"))
    make_older(sessions, 25 * HOUR)
    with pytest.raises(ApprovalExpired, match="24 hours"):
        answer_approval(session, approval, True, WRITER)
    assert stored() == {"handbook", "vault"}
    assert run_agent("Let us start again.", WRITER, session)["status"] == "done"


def test_an_old_action_can_still_be_declined(model, documents, sessions):  # noqa: F811
    session, approval = waiting_for_approval(model, reply("Fine, I stored nothing."))
    make_older(sessions, 25 * HOUR)
    assert answer_approval(session, approval, False, WRITER)["status"] == "done"
    assert stored() == {"handbook", "vault"}


def test_an_answered_approval_counts_as_use(model, documents, sessions):  # noqa: F811
    session, approval = waiting_for_approval(model, reply("I stored the note."))
    make_older(sessions, 23 * HOUR)
    answer_approval(session, approval, True, WRITER)
    assert time.time() - sessions.used_at(tool_agent.thread_id_of(WRITER, session)) < HOUR


def test_the_start_of_the_app_deletes_expired_sessions(model, sessions, monkeypatch):  # noqa: F811
    model(reply("", call("query_inventory", sql="SELECT 1 FROM service_inventory")), reply("One."))
    session = run_agent("Is there a service?", READER)["session_id"]
    make_older(sessions, 31 * DAY)
    monkeypatch.setattr(main, "agent_sessions", sessions)
    with TestClient(main.app):
        assert not sessions.exists(tool_agent.thread_id_of(READER, session))


def test_the_start_of_the_app_creates_no_file_for_sessions(tmp_path):
    AgentSessions(str(tmp_path / "unused.sqlite")).delete_expired()
    assert not (tmp_path / "unused.sqlite").exists()


def test_an_approval_does_not_wait_for_the_model_of_another_session(model, documents, monkeypatch):  # noqa: F811
    first, second = [waiting_for_approval(model) for _ in range(2)]
    writing, finish = threading.Event(), threading.Event()
    run = tool_agent._run

    def slow(decision, context, session_id):
        if session_id == first[0]:
            writing.set()
            assert finish.wait(20)
        return run(decision, context, session_id)

    monkeypatch.setattr(tool_agent, "_run", slow)
    model(reply("I stored the note."), reply("I stored the note."))
    slow_one = threading.Thread(target=answer_approval, args=(*first, True, WRITER))
    slow_one.start()
    assert writing.wait(20)
    done = threading.Event()
    threading.Thread(target=lambda: (answer_approval(*second, True, WRITER), done.set())).start()
    in_time = done.wait(10)
    finish.set()
    slow_one.join(20)
    assert in_time, "the second person waited for the first one"
