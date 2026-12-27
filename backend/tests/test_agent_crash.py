"""Specification 002, N25: after a crash, the same approval continues the work, and no action happens twice.

The program is stopped before and after every step that writes something, one place after the other. The "restart" opens
the file with the sessions again. The documents stay, as they would in Milvus.
"""

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from app.agent import tool_agent
from app.agent.sessions import AgentSessions
from app.agent.tool_agent import ApprovalExpired, DocumentErased, SessionNotFound, answer_approval, run_agent
from app.agent.tools import Caller
from app.data.erasure import erase_document
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.semantic_cache import semantic_cache
from test_phase2_agent import (  # noqa: F401
    WRITER,
    ScriptedModel,
    call,
    documents,
    model,
    reply,
    sessions,
    small_models,
    stored,
    use_sessions,
)


class Crash(BaseException):
    """Nothing in the app may catch it, as nothing can catch a power cut."""


class PowerCut:
    """Counts the steps that write something, and stops the program at step number `at`.

    LangGraph writes in a second thread. So after the stop every further step fails too, until the restart.
    """

    def __init__(self, monkeypatch, at):
        self.left, self.on, self.stopped_at = at, False, ""
        for owner, name in (
            (AgentSessions, "_execute"),
            (SqliteSaver, "put"),
            (SqliteSaver, "put_writes"),
            (ScriptedModel, "invoke"),
            (retrieval_engine, "add_chunks"),
            (retrieval_engine, "erase_document"),
            (semantic_cache, "invalidate_by_doc_id"),
        ):
            monkeypatch.setattr(owner, name, self.watched(name, getattr(owner, name)))

    def step(self, name):
        if self.on:
            self.left -= 1
            if self.left < 0:
                self.stopped_at = self.stopped_at or name
                raise Crash(name)

    def watched(self, name, function):
        def wrapper(*args, **options):
            self.step(f"before {name}")
            result = function(*args, **options)
            self.step(f"after {name}")
            return result

        return wrapper


def restart(monkeypatch, sessions):  # noqa: F811
    path = sessions._path
    sessions.close()
    store = AgentSessions(path)
    use_sessions(monkeypatch, store)
    return store


def effects(monkeypatch):
    """What really changed: calls that added or removed at least one passage."""
    changed = []
    add, erase = retrieval_engine.add_chunks, retrieval_engine.erase_document

    def counted_add(*args, **options):
        result = add(*args, **options)
        changed.extend(["added"] if result[0] else [])
        return result

    def counted_erase(doc_id):
        result = erase(doc_id)
        changed.extend(["erased"] if result[0] else [])
        return result

    monkeypatch.setattr(retrieval_engine, "add_chunks", counted_add)
    monkeypatch.setattr(retrieval_engine, "erase_document", counted_erase)
    return changed


NOTE = {"title": "Lunch", "content": "Soup is served at noon in the canteen."}
ADD = [reply("", call("add_document", **NOTE)), reply("I stored the note.")]
DELETE = [
    reply("", call("search_documents", query="wiki backups")),
    reply("", call("delete_document", passage=1)),
    reply("The document is gone."),
]



@pytest.mark.parametrize("script, effect", [(ADD, "added"), (DELETE, "erased")], ids=["add", "delete"])
def test_an_approved_action_happens_once_wherever_the_program_stops(
    model, documents, tmp_path, monkeypatch, script, effect  # noqa: F811
):
    from app.ingestion.pipeline import ingestion_pipeline
    from app.models import DocumentInput

    places, at = [], 0
    while True:
        with monkeypatch.context() as patch:
            for document in retrieval_engine.list_documents():
                retrieval_engine.erase_document(document["doc_id"])
            text = "Backups of the wiki are kept for 35 days and tested every month by the platform team."
            ingestion_pipeline.ingest(DocumentInput(title="The handbook", content=text, source="handbook"))
            store = AgentSessions(str(tmp_path / f"{effect}-{at}.sqlite"))
            use_sessions(patch, store)
            llm = model(*script)
            changed = effects(patch)
            power = PowerCut(patch, at)
            paused = run_agent("Please do it.", WRITER)
            click = (paused["session_id"], paused["approval"]["id"], True, WRITER)
            power.on = True
            try:
                done = answer_approval(*click)
            except Crash:
                places.append(power.stopped_at)
                power.on = False
                store = restart(patch, store)
                model(script[-1])  # a model answers again, however often it is asked
                done = answer_approval(*click)
            else:
                assert not llm.replies
                power.on = False
                at = None
            where = places[-1] if at is not None else "no crash"
            assert done["status"] == "done", where
            assert changed == [effect], f"{where}: {changed}"
            assert answer_approval(*click)["status"] == "done", f"{where}: a third click changes nothing"
            assert changed == [effect], where
            if effect == "erased":
                assert "deleted" in done["answer"] or "gone" in done["answer"], where
                with open(store._path, "rb") as file:
                    assert b"35 days" not in file.read(), f"{where}: a session still quotes the document"
            else:
                assert "stored" in done["answer"], where
            store.close()
        if at is None:
            break
        at += 1
    assert {"before add_chunks", "after add_chunks"} <= set(places) or effect == "erased"
    assert {"before erase_document", "after erase_document"} <= set(places) or effect == "added"
    assert len(places) > 20, "every place was tried"


def pause_to_add(model):  # noqa: F811
    model(*ADD)
    paused = run_agent("Please do it.", WRITER)
    return paused["session_id"], paused["approval"]["id"]


def crash_after(monkeypatch, owner, name, click):
    """The step happens, and then the program stops."""
    original = getattr(owner, name)

    def stop(*args, **options):
        original(*args, **options)
        raise Crash(name)

    with monkeypatch.context() as patch:
        patch.setattr(owner, name, stop)
        with pytest.raises(Crash):
            answer_approval(*click)


def test_a_document_that_somebody_erased_after_the_crash_does_not_come_back(
    model, documents, sessions, monkeypatch  # noqa: F811
):
    click = (*pause_to_add(model), True, WRITER)
    crash_after(monkeypatch, retrieval_engine, "add_chunks", click)
    restart(monkeypatch, sessions)
    doc_id = next(d["doc_id"] for d in retrieval_engine.list_documents() if d["source"] == "agent://wim")
    erase_document(doc_id)
    model(reply("I stored the note."))
    with pytest.raises(DocumentErased):
        answer_approval(*click)
    assert "agent://wim" not in stored()


def test_after_a_crash_the_other_decision_does_not_count(model, documents, sessions, monkeypatch):  # noqa: F811
    session, approval = pause_to_add(model)
    crash_after(monkeypatch, retrieval_engine, "add_chunks", (session, approval, True, WRITER))
    restart(monkeypatch, sessions)
    with pytest.raises(ApprovalExpired):
        answer_approval(session, approval, False, WRITER)


def test_nobody_else_can_continue_or_learn_the_result(model, documents, sessions, monkeypatch):  # noqa: F811
    model(*DELETE)
    paused = run_agent("Please delete it.", WRITER)
    click = (paused["session_id"], paused["approval"]["id"], True)
    assert answer_approval(*click, WRITER)["status"] == "done"
    for other in (Caller(subject="eve", roles=WRITER.roles), Caller(subject="wim", roles=("public",))):
        with pytest.raises(SessionNotFound):
            answer_approval(*click, other)


def test_an_erasure_that_was_interrupted_is_finished_at_the_next_start(model, documents, sessions, monkeypatch):  # noqa: F811
    """A second erasure is not possible, because the document is gone. But a session on the disk still quoted it."""
    model(reply("", call("search_documents", query="wiki backups")), reply("35 days [Doc 1]."))
    session = run_agent("How long are backups of the wiki kept?", WRITER)["session_id"]
    with monkeypatch.context() as patch:
        power = PowerCut(patch, 0)
        patch.setattr(power, "step", lambda name: (_ for _ in ()).throw(Crash()) if name == "after erase_document" else None)
        with pytest.raises(Crash):
            erase_document(documents["handbook"])
    store = restart(monkeypatch, sessions)
    assert not store.exists(tool_agent.thread_id_of(WRITER, session))
    with open(store._path, "rb") as file:
        assert b"35 days" not in file.read()
