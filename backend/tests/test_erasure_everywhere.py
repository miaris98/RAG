"""After an erasure, no text of the document may be left (constitution, Article V).

A list of stores can forget one. So this test uses every way into the app, erases the document, and then searches the
whole memory of the process and all of its files for the secret words. A new store that keeps text makes it fail.
Every test runs twice: once with the memory as the only place, and once with Redis for all that processes share.
"""

import gc
import time
import types
from collections import deque

import pytest
from api_client import signed_client
from langchain_core.messages import AIMessage
from test_phase2_agent import sessions, small_models  # noqa: F401

import main
from app import shared_state
from app.data.erasure import erase_person
from app.guardrails.audit import audit_logger
from app.resilience.patterns import llm_circuit_breaker
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.entity_graph import EntityKnowledgeGraph
from app.retrieval.hybrid import retrieval_engine

WORD = "Quux" + "berry"  # nowhere in the code as one word
QUESTION = "Which plant grows in the greenhouse of Helsinki?"
CONTENT = f"The greenhouse of Helsinki grows one plant, the {WORD}. It needs water twice a week."
DOCUMENT = {"title": "Greenhouse", "content": CONTENT, "access_roles": ["engineering"]}
ASK = {"text": QUESTION, "user_roles": ["engineering"], "enable_web_search": False}
OF_THE_TEST = (types.FrameType, types.CodeType, types.FunctionType, types.CellType, types.ModuleType, type)


class Gardener:
    """A model that searches once and repeats what it read, so that the word gets into every answer."""

    def __init__(self, first=None, while_writing=lambda: None):
        call = {"name": "search_documents", "args": {"query": QUESTION}, "id": "1"}
        self._first, self._while_writing = first or call, while_writing

    def bind(self, **options):
        return self

    def invoke(self, messages, *args, **kwargs):
        if not isinstance(messages, str) and not any(message.type == "tool" for message in messages):
            return AIMessage(content="", tool_calls=[self._first])
        text = messages if isinstance(messages, str) else "\n".join(str(message.content) for message in messages)
        plant = WORD if WORD in text else "unknown one"
        self._while_writing()
        return AIMessage(content=f"The plant in the greenhouse of Helsinki is the {plant} [Doc 1].")


def left_in_memory(word, known=()):
    """Every object that holds the word. `known`: what held it before, such as the constants of this file."""
    gc.collect()
    found, seen = {}, set()

    def look(holder, depth=0):
        # For a dictionary, get_referents leaves out keys that are texts
        for part in [*gc.get_referents(holder), *(list(holder) if isinstance(holder, dict) else ())]:
            if isinstance(part, (str, bytes)):
                if word.lower() in (part if isinstance(part, str) else part.decode("latin-1")).lower():
                    found[id(holder)] = f"{type(holder).__name__} in {_owner(holder)}: {str(holder)[:150]}"
            # Python does not watch a dictionary or tuple that holds only texts and numbers, so look into it here
            elif isinstance(part, (dict, tuple)) and not gc.is_tracked(part) and id(part) not in seen and depth < 9:
                seen.add(id(part))
                look(part, depth + 1)

    for holder in gc.get_objects():
        if not isinstance(holder, OF_THE_TEST) and holder is not found:
            look(holder)
    return {key: text for key, text in found.items() if key not in known}


def _owner(thing):
    """The class of the store, for the message of a failed test."""
    for _ in range(6):
        owners = [o for o in gc.get_referrers(thing) if isinstance(o, (dict, deque, list, set)) or hasattr(o, "__dict__")]
        owners = [o for o in owners if not isinstance(o, OF_THE_TEST)]
        if not owners:
            break
        thing = owners[0]
        if type(thing).__module__.startswith("app."):
            return type(thing).__name__
    return "?"


def left_on_disk(word, folder):
    return [file.name for file in folder.rglob("*") if file.is_file() and word.lower().encode() in file.read_bytes().lower()]


def left_in_redis(word):
    """Every key that holds the word, in its name or in its value."""
    if shared_state.connection is None:
        return []
    ways = {
        "string": lambda redis, key: redis.get(key),
        "hash": lambda redis, key: redis.hgetall(key),
        "list": lambda redis, key: redis.lrange(key, 0, -1),
        "zset": lambda redis, key: redis.zrange(key, 0, -1),
        "none": lambda redis, key: "",  # it ran out in this moment
    }
    kept = shared_state.connection.ask(lambda redis: {key: ways[redis.type(key)](redis, key) for key in redis.scan_iter()})
    return [key for key, value in kept.items() if word.lower() in f"{key} {value}".lower()]


def left(client, folder):
    return [*left_in_memory(WORD, client.known).values(), *left_on_disk(WORD, folder), *left_in_redis(WORD)]


@pytest.fixture(autouse=True, params=["memory", "redis"])
def place(request):
    if request.param == "redis":
        request.getfixturevalue("redis_used")
    return request.param


@pytest.fixture
def client(monkeypatch, sessions):  # noqa: F811
    monkeypatch.setattr(ModelRegistry, "_llm", Gardener())
    llm_circuit_breaker.record_success()
    retrieval_engine.clear()
    client = signed_client(main.app, "admin", "engineering")
    client.post("/ingest", json={**DOCUMENT, "title": "Office", "content": "The office of Helsinki has a red door."})
    client.known = set(left_in_memory(WORD))
    yield client
    retrieval_engine.clear()


def id_of(title):
    return next(d["doc_id"] for d in retrieval_engine.list_documents() if d["title"] == title)


def job_done(client, job_id):
    for _ in range(200):
        job = client.get(f"/get-job/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("the job never ended")


def ask_everywhere(client):
    """Each way to get an answer that the app then keeps. The answers must hold the word, or the test proves nothing."""
    peer = signed_client(main.app, "engineering", subject="peer-ops-agent")
    answers = {
        "stream": client.post("/query-stream", json=ASK).text,
        "conversation": client.post("/query-stream", json={**ASK, "session_id": "s1"}).text,
        "search": client.post("/retrieve", json={"query": QUESTION, "user_roles": ["engineering"]}).text,
        "agent": client.post("/agent/query", json={"text": QUESTION}).text,
        "supervisor": client.post("/agent/orchestrate", json={"query": QUESTION, "user_roles": ["engineering"]}).text,
    }
    client.post("/cache/prewarm", json={"queries": [f"{QUESTION} Please."], "user_roles": ["engineering"]})
    client.post("/retrieve/explain", json={"query": QUESTION, "document_id": id_of("Greenhouse")})
    job_id = client.post("/submit-job", json=ASK).json()["job_id"]
    answers["job"] = str(job_done(client, job_id))
    for skill in ("enterprise_rag_qa", "multi_agent_research", "taxonomy_rule_classifier"):
        message = {"parts": [{"type": "text", "text": QUESTION}]}
        params = {"id": skill, "message": message, "metadata": {"skill_id": skill, "user_roles": ["engineering"]}}
        call = {"jsonrpc": "2.0", "id": 1, "method": "tasks/send", "params": params}
        answers[skill] = peer.post("/a2a", json=call).text
    without = [way for way, answer in answers.items() if WORD.lower() not in answer.lower()]
    assert not without, f"these answers do not hold the word: {without}"
    return job_id


def erase(client):
    assert client.delete(f"/documents/{id_of('Greenhouse')}").status_code == 200


def delete_at_the_source(client):
    event = {"external_id": "page-1", "action": "delete", "access_roles": ["engineering"]}
    assert client.post("/ingest/cdc", json=event).json()["deleted_chunks"] > 0


def erase_the_whole_corpus(client):
    assert client.delete("/corpus").json()["kept_texts_deleted"]["traces"] > 0
    event = audit_logger.get_logs(limit=1)["events"][0]
    assert event["event_type"] == "corpus_erased" and "2 documents" in event["summary"]


@pytest.mark.parametrize("path, extra, remove", [
    ("/ingest", {}, erase),
    ("/ingest", {}, erase_the_whole_corpus),
    ("/saga/ingest", {}, erase),
    ("/ingest/cdc", {"external_id": "page-1"}, delete_at_the_source),
])  # fmt: skip
def test_nothing_is_left_after_an_erasure(client, tmp_path, place, path, extra, remove):
    assert client.post(path, json={**DOCUMENT, **extra}).status_code == 200
    job_id = ask_everywhere(client)
    assert left_in_memory(WORD, client.known), "the search must find the text while the document is there"
    shelves = {key.split(":")[1] for key in left_in_redis(WORD)}
    assert shelves == ({"a2a-tasks", "answers", "conversations", "jobs", "traces"} if place == "redis" else set())
    remove(client)
    assert left(client, tmp_path) == []
    assert "erased" in client.get(f"/get-job/{job_id}").json()["result"]


def test_a_document_that_is_erased_while_the_model_writes_leaves_nothing(client, tmp_path, monkeypatch):
    """Each store is searched before the answer arrives there, so the answer has to look for itself."""
    ways = {
        "conversation": lambda: client.post("/query-stream", json={**ASK, "session_id": "s1"}),
        "job": lambda: job_done(client, client.post("/submit-job", json=ASK).json()["job_id"]),
        "agent": lambda: client.post("/agent/query", json={"text": QUESTION}),
    }
    for way, ask in ways.items():
        client.post("/ingest", json=DOCUMENT)
        erased = []

        def erase_once():
            if not erased:
                erased.append(True)
                erase(client)

        monkeypatch.setattr(ModelRegistry, "_llm", Gardener(while_writing=erase_once))
        ask()
        assert erased, way
        assert left(client, tmp_path) == [], way


def test_a_document_that_the_agent_added_leaves_nothing_either(client, tmp_path, monkeypatch):
    """The session holds the text because the model wrote it, and the audit log holds the action that was approved."""
    call = {"name": "add_document", "args": {"title": "Greenhouse", "content": CONTENT}, "id": "1"}
    monkeypatch.setattr(ModelRegistry, "_llm", Gardener(first=call))
    client.known |= set(left_in_memory(WORD))  # the reply that this test prepared
    paused = client.post("/agent/query", json={"text": "Note what grows in the greenhouse."}).json()
    assert WORD in paused["approval"]["action"]
    decision = {"session_id": paused["session_id"], "approval_id": paused["approval"]["id"], "approved": True}
    assert client.post("/agent/approve", json=decision).status_code == 200
    del paused
    erase(client)
    assert left(client, tmp_path) == []


def rate(client, **more):
    trace = client.get("/traces").json()["traces"][0]
    rating = {"rating": "down", "query": QUESTION, "trace_id": trace["trace_id"], "comment": f"The {WORD} is a tree."}
    assert client.post("/feedback", json={**rating, **more}).status_code == 200


def test_a_comment_about_an_erased_document_is_erased_too(client, tmp_path):
    client.post("/ingest", json=DOCUMENT)
    client.post("/query-stream", json=ASK)
    rate(client)
    assert left_in_memory(WORD, client.known)
    erase(client)
    rate(client)  # somebody still has the answer on the screen
    assert left(client, tmp_path) == []
    newest = client.get("/feedback").json()["recent_feedback"][:2]
    assert [(one["rating"], one["query"], one["comment"]) for one in newest] == [("down", "", "")] * 2


def test_the_comments_of_an_erased_person_are_gone_but_still_count():
    gone, stays = (signed_client(main.app, "admin", subject=name) for name in ("person-1", "person-2"))
    for client in (gone, stays):
        client.post("/feedback", json={"rating": "up", "query": QUESTION, "comment": "From me."})
    before = stays.get("/feedback").json()["total_feedback"]
    erase_person("default", "person-1")
    after = stays.get("/feedback").json()
    assert after["total_feedback"] == before
    assert [one["comment"] for one in after["recent_feedback"][:2]] == ["From me.", ""]


def test_the_numbers_of_a_trace_stay_for_the_monitoring(client):
    client.post("/ingest", json=DOCUMENT)
    client.post("/query-stream", json=ASK)
    erase(client)
    trace = client.get("/traces").json()["traces"][0]
    assert trace["text_erased"] and trace["answer_preview"] == trace["query"] == ""
    assert trace["total_latency_ms"] > 0 and trace["retrieved_doc_ids"]
    event = next(e for e in audit_logger.get_logs(limit=5)["events"] if e["event_type"] == "gdpr_article17_erasure")
    assert event["metadata"]["kept_texts_deleted"]["traces"] >= 1


def test_the_search_through_the_memory_finds_text_in_every_kind_of_store():
    word = "Plugh" + "nut"

    class Store:
        def __init__(self, value):
            self.value = value

    kinds = [Store(f"a {word}"), Store(deque([{"x": ({"y": word.upper()},)}])), Store({word: 1}), Store([word.encode()])]
    assert len(left_in_memory(word)) >= len(kinds) == 4


# --- links between names in the entity graph ---


def test_a_link_between_two_names_is_gone_with_the_passage_that_made_it():
    graph = EntityKnowledgeGraph()
    graph.add_chunk("joins", "Falkestadt belongs to Hamburg.")
    graph.add_chunk("other", "Hamburg has a harbour.")
    assert dict(graph.score_chunks(["falkestadt"])) == {"joins": 1.35, "other": 0.35}
    graph.remove_chunks({"joins"})
    assert graph.score_chunks(["falkestadt"]) == []


def test_a_forbidden_passage_does_not_show_in_the_scores_that_two_names_are_linked():
    graph = EntityKnowledgeGraph()
    graph.add_chunk("forbidden", "Falkestadt belongs to Hamburg.")
    graph.add_chunk("open", "Hamburg has a harbour.")
    assert graph.score_chunks(["falkestadt"], allowed_chunk_ids={"open"}) == []


def a2a(client, method, **params):
    return client.post("/a2a", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).json()


def message(text):
    return {"parts": [{"type": "text", "text": text}]}


def test_the_tasks_of_an_erased_person_are_gone_too():
    gone, stays = (signed_client(main.app, "engineering", subject=name) for name in ("peer-1", "peer-2"))
    for number, person in enumerate((gone, stays)):
        a2a(person, "tasks/send", id=f"task-{number}", message=message(QUESTION), metadata={"skill_id": "enterprise_rag_qa"})
    assert erase_person("default", "peer-1")["kept_texts_deleted"]["a2a_tasks"] == 1
    assert a2a(gone, "tasks/get", id="task-0")["error"]["code"] == -32001
    assert a2a(stays, "tasks/get", id="task-1")["result"]["id"] == "task-1"


def test_a_task_does_not_come_back_if_its_person_is_erased_while_it_runs(monkeypatch):
    from app.a2a.server import a2a_manager

    peer = signed_client(main.app, "engineering", subject="peer-1")

    def erased_meanwhile(**options):
        erase_person("default", "peer-1")
        return "An answer.", {}

    monkeypatch.setattr(a2a_manager, "_execute_skill", erased_meanwhile)
    a2a(peer, "tasks/send", id="task-3", message=message(QUESTION))
    assert a2a(peer, "tasks/get", id="task-3")["error"]["code"] == -32001


def test_the_audit_log_never_holds_a_question(client):
    """Nothing can be erased from it, so it gets only the length and a keyed hash."""
    marked = f"Who eats a {WORD} in Helsinki?"
    ask = {**ASK, "text": marked}
    audit_logger.clear()
    client.post("/query-stream", json=ask)
    client.post("/agent/query", json={"text": marked})
    client.post("/agent/orchestrate", json={"query": marked, "user_roles": ["engineering"]})
    client.post("/feedback", json={"rating": "down", "query": marked, "comment": marked})
    client.post("/query-structured", json={"text": marked, "allowed_labels": ["plant", "animal"]})
    job_done(client, client.post("/submit-job", json=ask).json()["job_id"])
    a2a(client, "tasks/send", id="task-4", message=message(marked))
    events = audit_logger.get_logs(limit=100)["events"]
    assert len({event["event_type"] for event in events}) >= 5, "or the test proves nothing"
    assert not [event for event in events if WORD.lower() in str(event).lower()]
