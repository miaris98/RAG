"""Old versions of a document are found only if somebody asks for an earlier date (`as_of`).

Only `/ingest/cdc` knows which document a text is a new version of, so only this way in makes a history.
"""

import json
import time
from datetime import datetime, timedelta, timezone

import pytest
from api_client import signed_client
from langchain_core.messages import AIMessage
from pydantic import ValidationError
from test_erasure_everywhere import WORD, left_in_memory, left_on_disk
from test_phase2_agent import sessions, small_models  # noqa: F401
from test_stored_copy import milvus, restart  # noqa: F401

import main
from app.agent import web_tool
from app.agent.graph import execute_rag_pipeline
from app.config import RAGSettings, settings
from app.data.erasure import erase_document
from app.ingestion.pipeline import ingestion_pipeline
from app.memory.conversation import conversation_memory
from app.models import CDCEventRequest, DocumentInput, QueryInput, RetrieveDebugRequest
from app.observability.metrics import llm_circuit_breaker
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.entity_graph import entity_graph
from app.retrieval.explain import explain_search
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.labeled_queries import labeled_query_store
from app.retrieval.semantic_cache import semantic_cache

MODES = ("dense", "sparse", "hybrid_rrf", "hybrid_rerank", "hybrid_graph_rerank")
QUESTION = "How long are backups of the wiki kept?"
JANUARY, MARCH, MAY = "2026-01-10", "2026-03-10", "2026-05-10"
BEFORE, FIRST, SECOND, THIRD = "2026-01-01", "2026-02-01", "2026-04-01", "2026-06-01"


def day(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def change(days, changed, page="wiki", roles=("public",), **options):
    """A new version of the page, as its source reports it."""
    options = {"content": f"Backups of the Wiki are kept for {days} days by the Platform Team.", **options}
    return ingestion_pipeline.process_cdc_event(CDCEventRequest(
        external_id=page, title=options.pop("title", "Backup rules"), access_roles=list(roles),
        updated_at=day(changed) if changed else None, **options,
    ))["doc_id"]  # fmt: skip


def delete(page="wiki"):
    return ingestion_pipeline.process_cdc_event(CDCEventRequest(external_id=page, action="delete"))


def search(as_of=None, roles=("public",), mode="hybrid_graph_rerank", question=QUESTION, **options):
    return retrieval_engine.retrieve([question], mode=mode, user_roles=list(roles), as_of=as_of, **options)


def texts(*args, **options):
    return " ".join(chunk.parent_content for chunk in search(*args, **options))


class Reader:
    """A model that repeats which number of days it read."""

    def __init__(self, while_writing=lambda: None):
        self._while_writing, self.prompts = while_writing, []

    def invoke(self, prompt, *args, **options):
        self.prompts.append(str(prompt))
        found = [days for days in ("10", "20", "30", WORD) if f"kept for {days} days" in str(prompt)]
        self._while_writing()
        return AIMessage(content=f"They are kept for {' and '.join(found) or 'unknown'} days [Doc 1].")


@pytest.fixture(autouse=True)
def empty(monkeypatch):
    monkeypatch.setattr(settings, "document_history", True)
    monkeypatch.setattr(ModelRegistry, "_llm", Reader())
    llm_circuit_breaker.record_success()
    retrieval_engine.clear()
    semantic_cache.clear()
    yield
    retrieval_engine.clear()
    semantic_cache.clear()


@pytest.fixture
def three_versions():
    return [change(10, JANUARY), change(20, MARCH), change(30, MAY)]


def ask(as_of=None, roles=("public",), **options):
    options = {"text": QUESTION, "enable_web_search": False, **options}
    return execute_rag_pipeline(QueryInput(user_roles=list(roles), as_of=as_of, **options))


# --- the right version ---


@pytest.mark.parametrize("mode", MODES)
def test_each_date_finds_the_version_of_that_date_and_no_date_only_the_current_one(three_versions, mode):
    for as_of, days in ((FIRST, 10), (SECOND, 20), (THIRD, 30), (None, 30)):
        found = texts(as_of, mode=mode)
        assert f"for {days} days" in found
        assert not any(f"for {other} days" in found for other in {10, 20, 30} - {days}), as_of
    assert search(BEFORE, mode=mode) == [], "the document did not exist yet"


def test_the_first_moment_of_a_version_belongs_to_it(three_versions):
    assert "for 20 days" in texts("2026-03-10T00:00:00Z")
    assert "for 10 days" in texts("2026-03-09T23:59:59Z")
    assert "for 20 days" in texts("2026-03-10T02:00:00+02:00")
    assert "for 20 days" in texts("2026-03-10"), "a date without a time means the end of that day"


def test_other_documents_are_found_if_they_existed_then(three_versions):
    for title, added in (("Old", "2026-01-05"), ("New", "2026-05-20")):
        document = DocumentInput(title=title, content=f"{title} backups of tapes.", updated_at=day(added))
        ingestion_pipeline.ingest(document)
    ingestion_pipeline.ingest(DocumentInput(title="Today", content="Backups of discs."))
    assert {chunk.title for chunk in search(FIRST)} == {"Backup rules", "Old"}
    assert {chunk.title for chunk in search(THIRD)} == {"Backup rules", "Old", "New"}
    assert {chunk.title for chunk in search()} == {"Backup rules", "Old", "New", "Today"}


def test_a_passage_without_a_date_is_not_claimed_for_the_past():
    from app.ingestion.chunking import ChunkingEngine

    chunks = ChunkingEngine().chunk_document(content="Backups are kept.", title="Undated", source="x")
    retrieval_engine.add_chunks(chunks)
    assert search() and not search(THIRD)


def test_late_and_repeated_events_leave_one_version_for_each_moment():
    change(10, JANUARY), change(20, MAY), change(30, MARCH)  # the last event wins, although it says an older date
    assert "for 30 days" in texts(SECOND) and "for 20 days" not in texts(SECOND)
    assert "for 10 days" in texts(FIRST)
    assert "for 30 days" in texts(THIRD) and "for 20 days" not in texts(THIRD)


def test_the_same_text_sent_again_does_not_fill_the_memory():
    for month in range(1, 9):
        change(10, f"2026-{month:02}-01")
    assert len(retrieval_engine._history.versions) == 1
    assert "for 10 days" in texts(FIRST) and "for 10 days" in texts("2026-08-15")
    assert not search("2025-12-31")


def test_a_text_that_comes_back_has_both_of_its_times():
    change(10, JANUARY), change(20, MARCH), change(10, MAY)
    assert "for 10 days" in texts(FIRST) and "for 20 days" in texts(SECOND) and "for 10 days" in texts(THIRD)


def test_a_question_about_the_past_gives_what_a_search_at_that_time_would_give():
    """Also the weights of the words come from the documents of that time."""
    def world(until):
        retrieval_engine.clear()
        for changed, days in ((JANUARY, 10), (MARCH, 20), (MAY, 30)):
            for page in ("wiki", "mail", "tapes"):
                if changed <= until:
                    change(days, changed, page=page, title=page, content=f"The {page} is kept for {days} days.")
        return [[chunk.model_dump() for chunk in search(SECOND, mode=mode)] for mode in MODES]

    assert world(MAY) == world(MARCH) and world(MAY)[4]


# --- normal questions do not notice the history ---


def everything_a_normal_question_shows():
    shown = {"stats": retrieval_engine.stats(), "documents": retrieval_engine.list_documents()}
    shown["shards"] = retrieval_engine.get_shards_and_clusters()
    shown["graph"] = entity_graph.score_chunks([QUESTION, "wiki Platform Team"], None, 50)
    for mode in MODES:
        for promote in (True, False):
            found = search(mode=mode, promote_parents=promote)
            funnel = retrieval_engine.get_last_funnel()
            funnel.pop("substage_latencies_ms")
            shown[f"{mode} {promote}"] = ([chunk.model_dump() for chunk in found], funnel)
        for document in retrieval_engine.list_documents():
            shown[f"{mode} {document['doc_id']}"] = explain_search(
                retrieval_engine, QUESTION, "default", ["public"], document_id=document["doc_id"], mode=mode
            )
    return shown


def test_old_versions_change_nothing_for_normal_questions():
    """The complete result, with 60 old versions that fit the question better than anything current."""
    def current():
        change(30, MAY)
        for number in range(14):
            text = f"Topic {number * 7}: backups in the wiki."
            change(0, MAY, page=f"p{number}", title=f"Page {number}", content=text)

    current()
    without = everything_a_normal_question_shows()
    retrieval_engine.clear()
    for number in range(4):
        for page in ["wiki", *(f"p{n}" for n in range(14))]:
            text = f"{QUESTION} Wiki Platform Team, note {page} {number}."
            change(0, f"2026-01-{number + 1:02}", page=page, content=text)
    current()
    assert len(retrieval_engine._history.versions) == 60
    assert "Wiki Platform Team, note" in texts(FIRST), "the old versions are there"
    assert everything_a_normal_question_shows() == without


def test_without_the_setting_nothing_is_kept_and_a_date_is_refused(monkeypatch, three_versions):
    monkeypatch.delenv("DOCUMENT_HISTORY", raising=False)
    assert RAGSettings().document_history is False
    monkeypatch.setattr(settings, "document_history", False)
    retrieval_engine.clear()
    change(10, JANUARY), change(20, MARCH)
    assert retrieval_engine._history.versions == () and "for 20 days" in texts()
    with pytest.raises(ValidationError, match="DOCUMENT_HISTORY"):
        QueryInput(text=QUESTION, as_of=FIRST)
    with pytest.raises(ValueError, match="DOCUMENT_HISTORY"):
        search(FIRST)


def test_a_typo_is_corrected_with_the_words_of_that_time(monkeypatch):
    monkeypatch.setattr(settings, "correct_typos", True)
    change(10, JANUARY, content="Backups are kept in the basement.")
    change(20, MARCH, content="Backups are kept in the penthouse.")
    typed = "Are backups in the basemnt or in the penthuose?"
    for as_of, right in ((FIRST, {"basemnt": "basement"}), (SECOND, {"penthuose": "penthouse"}), (None, {"penthuose": "penthouse"})):
        search(as_of, question=typed)
        assert retrieval_engine.get_last_funnel()["spelling_corrections"] == right


# --- the date ---


@pytest.mark.parametrize(
    "wrong", ["yesterday", "", "2026-13-01", "31.03.2026", "0001-01-01T00:00:00+05:00", 1767225600]
)
def test_nonsense_is_not_a_date(wrong):
    client = signed_client(main.app)
    for path, name in (("/retrieve", "query"), ("/query-stream", "text"), ("/submit-job", "text")):
        assert client.post(path, json={name: QUESTION, "as_of": wrong}).status_code == 422, path


def test_the_future_is_refused_and_today_is_not():
    now = datetime.now(timezone.utc)
    for later in (now + timedelta(hours=1), now + timedelta(days=2)):
        for text in (later.isoformat(), later.date().isoformat())[: 1 if later.date() == now.date() else 2]:
            with pytest.raises(ValidationError, match="future"):
                QueryInput(text=QUESTION, as_of=text)
    today = QueryInput(text=QUESTION, as_of=now.date().isoformat()).as_of
    assert now <= datetime.fromisoformat(today) <= datetime.now(timezone.utc)


def test_a_checked_date_stays_the_same_when_a_worker_checks_it_again():
    once = RetrieveDebugRequest(query="x", as_of="2026-03-10T01:00:00+02:00").as_of
    assert once == "2026-03-09T23:00:00+00:00" == RetrieveDebugRequest(query="x", as_of=once).as_of
    end = QueryInput(text="x", as_of=MARCH).as_of
    assert end == "2026-03-10T23:59:59.999999+00:00" == QueryInput(text="x", as_of=end).as_of


# --- the API and the pipeline ---


def test_every_endpoint_passes_the_date_on_and_says_it(three_versions):
    client = signed_client(main.app, "public")
    found = client.post("/retrieve", json={"query": QUESTION, "as_of": FIRST}).json()
    assert "for 10 days" in str(found["results"]) and "for 30 days" not in str(found["results"])
    assert found["as_of"].startswith(FIRST) and found["retrieval_funnel"]["history_since"]
    assert client.post("/retrieve", json={"query": QUESTION}).json()["as_of"] is None

    question = {"text": QUESTION, "enable_web_search": False, "as_of": SECOND}
    lines = client.post("/query-stream", json=question).text.strip().splitlines()
    streamed = json.loads(lines[-1].removeprefix("data: "))
    job_id = client.post("/submit-job", json=question).json()["job_id"]
    for _ in range(200):
        job = client.get(f"/get-job/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    for answer, trace in ((streamed["answer"], streamed["trace"]), (job["result"], job["trace"])):
        assert "kept for 20 days" in answer and trace["as_of"].startswith(SECOND), answer


def test_an_answer_about_the_past_uses_nothing_from_today(three_versions, monkeypatch):
    """The web, the live database and the checked standard answers only know the present."""
    monkeypatch.setattr(web_tool, "search_web", lambda query: pytest.fail("asked the web"))
    monkeypatch.setattr(labeled_query_store, "lookup", lambda *a, **k: {"answer": "99 days"})
    text = "Which service has an incident now, and how long are backups of the wiki kept?"
    for as_of in (FIRST, BEFORE):
        output = ask(as_of, text=text, enable_web_search=True)
        assert "99 days" not in output["answer"] and not output["trace"]["web_search_triggered"]
        assert "Live SQL" not in output["answer"] + str(ModelRegistry._llm.prompts)
    assert ask(text=text)["answer"] == "99 days"


def test_the_prompt_of_a_normal_question_does_not_change(three_versions):
    ask()
    with_history = ModelRegistry._llm.prompts.pop()
    retrieval_engine.clear(), semantic_cache.clear()
    change(30, MAY)
    ask()
    assert ModelRegistry._llm.prompts.pop() == with_history


def test_the_cache_never_mixes_dates(three_versions):
    answers = {as_of: ask(as_of) for as_of in (None, FIRST, SECOND)}
    for as_of, days in ((None, 30), (FIRST, 10), (SECOND, 20)):
        assert f"for {days} days" in answers[as_of]["answer"]
    assert not any(answer["trace"]["cache_hit"] for answer in answers.values())
    for as_of, before in answers.items():
        again = ask(as_of)
        assert again["trace"]["cache_hit"] and again["answer"] == before["answer"]
        assert again["trace"]["as_of"] == before["trace"]["as_of"]


def test_a_conversation_does_not_carry_names_from_the_past_into_normal_questions(three_versions):
    ask(FIRST, session_id="s-past")
    assert conversation_memory.get_history("s-past") == []
    ask(session_id="s-past")
    assert len(conversation_memory.get_history("s-past")) == 1


def test_a_normal_answer_is_not_kept_if_its_document_is_replaced_while_the_model_writes(three_versions, monkeypatch):
    """The old passage is still in the history, but it no longer supports an answer about today."""
    monkeypatch.setattr(ModelRegistry, "_llm", Reader(while_writing=lambda: change(20, "2026-07-01")))
    ask()
    monkeypatch.setattr(ModelRegistry, "_llm", Reader())
    again = ask()
    assert not again["trace"]["cache_hit"] and "for 20 days" in again["answer"]


# --- rights ---


@pytest.mark.parametrize("mode", MODES)
def test_the_past_is_at_least_as_secret_as_the_present(mode):
    change(10, JANUARY, roles=["public"])
    change(20, MARCH, roles=["admin"])
    change(30, MAY, roles=["engineering"])
    reads = {role: [bool(search(as_of, [role], mode)) for as_of in (FIRST, SECOND, THIRD)] for role in
             ("public", "admin", "engineering")}  # fmt: skip
    assert reads == {"public": [False] * 3, "admin": [False] * 3, "engineering": [False, False, True]}
    assert "for 10 days" in texts(FIRST, ["public", "engineering"], mode)
    assert "for 20 days" in texts(SECOND, ["admin", "engineering"], mode)


def test_another_tenant_sees_nothing_of_the_past(three_versions):
    change(77, JANUARY, tenant_id="other")
    assert search(FIRST, tenant_id="third") == []
    change(78, MARCH, tenant_id="other")
    assert "77" in texts(FIRST, tenant_id="other") and "77" not in texts(FIRST)


def test_if_the_current_version_is_missing_nobody_reads_the_old_ones(three_versions, monkeypatch):
    """The new version fails after the current one was removed, so nothing says who may read it."""
    with monkeypatch.context() as failing, pytest.raises(OSError):
        failing.setattr(ingestion_pipeline, "ingest", lambda *_, **__: (_ for _ in ()).throw(OSError("the model is missing")))
        change(0, "2026-07-01")
    assert search(FIRST) == [] == search()
    delete()
    assert retrieval_engine._history.versions == ()


def test_a_kept_answer_about_the_past_goes_when_the_document_becomes_secret(three_versions):
    assert "for 10 days" in ask(FIRST)["answer"]
    change(40, "2026-07-01", roles=["admin"])
    again = ask(FIRST)
    assert not again["trace"]["cache_hit"] and "10 days" not in again["answer"]


def test_also_if_it_becomes_secret_while_the_model_writes(three_versions, monkeypatch):
    secret = Reader(while_writing=lambda: change(40, "2026-07-01", roles=["admin"]))
    monkeypatch.setattr(ModelRegistry, "_llm", secret)
    ask(FIRST)
    assert semantic_cache.stats()["cached_entries"] == 0


def test_a_document_that_changes_during_the_search_is_left_out(three_versions, monkeypatch):
    rerank = retrieval_engine._reranker.rerank

    def meanwhile(*args, **options):
        delete()
        return rerank(*args, **options)

    monkeypatch.setattr(retrieval_engine._reranker, "rerank", meanwhile)
    assert search(FIRST) == []


# --- erasure ---


@pytest.mark.parametrize("way", ["the current version", "an old version", "the source"])
def test_an_erasure_removes_every_version_from_every_store(tmp_path, way):
    known = set(left_in_memory(WORD))
    page = {"title": "Greenhouse", "content": f"Backups of the wiki are kept for {WORD} days."}
    old = change(0, JANUARY, **page)
    current = change(30, MAY)
    assert WORD in ask(FIRST)["answer"]  # now also in the cache and the traces
    ModelRegistry._llm.prompts.clear()  # the list of this test, not of the app
    assert left_in_memory(WORD, known)
    if way == "the source":
        delete()
    else:
        erase_document(current if way == "the current version" else old)
    assert left_in_memory(WORD, known) == {}
    assert left_on_disk(WORD, tmp_path) == []
    assert search(FIRST) == []


def test_the_api_erases_the_history_with_the_current_document(three_versions):
    client = signed_client(main.app)
    assert client.delete(f"/documents/{three_versions[-1]}").status_code == 200
    assert retrieval_engine._history.versions == () and search(FIRST) == []


def test_the_id_of_an_old_version_erases_all_old_ones_for_those_who_may_erase_the_current_one():
    first, second, current = change(10, JANUARY), change(20, MARCH), change(30, MAY, roles=["admin"])
    assert signed_client(main.app, "compliance").delete(f"/documents/{first}").status_code == 404
    assert len(retrieval_engine._history.versions) == 2
    assert signed_client(main.app, "admin").delete(f"/documents/{second}").status_code == 200
    assert retrieval_engine._history.versions == ()
    assert [document["doc_id"] for document in retrieval_engine.list_documents()] == [current]


# --- Milvus ---


def test_old_versions_stay_out_of_milvus_and_are_gone_after_a_restart(milvus, monkeypatch):  # noqa: F811
    change(10, JANUARY), change(30, MAY)
    assert "for 10 days" not in str(milvus.rows) and "for 30 days" in str(milvus.rows)
    assert "for 10 days" in texts(FIRST) and milvus.searches == [], "Milvus is not asked about the past"
    assert retrieval_engine.get_last_funnel()["dense_search_in"] == "memory"
    assert "for 30 days" in texts() and retrieval_engine.get_last_funnel()["dense_search_in"] == "milvus"

    restart(monkeypatch, milvus)
    assert search(FIRST) == [], "not found is right, the current text would be wrong"
    assert "for 30 days" in texts(THIRD) and "for 30 days" in texts()
    assert retrieval_engine.get_last_funnel().get("as_of") is None
