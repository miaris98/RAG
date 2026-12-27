"""Specification 002, N26: the MCP server against version 2026-07-28 of the protocol.

These tests send plain HTTP and use no MCP library, so they see what is really on the wire. The table in
docs/MCP_PROTOCOL_2026_07_28.md lists every change of the specification, and the last test keeps it honest.
"""

import json
import re
from pathlib import Path

import httpx
import pytest
from test_otel_export import by_name, received  # noqa: F401
from test_phase2_agent import READER, WRITER, call, documents, model, reply, sessions, small_models, stored  # noqa: F401
from test_phase3_mcp import READING, WRITING, agent_over_mcp, signing_key, token, url  # noqa: F401

import mcp_server
from app import __version__ as VERSION
from app.agent.tool_agent import run_agent
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput
from app.security import zero_trust_auth

OURS = "2026-07-28"
KEY = "io.modelcontextprotocol/"
TABLE = Path(__file__).resolve().parents[2] / "docs" / "MCP_PROTOCOL_2026_07_28.md"
LISTS = ("server/discover", "tools/list", "prompts/list", "resources/list", "resources/templates/list")


def post(url, method, caller=READER, version=OURS, headers=None, meta=None, without=(), **params):
    """One request as the specification describes it. Gives the status and the answer."""
    params["_meta"] = {
        f"{KEY}protocolVersion": version,
        f"{KEY}clientCapabilities": {"elicitation": {"form": {}}},
        f"{KEY}clientInfo": {"name": "test", "version": "1"},
        **(meta or {}),
    }
    sent = {
        "Authorization": f"Bearer {token(caller)}",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": version,
        "Mcp-Method": method,
        **({"Mcp-Name": params["name"]} if "name" in params else {}),
        **(headers or {}),
    }
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    answer = httpx.post(url, headers={k: v for k, v in sent.items() if k not in without}, json=body, timeout=30)
    assert "mcp-session-id" not in answer.headers
    return answer.status_code, answer.json()


def result(url, method, *args, **options):
    status, answer = post(url, method, *args, **options)
    assert status == 200 and "error" not in answer, answer
    return answer["result"]


def error(url, method, *args, **options):
    status, answer = post(url, method, *args, **options)
    return status, answer["error"]["code"]


def erase(url, doc_id, answer=None, state=None, ask=post, **options):
    params = {"name": "gdpr_erase_document", "arguments": {"doc_id": doc_id}}
    if answer:
        params |= {"inputResponses": answer, **({"requestState": state} if state else {})}
    return ask(url, "tools/call", WRITER, **params, **options)


def asked(url, doc_id):
    """The question of the server, answered with yes, and the state that belongs to it."""
    question = erase(url, doc_id, ask=result)
    assert question["resultType"] == "input_required"
    [name] = question["inputRequests"]
    return {name: {"action": "accept", "content": {"confirm": True}}}, question["requestState"]


@pytest.fixture
def two_pages(documents):  # noqa: F811
    pages = [DocumentInput(title=f"Page {name}", content=f"Soup is served at {name}.", source=name) for name in ("noon", "six")]
    return [ingestion_pipeline.ingest(page)["doc_id"] for page in pages]


# --- one request is enough ---


def test_the_first_request_can_already_call_a_tool(url, documents):  # noqa: F811
    found = result(url, "tools/call", name="retrieve_hybrid", arguments={"query": "wiki backups"})
    assert found["structuredContent"]["chunks"] and found["resultType"] == "complete"


def test_the_server_says_who_it_is_and_only_announces_what_it_does(url):  # noqa: F811
    about = result(url, "server/discover")
    assert about["supportedVersions"] == [OURS]
    assert about["_meta"][f"{KEY}serverInfo"] == {"name": "staff-rag", "version": VERSION}
    announced = json.dumps(about["capabilities"])
    assert "tools" in about["capabilities"]
    assert "true" not in announced, "nothing here ever changes, so no message about a change will come"
    assert not {"logging", "completions", "extensions"} & set(about["capabilities"])


def test_every_result_says_that_it_is_complete_and_who_sent_it(url, documents):  # noqa: F811
    results = [result(url, method) for method in LISTS]
    results.append(result(url, "tools/call", name="query_live_sql_inventory", arguments={"sql": "SELECT 1"}))
    for one in results:
        assert one["resultType"] == "complete" and one["_meta"][f"{KEY}serverInfo"]["version"] == VERSION


@pytest.mark.parametrize("method", [
    "initialize", "ping", "logging/setLevel", "resources/subscribe", "resources/unsubscribe", "subscriptions/listen",
    "tasks/get", "tasks/list", "tasks/result",
])  # fmt: skip
def test_what_was_removed_or_is_not_offered_does_not_exist(url, method):  # noqa: F811
    more = {"notifications": {"toolsListChanged": True}} if method == "subscriptions/listen" else {}
    assert error(url, method, **more) == (404, -32601)


def test_there_is_no_stream_to_open_with_get(url):  # noqa: F811
    headers = {"Authorization": f"Bearer {token(READER)}", "Accept": "text/event-stream", "MCP-Protocol-Version": OURS}
    assert httpx.get(url, headers={**headers, "Last-Event-ID": "1"}, timeout=5).status_code == 405


# --- headers and errors ---


def test_the_headers_must_say_the_same_as_the_body(url, two_pages):  # noqa: F811
    """A proxy decides by the headers. If the body could say something else, it would be fooled."""
    assert error(url, "tools/list", without=["Mcp-Method"]) == (400, -32020)
    assert error(url, "tools/list", headers={"Mcp-Method": "server/discover"}) == (400, -32020)
    assert erase(url, two_pages[0], ask=error, headers={"Mcp-Name": "retrieve_hybrid"}) == (400, -32020)
    assert erase(url, two_pages[0], ask=error, without=["Mcp-Name"]) == (400, -32020)


def test_errors_have_the_new_numbers(url, two_pages):  # noqa: F811
    status, answer = post(url, "tools/list", version="2099-01-01")
    assert (status, answer["error"]["code"]) == (400, -32022) and answer["error"]["data"]["supported"] == [OURS]
    assert erase(url, two_pages[0], ask=error, meta={f"{KEY}clientCapabilities": {}}) == (400, -32021)
    missing = {"uri": "file:///nothing", "headers": {"Mcp-Name": "file:///nothing"}}
    assert error(url, "resources/read", **missing)[1] == -32602


# --- lists ---


def test_a_shared_cache_must_not_keep_a_list(url):  # noqa: F811
    """The list of tools depends on the rights of the caller. One that is marked public could reach somebody else."""
    for method in LISTS:
        for caller in (READER, WRITER):
            answer = result(url, method, caller)
            assert answer["cacheScope"] == "private" and answer["ttlMs"] >= 0, method


def test_the_tools_depend_on_the_rights_and_on_nothing_else(url):  # noqa: F811
    def names(caller):
        return [tool["name"] for tool in result(url, "tools/list", caller)["tools"]]

    first = {caller: names(caller) for caller in (READER, WRITER)}
    assert set(first[READER]) == READING and set(first[WRITER]) == READING | WRITING
    for caller in (WRITER, READER, WRITER):
        assert names(caller) == first[caller], "always in the same order"


# --- the question to a person ---


def test_a_yes_erases_exactly_the_document_of_the_question(url, two_pages):  # noqa: F811
    yes, state = asked(url, two_pages[0])
    before = stored()
    assert erase(url, two_pages[1], yes, state, ask=error)[1] == -32602, "the state belongs to another document"
    assert erase(url, two_pages[0], yes, state[:-4] + "AAAA", ask=error)[1] == -32602, "changed on the way"
    assert erase(url, two_pages[0], yes, None, ask=result)["resultType"] == "input_required", "never asked, so ask now"
    assert stored() == before
    assert not erase(url, two_pages[0], yes, state, ask=result)["isError"] and len(stored()) == len(before) - 1


def test_the_yes_of_somebody_else_does_not_count(url, two_pages):  # noqa: F811
    yes, state = asked(url, two_pages[0])
    other = WRITER.__class__("another-writer", WRITER.tenant_id, WRITER.roles)
    params = {"name": "gdpr_erase_document", "arguments": {"doc_id": two_pages[0]}, "inputResponses": yes}
    assert error(url, "tools/call", other, requestState=state, **params)[1] == -32602


def test_another_process_or_a_restart_accepts_the_answer(url, two_pages, monkeypatch):  # noqa: F811
    """The protocol has no sessions, so the answer can arrive at a server that did not ask."""
    monkeypatch.setattr(zero_trust_auth, "_secret", b"a test key that is long enough to sign with")
    with mcp_server.serve_in_background() as first:
        yes, state = asked(first, two_pages[0])
    with mcp_server.serve_in_background() as second:
        assert not erase(second, two_pages[0], yes, state, ask=result)["isError"]
    monkeypatch.setattr(zero_trust_auth, "_secret", b"another key that is long enough to sign with")
    with mcp_server.serve_in_background() as stranger:
        yes, state = asked(stranger, two_pages[1])
    monkeypatch.setattr(zero_trust_auth, "_secret", b"a test key that is long enough to sign with")
    with mcp_server.serve_in_background() as third:
        assert erase(third, two_pages[1], yes, state, ask=error)[1] == -32602


# --- traces ---


def test_the_trace_of_the_client_goes_on_in_the_server(url, documents, received):  # noqa: F811
    trace, parent = "0af7651916cd43dd8448eb211c80319c", "b7ad6b7169203331"
    call = {"name": "retrieve_hybrid", "arguments": {"query": "wiki backups"}}
    result(url, "tools/call", meta={"traceparent": f"00-{trace}-{parent}-01"}, **call)
    result(url, "tools/call", meta={"traceparent": "nonsense"}, **call)
    spans = received()
    tools = [span for span in spans if span.name == "execute_tool retrieve_hybrid"]
    assert len(tools) == 2 and tools[0].trace_id.hex() == trace and tools[0].parent_span_id.hex() == parent
    assert tools[1].trace_id.hex() != trace
    searches = [span for span in spans if span.trace_id.hex() == trace and span.parent_span_id == tools[0].span_id]
    assert searches, "the search belongs to the tool call"
    assert "wiki backups" not in str(spans)


def test_the_agent_the_server_and_the_search_are_one_trace(documents, model, agent_over_mcp, received):  # noqa: F811
    model(reply("", call("search_documents", query="wiki backups")), reply("35 days [Doc 1]."))
    run_agent("How long are wiki backups kept?", READER)
    spans = received()
    [server] = [span for span in spans if span.name == "execute_tool retrieve_hybrid"]
    assert server.trace_id == by_name(spans)["invoke_agent tool_agent"].trace_id


# --- the table ---


def rows():
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in TABLE.read_text(encoding="utf-8").splitlines()]
    return [row for row in cells if re.fullmatch(r"(M|S|D|O)\d+", row[0])]


def test_the_table_has_every_change_and_a_test_for_each_one_that_is_done():
    found = rows()
    expected = [f"M{n}" for n in range(1, 10)] + [f"S{n}" for n in range(1, 13)] + [f"D{n}" for n in range(1, 5)]
    assert [row[0] for row in found] == [*expected, "O1", "O2", "O3"]
    here = Path(__file__).read_text(encoding="utf-8") + (Path(__file__).parent / "test_phase3_mcp.py").read_text(encoding="utf-8")
    for number, _, status, proof in found:
        assert status in ("Done", "Not needed", "Missing"), number
        named = re.findall(r"`(test_\w+)`", proof)
        assert all(f"def {name}(" in here for name in named), number
        assert named or status != "Done", number
