"""Two API processes side by side do the same as one (specification 003, S03).

Both are real processes with a real port. They share the signing key and the SQLite files, as they would on one computer,
a Milvus and a Redis. Those are the stand-ins of the other tests, which both reach over a port. With TEST_MILVUS_PORT and
TEST_REDIS_PORT they are real ones. Step 3 of the plan wrote these tests first: ten of them were expected to fail, and
steps 4 and 5 repaired what they showed. The models are the substitutes of CI, and the language model is simulated.
"""

import os
import socket
import subprocess
import sys
import threading
import time
from multiprocessing.managers import BaseManager
from pathlib import Path

import pytest
import requests
from test_stored_copy import FakeMilvus

from app.security.zero_trust import ZeroTrustTokenAuthority
from app.shared_state import Connection

BACKEND = Path(__file__).resolve().parents[1]
LIMIT = 300  # requests in a minute, for both together. The app allows 600, a smaller number only makes the test shorter
SECRET_FACT = "The vault of project Heron opens with the number 7431."
REAL_MILVUS = os.environ.get("TEST_MILVUS_PORT", "")

SERVER = f"""
import os
import sys

sys.path.insert(0, {str(BACKEND)!r})
from app.evaluation.experiment import use_ci_substitutes
from app.gateway.middleware import gateway_rate_limiter
from app.retrieval.embeddings import ModelRegistry

use_ci_substitutes()
if len(sys.argv) > 2:
    from multiprocessing.managers import BaseManager

    from app.retrieval.milvus_copy import MilvusCopy

    BaseManager.register("milvus")
    manager = BaseManager(address=("127.0.0.1", int(sys.argv[2])), authkey=os.environ["STAND_IN_KEY"].encode())
    manager.connect()
    milvus = manager.milvus()
    MilvusCopy._reachable = staticmethod(lambda: True)
    MilvusCopy._client = lambda self: milvus
    MilvusCopy._create = lambda self, client, dimension: milvus.create()
gateway_rate_limiter.max_requests_per_window = {LIMIT}


class SimulatedModel:
    def bind(self, **_):
        return self

    def invoke(self, prompt, **_):
        return type("Reply", (), {{"content": {SECRET_FACT!r} + " [1]", "usage_metadata": None}})()


ModelRegistry._llm = SimulatedModel()
import main
import uvicorn

uvicorn.run(main.app, host="127.0.0.1", port=int(sys.argv[1]), log_level="error")
"""


def need(condition, what: str) -> None:
    """For the preparation of a test, so that a problem there does not look like a fault of the app."""
    if not condition:
        raise RuntimeError(f"The preparation failed: {what}")


class Process:
    def __init__(self, folder: Path, key: str, stand_in: str, redis_address: str):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        self.address, self._key = f"http://127.0.0.1:{port}", key
        shared = {
            "ZERO_TRUST_JWT_SECRET": key, "PASSAGES_IN": "milvus", "REDIS_URL": redis_address, "STAND_IN_KEY": key, "MILVUS_PORT": REAL_MILVUS or "1",
            **({"MILVUS_COLLECTION": f"two_processes_{key[:8]}"} if REAL_MILVUS else {}), "RABBITMQ_HOST": "127.0.0.1", "RABBITMQ_PORT": "1",
            "ENABLE_GLINER_PII": "false", "ERASURES_DB": str(folder / "erasures.sqlite"),
            "AGENT_SESSIONS_DB": str(folder / "sessions.sqlite"), "EXPERIMENTS_DB": str(folder / "experiments.sqlite"),
            "FEEDBACK_CANDIDATES_DB": str(folder / "candidates.sqlite"), "PYTHONIOENCODING": "utf-8",
        }  # fmt: skip
        self.log = open(folder / f"{port}.log", "w+", encoding="utf-8")
        self._process = subprocess.Popen(
            [sys.executable, "-c", SERVER, str(port), *([stand_in] if stand_in else [])], cwd=folder, env={**os.environ, **shared}, stdout=self.log, stderr=self.log
        )

    def token(self) -> str:
        authority = ZeroTrustTokenAuthority()
        authority._secret = self._key.encode()
        return authority.issue_token("tester", roles=["public", "admin"], tenant_id="default")

    def call(self, method: str, path: str, token: str = "", **more) -> requests.Response:
        headers = {"X-Service-Token": token or self.token()}
        return requests.request(method, self.address + path, headers=headers, timeout=60, **more)

    def add(self, title: str, text: str) -> str:
        reply = self.call("POST", "/ingest", json={"title": title, "source": title, "content": text})
        need(reply.status_code == 200, reply.text)
        return next(one["doc_id"] for one in self.call("GET", "/documents").json()["documents"] if one["title"] == title)

    def finds(self, text: str, question: str) -> bool:
        reply = self.call("POST", "/retrieve", json={"query": question, "top_k": 5})
        need(reply.status_code == 200, reply.text)
        return any(text in one["content"] for one in reply.json()["results"])

    def wait(self) -> None:
        for _ in range(240):
            if self._process.poll() is not None:
                break
            try:
                requests.get(self.address + "/health", timeout=5)
                return
            except requests.ConnectionError:
                time.sleep(0.25)
        self.log.seek(0)
        raise RuntimeError(f"The API process did not start: {self.log.read()[-2000:]}")

    def stop(self) -> None:
        self._process.terminate()
        self._process.wait(timeout=20)
        self.log.close()


@pytest.fixture(scope="module")
def start(tmp_path_factory, redis_address):
    """Starts one more process with the same places."""
    folder, key, stand_in, milvus = tmp_path_factory.mktemp("two"), os.urandom(32).hex(), "", FakeMilvus()
    Connection(redis_address).ask(lambda client: client.flushdb())
    if not REAL_MILVUS:

        class Manager(BaseManager):
            pass

        Manager.register("milvus", callable=lambda: milvus)
        server = Manager(address=("127.0.0.1", 0), authkey=key.encode()).get_server()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        stand_in = str(server.address[1])
    processes = []

    def one_more():
        processes.append(Process(folder, key, stand_in, redis_address))
        return processes[-1]

    try:
        yield one_more
        if REAL_MILVUS:
            from pymilvus import MilvusClient

            MilvusClient(uri=f"http://127.0.0.1:{REAL_MILVUS}").drop_collection(f"two_processes_{key[:8]}")
    finally:
        for process in processes:
            process.stop()


@pytest.fixture(scope="module")
def pair(start):
    processes = [start(), start()]
    for process in processes:
        process.wait()
    return processes


def test_each_process_alone_works(pair):
    for number, process in enumerate(pair):
        process.add(f"Alone {number}", f"Alone {number}: the parcel station closes at nine.")
        assert process.finds(f"Alone {number}", "When does the parcel station close?")
        token = process.token()
        assert process.call("GET", "/documents", token).status_code == 200
        assert process.call("GET", "/documents", token).status_code == 401, "one process does refuse a used token"


def test_a_document_is_found_by_the_other_process_at_once(pair):
    """SC-2 allows 5 seconds. The first search of the other process has to find it."""
    first, second = pair
    for number in range(5):
        first.add(f"Canteen {number}", f"The canteen serves soup number {number} on Tuesdays.")
        assert second.finds(f"canteen serves soup number {number}", f"When does the canteen serve soup number {number}?")


def test_both_processes_return_the_same(pair):
    """SC-1 with the substitutes of CI. evals/reports/shared-search-dev.md has the real models and the `dev` questions."""
    for number, process in enumerate([*pair, *pair]):
        process.add(f"Rule {number}", f"Rule {number}: the gate {number} closes at {number + 5} o'clock, and the lamp stays on.")
    for question in ("When does the gate 2 close?", "Which lamp stays on?", "rule 3", "What is served on Tuesdays?"):
        for mode in ("dense", "sparse", "hybrid_graph_rerank"):
            asked = {"query": question, "top_k": 5, "retrieval_mode": mode}
            answers = [process.call("POST", "/retrieve", json=asked).json()["results"] for process in pair]
            assert answers[0] == answers[1] and answers[0]


def test_an_erased_document_is_gone_everywhere(pair):
    first, second = pair
    numbers = {process.add("Parking", "The parking garage is closed in August.") for process in pair}
    need(len(numbers) == 1, "both processes give the document the same number")
    need(second.finds("garage is closed", "When is the parking garage closed?"), "the second process does not find it")
    need(first.call("DELETE", f"/documents/{numbers.pop()}").status_code == 200, "it was not erased")
    assert not second.finds("garage is closed", "When is the parking garage closed?")


def ask(process, text: str) -> dict:
    job = process.call("POST", "/submit-job", json={"text": text, "enable_web_search": False}).json()["job_id"]
    for _ in range(120):
        state = process.call("GET", f"/get-job/{job}").json()
        if state["status"] in ("completed", "failed"):
            need(state["status"] == "completed", str(state))
            return state
        time.sleep(0.25)
    raise RuntimeError("The question was never answered.")


def test_an_erased_text_is_not_in_the_cache_of_the_other_process(pair):
    first, second = pair
    question = "Which number opens the vault of project Heron?"
    numbers = {process.add("Heron", SECRET_FACT) for process in pair}
    ask(second, question)
    before = ask(second, question)
    need(before["trace"]["cache_hit"] and "7431" in before["result"], "the answer is not in the cache")
    need(first.call("DELETE", f"/documents/{numbers.pop()}").status_code == 200, "it was not erased")
    assert not ask(second, question)["trace"]["cache_hit"]


def test_a_new_document_clears_the_old_answers_of_the_other_process(pair):
    """In one process it does. Otherwise the old answer would stay for up to a day."""
    first, second = pair
    question = "When does the swimming pool open on Sunday?"
    second.add("Pool", "The swimming pool opens at ten on Saturday and on Sunday.")
    ask(second, question)
    need(ask(second, question)["trace"]["cache_hit"], "the answer is not in the cache")
    first.add("Pool in summer", "The swimming pool opens at eight on Sunday, from June to August.")
    assert not ask(second, question)["trace"]["cache_hit"]


def test_a_stolen_token_works_only_once(pair):
    first, second = pair
    token = first.token()
    need(first.call("GET", "/documents", token).status_code == 200, "the token does not work at all")
    assert second.call("GET", "/documents", token).status_code == 401


def test_the_audit_log_holds_what_both_did(pair):
    names = [f"Audit {number}" for number in range(2)]
    for process, name in zip(pair, names):
        reply = process.call("POST", "/security/token", json={"subject": name, "roles": ["public"], "ttl_sec": 60})
        need(reply.status_code == 200, reply.text)
    logs = [str(process.call("GET", "/audit-logs").json()) for process in pair]
    need(names[0] in logs[0] and names[1] in logs[1], "each process writes down its own events")
    assert all(name in log for name in names for log in logs)


def test_the_answer_of_a_job_can_be_fetched_from_the_other_process(pair):
    first, second = pair
    job = first.call("POST", "/submit-job", json={"text": "When does the canteen open?", "enable_web_search": False}).json()["job_id"]
    need(first.call("GET", f"/get-job/{job}").status_code == 200, "the first process does not know its own job")
    assert second.call("GET", f"/get-job/{job}").status_code == 200


def test_an_erasure_reaches_the_traces_and_ratings_of_the_other_process(pair):
    first, second = pair
    fact = "The archive of project Osprey is in cellar 8."
    number = first.add("Osprey", fact)
    trace = ask(second, "Where is the archive of project Osprey?")["trace"]["trace_id"]
    rating = {"rating": "down", "query": "Where is Osprey?", "trace_id": trace, "comment": "It is in cellar 9."}
    need(second.call("POST", "/feedback", json=rating).status_code == 200, "the rating was refused")

    def texts():
        rows = [first.call("GET", path).json() for path in ("/traces", "/feedback", "/cqrs/read-model")]
        return [word in str(rows) for word in ("archive of project Osprey", "cellar 9", "'Osprey'")]

    need(texts() == [True] * 3, "the first process does not see what the second one keeps")
    need(second.call("DELETE", f"/documents/{number}").status_code == 200, "it was not erased")
    assert texts() == [False] * 3


def test_a_restart_forgets_nothing(pair, start):
    """Without Redis, the used tokens, the jobs and the audit log were gone with the process."""
    first, _ = pair
    token = first.token()
    job = first.call("POST", "/submit-job", json={"text": "When does the canteen open?", "enable_web_search": False}, token=token).json()
    first.call("POST", "/security/token", json={"subject": "Before the restart", "roles": ["public"], "ttl_sec": 60})
    restarted = start()
    restarted.wait()
    assert restarted.call("GET", "/documents", token).status_code == 401
    assert restarted.call("GET", f"/get-job/{job['job_id']}").status_code == 200
    log = restarted.call("GET", "/audit-logs").json()
    assert log["chain_valid"] and "Before the restart" in str(log)


def test_the_rate_limit_counts_the_requests_of_both(pair):
    """The last test, because nothing gets through afterwards."""
    first, second = pair
    codes = {requests.get(first.address + "/health", timeout=30).status_code for _ in range(LIMIT + 1)}
    need(429 in codes, "the first process has no limit")
    assert requests.get(second.address + "/health", timeout=30).status_code == 429
