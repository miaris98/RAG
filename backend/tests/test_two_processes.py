"""What goes wrong today when two API processes run side by side (specification 003, S03).

Both are real processes with a real port. They share the signing key and the SQLite files, as they would on one computer.
Every test that is marked as expected to fail names the step of the plan that repairs it. When it does, `strict` makes the
test fail until the mark is removed. The models are the substitutes of CI, and the language model is simulated.
"""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from app.security.zero_trust import ZeroTrustTokenAuthority

BACKEND = Path(__file__).resolve().parents[1]
LIMIT = 150  # requests in a minute. The app allows 600, a smaller number only makes the test shorter
SECRET_FACT = "The vault of project Heron opens with the number 7431."

SERVER = f"""
import sys

sys.path.insert(0, {str(BACKEND)!r})
from app.evaluation.experiment import use_ci_substitutes
from app.gateway.middleware import gateway_rate_limiter
from app.retrieval.embeddings import ModelRegistry

use_ci_substitutes()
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


def fault(step: str):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"spec 003, {step}")


def need(condition, what: str) -> None:
    """For the preparation of a test. An AssertionError here would look like the expected fault."""
    if not condition:
        raise RuntimeError(f"The preparation failed: {what}")


class Process:
    def __init__(self, folder: Path, key: str):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        self.address, self._key = f"http://127.0.0.1:{port}", key
        shared = {
            "ZERO_TRUST_JWT_SECRET": key, "MILVUS_PORT": "1", "RABBITMQ_HOST": "127.0.0.1", "RABBITMQ_PORT": "1",
            "ENABLE_GLINER_PII": "false", "ERASURES_DB": str(folder / "erasures.sqlite"),
            "AGENT_SESSIONS_DB": str(folder / "sessions.sqlite"), "EXPERIMENTS_DB": str(folder / "experiments.sqlite"),
            "FEEDBACK_CANDIDATES_DB": str(folder / "candidates.sqlite"), "PYTHONIOENCODING": "utf-8",
        }  # fmt: skip
        self.log = open(folder / f"{port}.log", "w+", encoding="utf-8")
        self._process = subprocess.Popen(
            [sys.executable, "-c", SERVER, str(port)], cwd=folder, env={**os.environ, **shared}, stdout=self.log, stderr=self.log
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
def pair(tmp_path_factory):
    folder, key = tmp_path_factory.mktemp("two"), os.urandom(32).hex()
    processes = [Process(folder, key) for _ in range(2)]
    try:
        for process in processes:
            process.wait()
        yield processes
    finally:
        for process in processes:
            process.stop()


def test_each_process_alone_works(pair):
    """Without this, the expected failures below could come from a broken test."""
    for number, process in enumerate(pair):
        process.add(f"Alone {number}", f"Alone {number}: the parcel station closes at nine.")
        assert process.finds(f"Alone {number}", "When does the parcel station close?")
        token = process.token()
        assert process.call("GET", "/documents", token).status_code == 200
        assert process.call("GET", "/documents", token).status_code == 401, "one process does refuse a used token"


@fault("step 4: the search moves out of the process")
def test_a_document_is_found_by_the_other_process(pair):
    first, second = pair
    first.add("Canteen", "The canteen serves soup on Tuesdays.")
    need(first.finds("canteen serves soup", "When does the canteen serve soup?"), "the first process does not find it")
    assert second.finds("canteen serves soup", "When does the canteen serve soup?")


@fault("step 4: the search moves out of the process")
def test_an_erased_document_is_gone_everywhere(pair):
    first, second = pair
    numbers = {process.add("Parking", "The parking garage is closed in August.") for process in pair}
    need(len(numbers) == 1, "both processes give the document the same number")
    need(second.finds("garage is closed", "When is the parking garage closed?"), "the second process does not find it")
    need(first.call("DELETE", f"/documents/{numbers.pop()}").status_code == 200, "it was not erased")
    assert not second.finds("garage is closed", "When is the parking garage closed?")


@fault("step 5: one answer cache for all")
def test_an_erased_text_is_not_in_the_cache_of_the_other_process(pair):
    first, second = pair
    question = {"text": "Which number opens the vault of project Heron?", "enable_web_search": False}
    numbers = {process.add("Heron", SECRET_FACT) for process in pair}

    def ask() -> dict:
        job = second.call("POST", "/submit-job", json=question).json()["job_id"]
        for _ in range(120):
            state = second.call("GET", f"/get-job/{job}").json()
            if state["status"] in ("completed", "failed"):
                need(state["status"] == "completed", str(state))
                return state
            time.sleep(0.25)
        raise RuntimeError("The question was never answered.")

    ask()
    before = ask()
    need(before["trace"]["cache_hit"] and "7431" in before["result"], "the answer is not in the cache")
    need(first.call("DELETE", f"/documents/{numbers.pop()}").status_code == 200, "it was not erased")
    after = ask()
    assert not (after["trace"]["cache_hit"] and "7431" in after["result"])


@fault("step 5: shared list of used tokens")
def test_a_stolen_token_works_only_once(pair):
    first, second = pair
    token = first.token()
    need(first.call("GET", "/documents", token).status_code == 200, "the token does not work at all")
    assert second.call("GET", "/documents", token).status_code == 401


@fault("step 5: one audit log for all")
def test_the_audit_log_holds_what_both_did(pair):
    names = [f"Audit {number}" for number in range(2)]
    for process, name in zip(pair, names):
        reply = process.call("POST", "/security/token", json={"subject": name, "roles": ["public"], "ttl_sec": 60})
        need(reply.status_code == 200, reply.text)
    logs = [str(process.call("GET", "/audit-logs").json()) for process in pair]
    need(names[0] in logs[0] and names[1] in logs[1], "each process writes down its own events")
    assert all(name in log for name in names for log in logs)


@fault("step 5: shared jobs")
def test_the_answer_of_a_job_can_be_fetched_from_the_other_process(pair):
    first, second = pair
    job = first.call("POST", "/submit-job", json={"text": "When does the canteen open?", "enable_web_search": False}).json()["job_id"]
    need(first.call("GET", f"/get-job/{job}").status_code == 200, "the first process does not know its own job")
    assert second.call("GET", f"/get-job/{job}").status_code == 200


@fault("step 5: shared rate limit")
def test_the_rate_limit_counts_the_requests_of_both(pair):
    """The last test, because nothing gets through afterwards."""
    first, second = pair
    codes = {requests.get(first.address + "/health", timeout=30).status_code for _ in range(LIMIT + 1)}
    need(429 in codes, "the first process has no limit")
    assert requests.get(second.address + "/health", timeout=30).status_code == 429
