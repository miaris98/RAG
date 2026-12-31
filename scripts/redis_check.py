"""Checks the Redis of docker-compose.yml with the code of the app: how much time it costs, what happens if it hangs or
ends, and whether an erased text is also gone from its file. Writes evals/reports/shared-state.md.

  python scripts/redis_check.py

It starts a Redis of its own in Docker, with the image and the command of docker-compose.yml, and removes it at the end.
The models are the simple substitutes of CI, because only the way to Redis is measured.
"""

import os
import shlex
import socket
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from statistics import median, quantiles

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from app.evaluation import experiment  # noqa: E402

os.environ.update(experiment.ISOLATED_ENV)

from app import shared_state  # noqa: E402
from app.data.erasure import erase_document  # noqa: E402
from app.gateway.middleware import GatewayRateLimiter  # noqa: E402
from app.guardrails.audit import TamperEvidentAuditLogger, audit_logger  # noqa: E402
from app.ingestion.pipeline import ingestion_pipeline  # noqa: E402
from app.models import DocumentInput  # noqa: E402
from app.retrieval.semantic_cache import SemanticQueryCache  # noqa: E402
from app.security.zero_trust import ZeroTrustError, ZeroTrustTokenAuthority  # noqa: E402
from app.shared_state import Shelf, StateDown  # noqa: E402

NAME = "rag-redis-check"
REPORT = ROOT / "evals" / "reports" / "shared-state.md"
TIMES, SAVED_ANSWERS = 300, 256
WORD = "Quuxberry"
RIGHTS = {"tenant_id": "default", "user_roles": ["public"], "retrieval_mode": "dense", "enable_web_search": False}


def docker(*command: str) -> str:
    done = subprocess.run(["docker", *command], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"docker {command[0]} did not work: {done.stderr}")
    return done.stdout


def seconds(work) -> float:
    begin = time.perf_counter()
    try:
        work()
    except StateDown:
        pass
    return time.perf_counter() - begin


def until(true, what: str, at_most_s: float = 20) -> float:
    begin = time.perf_counter()
    while not true():
        if time.perf_counter() - begin > at_most_s:
            raise SystemExit(f"This never happened: {what}")
        time.sleep(0.05)
    return time.perf_counter() - begin


def what_a_question_costs() -> dict:
    """Milliseconds for each thing that a question needs, the median and the slowest 5 %."""
    authority, limiter, cache = ZeroTrustTokenAuthority("k" * 40), GatewayRateLimiter(10**6), SemanticQueryCache()
    log, traces = TamperEvidentAuditLogger(), Shelf("check-traces", most=500)
    tokens = [authority.issue_token("anna") for _ in range(TIMES)]
    for number in range(SAVED_ANSWERS):
        answer = {"answer": f"Answer {number}. " * 40, "tools": [], "trace": {"citations": [{"doc_id": "d", "chunk_id": f"c{number}"}]}}
        cache.store(f"question number {number}", **RIGHTS, response_payload=answer, doc_ids={"d"})
    trace = {"query": "?", "spans": ["x" * 100] * 200}  # 20 KB, about the size of a real one
    ways = {
        "Check a one-time token": lambda number: authority.verify_token(tokens[number]),
        "Count for the rate limit": lambda number: limiter.allow("anna"),
        f"Look through {SAVED_ANSWERS} saved answers": lambda number: cache.lookup(f"something new {number}", **RIGHTS),
        "Write an event into the audit log": lambda number: log.log_event("check", summary=f"event {number}"),
        "Keep a trace of 20 KB": lambda number: traces.put(str(number), trace, documents=["d"]),
    }
    costs = {}
    for name, way in ways.items():
        took = [seconds(lambda: way(number)) * 1000 for number in range(TIMES)]
        costs[name] = (median(took), quantiles(took, n=20)[-1])
    return costs


def in_the_file() -> bool:
    return bool(docker("exec", NAME, "sh", "-c", f"grep -rl {WORD} /data || true").strip())


def main() -> None:
    service = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["redis"]
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    experiment.use_ci_substitutes()
    in_memory = what_a_question_costs()
    docker("run", "-d", "--name", NAME, "-p", f"127.0.0.1:{port}:6379", service["image"], *shlex.split(service["command"]))
    try:
        redis = shared_state.connection = shared_state.Connection(f"redis://127.0.0.1:{port}/0")

        def answers() -> bool:
            redis._next_try = 0.0
            return redis.answers()

        until(answers, "Redis answers")
        in_redis = what_a_question_costs()

        doc_id = ingestion_pipeline.ingest(DocumentInput(title="Greenhouse", content=f"The {WORD} grows here."))["doc_id"]
        Shelf("traces").put("t", {"trace_id": "t", "query": WORD, "retrieved_doc_ids": [doc_id]}, documents=[doc_id])
        if not in_the_file():
            raise SystemExit("The word never was in the file, so this would prove nothing")
        erase_document(doc_id)
        clean_s = until(lambda: not in_the_file(), "the erased word is gone from the file")

        authority = ZeroTrustTokenAuthority("k" * 40)
        token = authority.issue_token("anna")
        authority.verify_token(token)
        docker("restart", NAME)
        until(answers, "Redis answers after a restart")
        before = audit_logger.get_logs(limit=1)["total_events"]
        for number in range(200):
            audit_logger.log_event("check", summary=f"before the end {number}")
        docker("kill", NAME)
        docker("start", NAME)
        until(answers, "Redis answers after a sudden end")
        after = audit_logger.get_logs(limit=1)
        lost = before + 200 - after["total_events"]
        try:
            authority.verify_token(token)
            refused = False
        except ZeroTrustError:
            refused = True

        docker("pause", NAME)
        hangs = [seconds(redis.answers) for _ in range(2)]
        docker("unpause", NAME)
        back_s = until(redis.answers, "the app finds Redis again")
        used = redis.ask(lambda client: client.info("memory"))["used_memory"] / 1024 / 1024
    finally:
        docker("rm", "-f", "-v", NAME)

    rows = [
        f"| {name} | {in_memory[name][0]:.2f} | {in_redis[name][0]:.2f} | {in_redis[name][1]:.2f} |" for name in in_memory
    ]  # fmt: skip
    extra = sum(in_redis[name][0] - in_memory[name][0] for name in in_memory)
    REPORT.write_text(
        f"""# What Redis Costs, and What Happens Without It

> Made by `python scripts/redis_check.py` on {date.today().isoformat()}, with `{service["image"]}` in Docker on a laptop and the code of the app. Each row was measured {TIMES} times. The models are the simple substitutes of CI, because only the way to Redis counts here.

| For each question, in milliseconds | In the memory | In Redis | In Redis, slowest 5 % |
| :-- | --: | --: | --: |
{chr(10).join(rows)}

Together, Redis adds about {extra:.0f} ms to a question. It used {used:.0f} MB of memory with this data.

## What Happens If Something Goes Wrong

| Event | Result |
| :-- | :-- |
| A document is erased | Its text was gone from the file of Redis after {clean_s:.1f} seconds |
| Redis restarts, and then ends suddenly after 200 more events | {lost} events of the audit log are lost, the chain is {"valid" if after["chain_valid"] else "BROKEN"}, and the used token is {"still refused" if refused else "ACCEPTED AGAIN"} |
| Redis hangs | The first request waits for {hangs[0]:.1f} seconds, the next ones get their 503 after {hangs[1] * 1000:.1f} ms |
| Redis is back | The app used it again after {back_s:.1f} seconds |

If the whole computer ends suddenly, up to one second of events can be lost, because Redis writes to the disk once a second. That was not tested.
""",
        encoding="utf-8", newline="\n",
    )  # fmt: skip
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
