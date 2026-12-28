"""Finds out how much traffic the search can take. It starts its own API with the evaluation corpus.

  python scripts/load_test.py measure after
  python scripts/load_test.py report
  python scripts/load_test.py budget

`measure` saves the numbers under a name, `report` compares everything that was saved. No language model is used.
`budget` asks the dev questions with different time budgets. It simulates the language model.
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "scripts")]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.evaluation.dataset import EVALS_DIR, load_corpus, load_questions  # noqa: E402
from app.evaluation.load import (  # noqa: E402
    Reply, arrivals, budget_report, budget_row, load_report, percentile, summarize,
)  # fmt: skip

PORT = 8765
RATES, SECONDS, GOAL = (1, 1.5, 2, 2.5, 3), 30, 2.0
QUESTIONS = 20
SAVED = EVALS_DIR / "runs" / "load"
REPORT = EVALS_DIR / "reports" / "load-test.md"
BUDGETS = (2, 5, 15)  # seconds
BUDGET_REPORT = EVALS_DIR / "reports" / "time-budget-dev.md"


def index_the_corpus() -> dict:
    import evaluate as ev
    from app.evaluation.experiment import index_corpus

    version = ev.load_version("baseline")
    ev.apply_environment(version)
    ev.use_real_models(EVALS_DIR / ".cache")
    index_corpus(version, load_corpus())
    return version


def measure_budgets() -> None:
    from app.agent.graph import execute_rag_pipeline
    from app.agent.nodes import own_words
    from app.evaluation.experiment import _query_input as query_input_for
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.hybrid import retrieval_engine

    version = index_the_corpus()
    ModelRegistry._embeddings = ModelRegistry._embeddings._model  # a real question has no saved vector
    records = json.loads((EVALS_DIR / "runs" / "dev" / "baseline.json").read_text(encoding="utf-8"))["records"]
    questions = {question.id: question for question in load_questions("dev")}

    class SimulatedModel:
        def invoke(self, prompt, timeout=None):
            needed = saved["latency_s"] - (time.perf_counter() - began)
            time.sleep(max(0.0, needed if timeout is None else min(needed, timeout)))
            if timeout is not None and needed > timeout:
                raise TimeoutError("simulated: the model needs longer")
            return type("Reply", (), {"content": own_words(saved["answer"]), "usage_metadata": None})()

    ModelRegistry._llm = SimulatedModel()
    began, saved = time.perf_counter(), records[0]
    execute_rag_pipeline(query_input_for(version, questions[saved["id"]]))  # loads what is only loaded once
    rows = [budget_row(None, [{"seconds": record["latency_s"], "skipped": []} for record in records])]
    for budget in BUDGETS:
        answers = []
        for saved in records:
            question = query_input_for(version, questions[saved["id"]])
            began = time.perf_counter()
            trace = execute_rag_pipeline(question.model_copy(update={"time_budget_ms": budget * 1000}))["trace"]
            answers.append({"seconds": time.perf_counter() - began, "skipped": trace["skipped_steps"]})
        rows.append(budget_row(budget, answers))
        print(rows[-1], flush=True)
    text = budget_report(rows, len(retrieval_engine._chunks_by_id))
    BUDGET_REPORT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {BUDGET_REPORT.relative_to(ROOT)}")


def serve() -> None:
    import uvicorn

    from app.retrieval.embeddings import ModelRegistry

    index_the_corpus()
    # Without the saved vectors from here on, because a new document has to be embedded
    ModelRegistry._embeddings = ModelRegistry._embeddings._model
    import main

    uvicorn.run(main.app, host="127.0.0.1", port=PORT, log_level="error")


async def send_all(times, call) -> list:
    """Starts every request at its planned time and never waits for an earlier one."""
    start = time.perf_counter()

    async def one(number: int, planned: float) -> Reply:
        await asyncio.sleep(max(0.0, planned - (time.perf_counter() - start)))
        sent = time.perf_counter() - start
        try:
            ok = await call(number)
        except Exception:
            ok = False
        return Reply(planned, sent, time.perf_counter() - start, ok)

    return await asyncio.gather(*(one(number, planned) for number, planned in enumerate(times)))


async def measure() -> dict:
    import httpx

    from app.security.zero_trust import zero_trust_auth

    questions = [q.question for q in load_questions("dev")][:QUESTIONS]
    long_document = "\n\n".join(doc.text for doc in load_corpus()[:2])[:400_000].replace("the", "teh")  # not in the corpus

    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=60) as client:

        async def find(number: int) -> dict:
            body = {"query": questions[number % QUESTIONS], "top_k": 5}
            return (await client.post("/retrieve", json=body)).raise_for_status().json()

        async def search(number: int) -> bool:
            return [chunk["chunk_id"] for chunk in (await find(number))["results"]] == alone[number % QUESTIONS]

        async def search_while_adding(number: int) -> bool:  # new words change the ranking a little, so no comparison
            return bool(await find(number))

        async def health(_: int) -> bool:
            return (await client.get("/health")).status_code == 200

        for _ in range(240):
            try:
                await health(0)
                break
            except httpx.TransportError:
                await asyncio.sleep(1)
        passages = (await find(0))["retrieval_funnel"]["total_corpus_chunks"]
        alone = [[chunk["chunk_id"] for chunk in (await find(number))["results"]] for number in range(QUESTIONS)]
        rates = []
        for rate in RATES:
            replies = await send_all(arrivals(rate, SECONDS, seed=int(rate * 10)), search)
            rates.append({"rate": rate, **summarize(replies, SECONDS, GOAL)})
            print(rates[-1], flush=True)
            if rates[-1]["in_time"] < 0.5:  # more traffic would only be worse
                break

        async def add():
            await asyncio.sleep(3)
            token = zero_trust_auth.issue_token("load-test", roles=["public", "admin"], tenant_id="load-test")
            body = {"title": "Long document", "content": long_document, "access_roles": ["admin"], "tenant_id": "load-test"}
            began = time.perf_counter()
            reply = await client.post("/ingest", json=body, headers={"X-Service-Token": token}, timeout=300)
            print("added", reply.status_code, str(reply.json())[:160], flush=True)
            return time.perf_counter() - began

        length = 30
        added, searches, checks = await asyncio.gather(
            add(),
            send_all(arrivals(1, length, seed=5), search_while_adding),
            send_all(arrivals(2, length, seed=6), health),
        )
    times = [reply.seconds for reply in searches if reply.ok]
    adding = {
        "seconds": added,
        "in_time": summarize(searches, length, GOAL)["in_time"],
        "search_p95": percentile(times, 0.95),
        "search_max": max(times),
        "health_max": max(reply.seconds for reply in checks),
    }
    print(adding, flush=True)
    return {"rates": rates, "adding": adding, "goal": GOAL, "passages": passages, "cores": os.cpu_count()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("measure", help="start an API and measure it").add_argument("name")
    commands.add_parser("report", help="write the report")
    commands.add_parser("serve", help="used by measure")
    commands.add_parser("budget", help="ask the dev questions with different time budgets")
    args = parser.parse_args()
    if args.command == "serve":
        serve()
        return 0
    if args.command == "budget":
        os.environ.setdefault("ZERO_TRUST_JWT_SECRET", os.urandom(32).hex())
        os.environ.update(AGENT_SESSIONS_DB=":memory:", ERASURES_DB=":memory:", ENABLE_GLINER_PII="false", MILVUS_PORT="1")
        measure_budgets()
        return 0
    if args.command == "measure":
        # Both processes need the same signing key, and nobody else needs it
        os.environ.setdefault("ZERO_TRUST_JWT_SECRET", os.urandom(32).hex())
        os.environ.update(AGENT_SESSIONS_DB=":memory:", ERASURES_DB=":memory:", ENABLE_GLINER_PII="false", MILVUS_PORT="1")
        server = subprocess.Popen([sys.executable, __file__, "serve"], cwd=ROOT)
        try:
            result = asyncio.run(measure())
        finally:
            server.terminate()
        SAVED.mkdir(parents=True, exist_ok=True)
        (SAVED / f"{args.name}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    runs = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in SAVED.glob("*.json")}
    order = sorted(runs, key=lambda name: (name != "before", name))
    REPORT.write_text(load_report({name: runs[name] for name in order}), encoding="utf-8", newline="\n")
    print(f"wrote {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
