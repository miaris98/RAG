"""Finds out how much traffic the search can take. It starts its own API with the evaluation corpus.

  python scripts/load_test.py measure after
  python scripts/load_test.py report

`measure` saves the numbers under a name, `report` compares everything that was saved. No language model is used.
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
from app.evaluation.load import Reply, arrivals, load_report, percentile, summarize  # noqa: E402

PORT = 8765
RATES, SECONDS, GOAL = (1, 1.5, 2, 2.5, 3), 30, 2.0
QUESTIONS = 20
SAVED = EVALS_DIR / "runs" / "load"
REPORT = EVALS_DIR / "reports" / "load-test.md"


def serve() -> None:
    import uvicorn

    import evaluate as ev
    from app.evaluation.experiment import index_corpus
    from app.retrieval.embeddings import ModelRegistry

    version = ev.load_version("baseline")
    ev.apply_environment(version)
    ev.use_real_models(EVALS_DIR / ".cache")
    index_corpus(version, load_corpus())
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
    args = parser.parse_args()
    if args.command == "serve":
        serve()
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
