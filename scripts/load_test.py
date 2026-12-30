"""Finds out how much traffic the search can take. It starts its own API with the evaluation corpus.

  python scripts/load_test.py measure after
  python scripts/load_test.py memory now
  python scripts/load_test.py report
  python scripts/load_test.py budget
  python scripts/load_test.py move --milvus-port 19531

`measure` saves the numbers under a name, `report` compares everything that was saved. No language model is used.
`memory` adds to the saved numbers of that name how much memory each step of the start needs.
`budget` asks the dev questions with different time budgets. It simulates the language model.
`move` changes the embedding model and goes back while questions arrive. It needs a Milvus only for this test, writes
the corpus into collections of its own there and deletes them at the end.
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
    Reply, arrivals, budget_report, budget_row, load_report, memory_steps, parts_of_a_search, percentile, summarize,
)  # fmt: skip
from app.evaluation.move_study import Answer  # noqa: E402

PORT = 8765
RATES, SECONDS, GOAL = (1, 1.5, 2, 2.5, 3, 4, 6, 8, 12, 16), 30, 2.0
QUESTIONS = 20
SAVED = EVALS_DIR / "runs" / "load"
REPORT = EVALS_DIR / "reports" / "load-test.md"
BUDGETS = (2, 5, 15)  # seconds
BUDGET_REPORT = EVALS_DIR / "reports" / "time-budget-dev.md"


MOVE_REPORT = EVALS_DIR / "reports" / "model-move.md"
MOVE_COLLECTION = "load_test_model_move"
MOVE_TO = "BAAI/bge-small-en-v1.5"
PHASE, FAST_SWITCHES = 60, 20  # seconds, switches there and back one after the other


def index_the_corpus(documents: int = 10_000, **environment: str) -> dict:
    import evaluate as ev
    from app.evaluation.experiment import index_corpus

    version = ev.load_version("baseline")
    ev.apply_environment(version)
    os.environ.update(environment)
    ev.use_real_models(EVALS_DIR / ".cache")
    index_corpus(version, load_corpus()[:documents])
    return version


def measure_budgets() -> None:
    version = index_the_corpus()
    from app.agent.graph import execute_rag_pipeline
    from app.agent.nodes import own_words
    from app.evaluation.experiment import _query_input as query_input_for
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.hybrid import retrieval_engine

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
    index_the_corpus()
    import uvicorn

    from app.retrieval.embeddings import ModelRegistry

    # Without the saved vectors from here on, because a new document has to be embedded
    ModelRegistry._embeddings = ModelRegistry._embeddings._model
    import main

    uvicorn.run(main.app, host="127.0.0.1", port=PORT, log_level="error")


def similarities_of(question: str, spaces: dict) -> dict:
    """What each model says about the question and every passage, calculated here and not in Milvus."""
    import numpy as np

    result = {}
    for model, (embedder, vectors) in spaces.items():
        asked = np.asarray(embedder.embed_query(question), dtype=np.float32)
        asked = asked / np.linalg.norm(asked)
        result[model] = {passage: float(vector @ asked / np.linalg.norm(vector)) for passage, vector in vectors.items()}
    return result


async def ask_during_the_move(old: str) -> dict:
    """Everything happens through the API. Returns the answers and when the steps began and ended."""
    import httpx

    from app.security.zero_trust import zero_trust_auth

    questions = [question.question for question in load_questions("dev")][:QUESTIONS]
    answers, switches, marks, start = [], [], {}, time.perf_counter()

    def operator() -> dict:  # a token works for one request
        return {"X-Service-Token": zero_trust_auth.issue_token("load-test", roles=["admin"], tenant_id="default")}

    def now() -> float:
        return time.perf_counter() - start

    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=60) as client:

        async def ask(question: str, planned: float) -> Answer:
            began = now()
            try:
                reply = await client.post("/retrieve", json={"query": question, "top_k": 5})
                results = reply.raise_for_status().json()["results"]
            except Exception as error:
                print("no answer:", type(error).__name__, str(error)[:200], flush=True)
                results = []
            scores = {one["chunk_id"]: one["dense_score"] for one in results if one["dense_score"] is not None}
            return Answer(question, planned, began, now(), scores, tuple(one["chunk_id"] for one in results))

        async def step(name: str, **more) -> dict:
            reply = await client.post("/ops/embedding-move", json={"step": name, **more}, headers=operator())
            if reply.status_code != 200:
                raise SystemExit(f"The step {name} failed: {reply.text[:300]}")
            return reply.json()

        async def state() -> dict:
            return (await client.get("/ops/embedding-move", headers=operator())).raise_for_status().json()

        async def switch() -> None:
            began = now()
            model = (await step("switch"))["in_use"]
            switches.append((began, now(), model))

        async def traffic(stop: asyncio.Event) -> None:
            running = set()
            for number, planned in enumerate(arrivals(1, 7200, seed=48)):
                try:
                    await asyncio.wait_for(stop.wait(), max(0.0, planned - now()))
                    break
                except asyncio.TimeoutError:
                    running.add(asyncio.create_task(ask(questions[number % QUESTIONS], planned)))
            answers.extend(await asyncio.gather(*running))

        for _ in range(60):
            try:
                await client.get("/health")
                break
            except httpx.TransportError:
                await asyncio.sleep(1)
        for question in questions:  # loads what is only loaded once
            await ask(question, now())
        stop = asyncio.Event()
        start = time.perf_counter()
        asking = asyncio.create_task(traffic(stop))
        await asyncio.sleep(PHASE)
        marks["begin"] = now()
        await step("begin", model=MOVE_TO)
        marks["begun"] = now()
        while (seen := await state())["missing"]:
            print(f"{now():.0f} s: {seen['missing']} of {seen['passages']} missing {seen['error']}", flush=True)
            await asyncio.sleep(10)
        marks["ready"] = now()
        await switch()
        await asyncio.sleep(PHASE)
        marks["back"] = now()
        await switch()
        await asyncio.sleep(PHASE)
        marks["fast"] = now()
        for _ in range(FAST_SWITCHES):
            await switch()
            await asyncio.sleep(1.5)
        marks["stop"] = now()
        stop.set()
        await asking
        error = (await state())["error"]
    return {"answers": answers, "switches": switches, "marks": marks, "questions": questions, "error": error}


def measure_move(port: str, documents: int) -> None:
    """The API runs in a thread of this process, so that its vectors can be read afterwards."""
    import threading

    index_the_corpus(documents, MILVUS_PORT=port, MILVUS_COLLECTION=MOVE_COLLECTION)
    import uvicorn

    import main
    from app.evaluation.move_study import could_use, made_by, move_report, row, MIXED
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.hybrid import model_move, retrieval_engine

    old = ModelRegistry.embedding_model()
    if not retrieval_engine.stats()["total_chunks"] or not retrieval_engine._stored.loaded:
        raise SystemExit(f"There is no Milvus at port {port}.")
    version = retrieval_engine._stored._client().get_server_version()
    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=PORT, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    try:
        run = asyncio.run(ask_during_the_move(old))
        engine, marks, switches = retrieval_engine, run["marks"], run["switches"]
        spaces = {
            ModelRegistry.embedding_model(): (engine._embedder, engine._dense_vectors),
            engine.other.model: (engine.other.embedder, engine.other.vectors),
        }
        similar = {question: similarities_of(question, spaces) for question in run["questions"]}
        alone = {question: {} for question in run["questions"]}
        for _ in range(2):
            for question in alone:
                alone[question][ModelRegistry.embedding_model()] = passages(question)[0]
            model_move.switch()
        right, engine._embedder = engine._embedder, engine.other.embedder  # a mix on purpose, only in this process
        mixes = [(question, *passages(question)) for question in run["questions"]]
        engine._embedder = right
        by_similarity = [made_by(scores, similar[question]) == MIXED for question, _, scores in mixes]
        by_passages = [found not in alone[question].values() for question, found, _ in mixes]
        model_move.finish()
    finally:
        server.should_exit = True
        delete_the_collections(port)
    phases = (
        ("Before the move", 0, "begin"), ("While the new vectors are made", "begin", "ready"),
        ("After the switch", "ready", "back"), ("After the way back", "back", "fast"),
        (f"{FAST_SWITCHES} switches, one after the other", "fast", "stop"),
    )  # fmt: skip
    times = {0: 0.0, **marks}
    result = {
        "old": old, "new": MOVE_TO, "milvus": version, "passages": engine.stats()["total_chunks"], "cores": os.cpu_count(), "rate": 1,
        "goal": GOAL, "questions": len(run["questions"]), "error": run["error"],
        "rows": [
            row(name, run["answers"], times[begin], times[end], similar, alone, switches, old, GOAL) for name, begin, end in phases
        ],
        "making_s": marks["ready"] - marks["begun"], "begin_s": marks["begun"] - marks["begin"],
        "switches_s": [ended - began for began, ended, _ in switches],
        "during_a_switch": sum(len(could_use(one.started, one.finished, switches, old)) > 1 for one in run["answers"]),
        "same_passages": sum(set(both[old]) == set(both[MOVE_TO]) for both in alone.values()),
        "control": {
            "noticed": sum(map(max, by_similarity, by_passages)), "by_similarity": sum(by_similarity), "of": len(mixes),
        },
    }  # fmt: skip
    print(json.dumps(result, indent=1), flush=True)
    if documents < len(load_corpus()):
        print(move_report(result))  # a trial changes no report
        return
    MOVE_REPORT.write_text(move_report(result), encoding="utf-8", newline="\n")
    print(f"wrote {MOVE_REPORT.relative_to(ROOT)}")


def passages(question: str) -> tuple:
    """The passages in their order, and the similarity of those that the vector search found."""
    from app.retrieval.hybrid import retrieval_engine

    found = retrieval_engine.retrieve(queries=[question], top_k=5, promote_parents=True, user_roles=["public"])
    scores = {one.chunk_id: one.dense_score for one in found if one.dense_score is not None}
    return tuple(one.chunk_id for one in found), scores


def delete_the_collections(port: str) -> None:
    from pymilvus import MilvusClient

    client = MilvusClient(uri=f"http://127.0.0.1:{port}")
    for name in client.list_collections():
        if name == MOVE_COLLECTION or name.startswith(f"{MOVE_COLLECTION}__"):
            client.drop_collection(name)
            print(f"deleted {name}", flush=True)
    client.drop_alias(f"{MOVE_COLLECTION}__in_use")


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
        alone, searches_alone = [], []
        for number in range(QUESTIONS):
            began = time.perf_counter()
            found = await find(number)
            searches_alone.append({**found["retrieval_funnel"]["substage_latencies_ms"], "total_ms": (time.perf_counter() - began) * 1000})
            alone.append([chunk["chunk_id"] for chunk in found["results"]])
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
    return {
        "rates": rates, "adding": adding, "goal": GOAL, "passages": passages, "cores": os.cpu_count(),
        "parts": parts_of_a_search(searches_alone), "alone": len(searches_alone),
    }  # fmt: skip


def private_megabytes() -> float:
    """The memory that only this process uses. Files that several processes can share do not count."""
    import gc

    gc.collect()
    if sys.platform != "win32":
        with open("/proc/self/smaps_rollup") as lines:
            return sum(int(line.split()[1]) for line in lines if line.startswith("Private_")) / 1024
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage", "PrivateUsage",
            )
        ]  # fmt: skip

    counters = Counters(cb=ctypes.sizeof(Counters))
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    read = ctypes.windll.psapi.GetProcessMemoryInfo
    read.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not read(process(), ctypes.byref(counters), counters.cb):
        raise SystemExit("Windows does not say how much memory this process uses.")
    return counters.PrivateUsage / 1024 / 1024


def measure_memory() -> dict:
    """The same start as an API process, one step after the other."""
    import evaluate as ev

    seen = []

    def step(name: str) -> None:
        seen.append((name, private_megabytes()))
        print(name, round(seen[-1][1]), "MB", flush=True)

    version = ev.load_version("baseline")
    ev.apply_environment(version)
    import main  # noqa: F401
    from app.config import settings
    from app.evaluation.experiment import CachedEmbeddings, index_corpus
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.hybrid import retrieval_engine

    step("Python and the app")
    model = ModelRegistry.get_embeddings()
    model.embed_query("warm up")
    step("Search model")
    ModelRegistry.get_reranker().predict([("warm up", "warm up")])
    step("Reranker")
    ModelRegistry._embeddings = CachedEmbeddings(model, settings.embedding_model, EVALS_DIR / ".cache" / "embeddings.sqlite")
    index_corpus(version, load_corpus())
    ModelRegistry._embeddings = model
    step("Passages, vectors, keyword search and entity graph")
    for question in load_questions("dev")[:QUESTIONS]:
        retrieval_engine.retrieve(queries=[question.question], top_k=5, user_roles=["public"])
    step(f"The first {QUESTIONS} searches")
    return memory_steps(seen)


def save(name: str, result: dict) -> None:
    """Adds to what was saved under this name, so that time and memory can be measured one after the other."""
    SAVED.mkdir(parents=True, exist_ok=True)
    path = SAVED / f"{name}.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps({**known, **result}, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("measure", help="start an API and measure it").add_argument("name")
    commands.add_parser("memory", help="measure the memory of one API process").add_argument("name")
    commands.add_parser("report", help="write the report")
    commands.add_parser("serve", help="used by measure")
    commands.add_parser("budget", help="ask the dev questions with different time budgets")
    move = commands.add_parser("move", help="change the embedding model while questions arrive")
    move.add_argument("--milvus-port", required=True, help="a Milvus on this computer that is only used for this test")
    move.add_argument("--documents", type=int, default=10_000, help="fewer documents, for a short trial without a report")
    args = parser.parse_args()
    if args.command == "serve":
        serve()
        return 0
    if args.command == "move":
        os.environ.setdefault("ZERO_TRUST_JWT_SECRET", os.urandom(32).hex())
        measure_move(args.milvus_port, args.documents)
        return 0
    if args.command == "budget":
        os.environ.setdefault("ZERO_TRUST_JWT_SECRET", os.urandom(32).hex())
        os.environ.update(AGENT_SESSIONS_DB=":memory:", ERASURES_DB=":memory:", ENABLE_GLINER_PII="false", MILVUS_PORT="1")
        measure_budgets()
        return 0
    if args.command == "memory":
        os.environ.setdefault("ZERO_TRUST_JWT_SECRET", os.urandom(32).hex())
        os.environ.update(AGENT_SESSIONS_DB=":memory:", ERASURES_DB=":memory:", ENABLE_GLINER_PII="false", MILVUS_PORT="1")
        save(args.name, {"memory": measure_memory()})
    if args.command == "measure":
        # Both processes need the same signing key, and nobody else needs it
        os.environ.setdefault("ZERO_TRUST_JWT_SECRET", os.urandom(32).hex())
        os.environ.update(AGENT_SESSIONS_DB=":memory:", ERASURES_DB=":memory:", ENABLE_GLINER_PII="false", MILVUS_PORT="1")
        server = subprocess.Popen([sys.executable, __file__, "serve"], cwd=ROOT)
        try:
            result = asyncio.run(measure())
        finally:
            server.terminate()
        save(args.name, result)
    runs = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in SAVED.glob("*.json")}
    runs = {name: run for name, run in runs.items() if "rates" in run}  # the memory can be measured before the speed
    order = sorted(runs, key=lambda name: (name != "before", name))
    REPORT.write_text(load_report({name: runs[name] for name in order}), encoding="utf-8", newline="\n")
    print(f"wrote {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
