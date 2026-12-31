"""Compares the search in the memory of one process with the one that asks only Milvus (specification 003, step 4).

  python scripts/shared_study.py compare --port 19630     the results, the rights and the time (about 2 minutes)
  python scripts/shared_study.py memory --port 19630      the memory of one process, once for each way
  python scripts/shared_study.py report

It needs a Milvus only for this test: it writes collections of its own there, and `memory` deletes them at the end.
"""

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "scripts")]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.evaluation.dataset import EVALS_DIR, load_questions  # noqa: E402
from app.evaluation.milvus_study import BEST, CALLERS, random_rights, readable  # noqa: E402
from app.evaluation.shared_study import INACCURACY, NO_GRAPH, SHARED, TODAY, WAYS, lists_alike, shared_report  # noqa: E402

SAVED = EVALS_DIR / "runs" / "shared" / "search.json"
REPORT = EVALS_DIR / "reports" / "shared-search-dev.md"
CORPUS, RIGHTS, FACTS = (f"shared_study_{name}" for name in ("corpus", "rights", "facts"))
TITLES = {"dev": "The `dev` questions", "latest": "The questions about the newest edition"}
ASKED, SEED, SEARCHES = 300, 7, 20


def log(message: str) -> None:
    print(message, flush=True)


def save(**found) -> None:
    SAVED.parent.mkdir(parents=True, exist_ok=True)
    known = json.loads(SAVED.read_text(encoding="utf-8")) if SAVED.exists() else {}
    SAVED.write_text(json.dumps({**known, **found}, indent=1) + "\n", encoding="utf-8", newline="\n")


class Study:
    def __init__(self, port: str):
        import load_test
        from pymilvus import MilvusClient

        self.uri = f"http://127.0.0.1:{port}"
        self.client = MilvusClient(uri=self.uri, timeout=60)
        self.drop_all()
        self.version = load_test.index_the_corpus(MILVUS_PORT=port, MILVUS_COLLECTION=CORPUS)
        from search_study import RememberingReranker

        from app.retrieval.embeddings import ModelRegistry
        from app.retrieval.hybrid import retrieval_engine
        from app.retrieval.shared import SharedRetrievalEngine

        ModelRegistry._reranker = RememberingReranker(ModelRegistry.get_reranker())
        self.memory, self.shared = retrieval_engine, SharedRetrievalEngine()
        numbers = [engine.stats()["total_chunks"] for engine in (self.memory, self.shared)]
        if numbers[0] != numbers[1] or not numbers[0]:
            raise SystemExit(f"{numbers[0]} passages are in the memory and {numbers[1]} in Milvus.")
        self.passages = numbers[0]

    def drop_all(self) -> None:
        for name in self.client.list_collections():
            if name.startswith("shared_study_"):
                self.client.drop_collection(name)

    def words(self) -> dict:
        """Only the keyword search, for the questions of all sets."""
        from app.retrieval.reranker import tokenize_content_words

        questions = [question for split in ("dev", "tools", "latest") for question in load_questions(split)]
        limit, same, as_good, largest = 10, 0, 0, 0.0
        for question in questions:
            asked = [tokenize_content_words(question.question)]
            views = [engine._view("default", question.user_roles, None) for engine in (self.memory, self.shared)]
            [mine], [found] = [view.with_words(asked) for view in views]
            exact, found = dict(mine), dict(found[:limit])
            same += found.keys() == {name for name, _ in mine[:limit]}
            as_good += lists_alike(exact, found, limit)
            largest = max([largest] + [abs(score - exact.get(name, 0.0)) / max(exact.get(name, 0.0), 1e-9) for name, score in found.items()])
        return {"questions": len(questions), "limit": limit, "same": same, "as_good": as_good, "largest": largest}

    def searches(self) -> tuple:
        from app.agent.graph import _build_initial_state
        from app.agent.nodes import analyze_and_expand_query
        from app.evaluation import experiment
        from app.evaluation.scoring import score_retrieval
        from app.retrieval.explain import SearchWatch

        ways = {TODAY: (self.memory, "hybrid_graph_rerank"), NO_GRAPH: (self.memory, "hybrid_rerank"), SHARED: (self.shared, "hybrid_graph_rerank")}
        sets, stages = {}, {way: [] for way in WAYS}
        for split, title in TITLES.items():
            questions = [question for question in load_questions(split) if question.expected == "answer" and question.evidence]
            scores = {way: [] for way in WAYS}
            for question in questions:
                state = _build_initial_state(experiment._query_input(self.version, question))
                state.update(analyze_and_expand_query(state))
                for way, (engine, mode) in ways.items():
                    watch = SearchWatch()
                    found = engine.retrieve(
                        state["expanded_queries"], top_k=experiment.TOP_K, mode=mode, user_roles=question.user_roles, watch=watch,
                        dense_weight=state["dense_weight"], sparse_weight=state["sparse_weight"],
                    )  # fmt: skip
                    funnel = engine.get_last_funnel()
                    if funnel["dense_search_in"] != "milvus":
                        raise SystemExit(f"The search ran in {funnel['dense_search_in']}, so the comparison would mean nothing.")
                    end = score_retrieval(question, [chunk.parent_content for chunk in found], 1, experiment.TOP_K)
                    pool = score_retrieval(question, [chunk.parent_content for chunk in watch.pool], 1, len(watch.pool))
                    read = score_retrieval(question, [c.parent_content for c in found if c.is_relevant], 1, experiment.TOP_K)
                    scores[way].append([end["evidence_recall"], end["mrr"], pool["evidence_recall"], read["evidence_recall"]])
                    stages[way].append(funnel["substage_latencies_ms"])
            sets[split] = {"title": title, "scores": scores, "groups": {question.id: question.group for question in questions}}
        return sets, {way: self.times(way, ways[way][0], stages[way]) for way in WAYS}

    def times(self, way: str, engine, stages: list) -> dict:
        """The stage "dense" also holds the search model, which is the same for all. So the first searches run again."""
        from app.config import settings
        from app.retrieval.embeddings import ModelRegistry
        from app.retrieval.reranker import tokenize_content_words

        dense, words, rest = [], [], []
        for question in load_questions("dev"):
            vector = ModelRegistry.get_embeddings().embed_query(question.question)
            began = time.perf_counter()
            view = engine._view("default", question.user_roles, None)
            opened = time.perf_counter()
            [ranking], _ = view.similar([vector])
            first = time.perf_counter()
            view.with_words([tokenize_content_words(question.question)])
            second = time.perf_counter()
            view.gone([name for name, _ in ranking[: settings.retrieval_top_k_dense]])
            ended = time.perf_counter()
            for part, seconds in ((dense, first - opened), (words, second - first), (rest, opened - began + ended - second)):
                part.append(1000 * seconds)
        graph = median(stage["entity_graph_ms"] for stage in stages)
        return {"dense": median(dense), "words": median(words), "graph": graph if way == TODAY else 0.0, "rest": median(rest)}

    def graph_reads(self) -> dict:
        """How many passages the graph looks at for a question: those with a name of the question, and then all that share
        any name with one of these."""
        import re

        from app.retrieval.entity_graph import extract_entities

        graph, reads = self.memory._graph, []
        for question in load_questions("dev"):
            allowed = set(self.memory._authorized_chunk_ids("default", question.user_roles)[0])
            names = {*extract_entities(question.question), *re.findall(r"[a-z0-9_.-]{3,}", question.question.lower())}
            first = {name for one in names for name in graph._entity_to_chunks.get(one, ())} & allowed
            neighbors = {name for passage in first for name in graph._chunk_to_entities[passage]}
            reads.append(len({name for one in neighbors for name in graph._entity_to_chunks[one]} & allowed))
        return {"median": median(reads), "most": max(reads)}

    def store(self, collection: str):
        from app.retrieval.shared import SharedStore

        store = SharedStore(":memory:")
        store.collection, store._loaded = collection, True
        return store

    def rights(self) -> dict:
        """The keywords with random rights: does the filter work before the ranking, for every kind of caller?"""
        from app.retrieval.milvus_copy import clean_roles
        from app.retrieval.reranker import tokenize_content_words
        from app.retrieval.shared import readable_by

        engine, names = self.memory, list(self.memory._index.order)
        rights = random_rights(len(names), SEED)
        store = self.store(RIGHTS)
        store.store(
            [
                (engine._chunks_by_id[name].model_copy(update={"tenant_id": tenant, "access_roles": list(roles)}), engine._dense_vectors[name].tolist())
                for name, (tenant, roles) in zip(names, rights)
            ]
        )  # fmt: skip
        dice, questions, shares, forbidden = random.Random(SEED), load_questions("dev"), [], 0
        for _ in range(ASKED):
            tenant, roles = dice.choice(CALLERS)
            words = tokenize_content_words(dice.choice(questions).question)
            scores = engine._index.bm25.get_scores(words)
            allowed = {names[row]: scores[row] for row in readable(rights, tenant, roles) if scores[row] > 0}
            [hits] = store.with_words([words], readable_by(tenant, clean_roles(roles)), BEST)
            forbidden += sum(rights[engine._index.rows[hit["id"]]][0] != tenant for hit in hits)
            forbidden += sum(hit["id"] not in allowed for hit in hits)
            wanted = sorted(allowed.values(), reverse=True)[:BEST]
            if wanted:
                shares.append(sum(allowed.get(hit["id"], 0.0) >= wanted[-1] * (1 - INACCURACY) for hit in hits) / len(wanted))
        return {"callers": ASKED, "forbidden": forbidden, "share": sum(shares) / len(shares), "worst": min(shares)}

    def facts(self) -> dict:
        """Which passages count for how rare a word is? The score of one passage shows it."""
        from app.models import ChunkRecord
        from app.retrieval.shared import readable_by

        store, names = self.store(FACTS), {"parent_id": "p", "title": "t", "source": "s", "section": "x", "chunk_index": 0, "token_estimate": 2}

        def passage(number: int, tenant: str) -> tuple:
            texts = {"content": "penguin report", "parent_content": "penguin report"}
            return ChunkRecord(chunk_id=f"{tenant}{number}", doc_id=tenant, tenant_id=tenant, access_roles=["public"], **texts, **names), [1.0, 0.0]

        def score() -> float:
            [[hit]] = store.with_words([["penguin"]], readable_by("own", ["public"]), 5)
            return hit["score"]

        store.store([passage(0, "own")])
        alone = score()
        store.store([passage(number, "foreign") for number in range(50)])
        with_others = score()
        if store.erase("foreign") != "erased":
            raise SystemExit("Milvus did not erase the document.")
        return {"forbidden_count": with_others != alone, "erased_count": score() != alone}

    def while_writing(self) -> dict:
        """Another program stores documents, and this one searches with both kinds of reads in turn."""
        from pymilvus import MilvusClient

        from app.retrieval.embeddings import ModelRegistry
        from app.retrieval.milvus_copy import METRIC, SEARCHED_GROUPS

        store, stop, name = self.store(RIGHTS), threading.Event(), self.memory._index.order[0]
        chunk, vector = self.memory._chunks_by_id[name], self.memory._dense_vectors[name].tolist()
        rows = [store._row(chunk.model_copy(update={"chunk_id": f"new_{number}"}), vector) for number in range(50)]
        other = MilvusClient(uri=self.uri, dedicated=True)

        def write() -> None:
            number = 0
            while not stop.is_set():
                other.upsert(RIGHTS, data=[rows[number % len(rows)]])
                number += 1

        writer = threading.Thread(target=write)
        writer.start()
        times = {"Session": [], "Strong": []}
        try:
            time.sleep(1)
            for question in load_questions("dev")[:40]:
                asked = ModelRegistry.get_embeddings().embed_query(question.question)
                for kind, seen in times.items():
                    began = time.perf_counter()
                    self.client.search(
                        RIGHTS, data=[asked], anns_field="vector", limit=30, consistency_level=kind,
                        search_params={"metric_type": METRIC, "params": {"nprobe": SEARCHED_GROUPS}},
                    )  # fmt: skip
                    seen.append(1000 * (time.perf_counter() - began))
        finally:
            stop.set()
            writer.join()
        return {kind: median(seen) for kind, seen in times.items()}


def compare(port: str) -> None:
    study = Study(port)
    log(f"{study.passages} passages stored")
    words = study.words()
    log(f"keywords {words}")
    sets, times = study.searches()
    log(f"times {times}")
    graph_reads = study.graph_reads()
    log(f"graph reads {graph_reads}")
    rights = study.rights()
    log(f"rights {rights}")
    facts = study.facts()
    log(f"facts {facts}")
    while_writing = study.while_writing()
    log(f"while writing {while_writing}")
    save(
        version=study.client.get_server_version(), passages=study.passages, sets=sets, times=times, words=words, rights=rights, facts=facts,
        while_writing=while_writing, graph_reads=graph_reads,
    )  # fmt: skip


def one_process(way: str, port: str) -> None:
    """The same start as an API process, one step after the other. `compare` has stored the passages in Milvus."""
    import evaluate as ev
    import load_test

    ev.apply_environment(ev.load_version("baseline"))
    os.environ.update(MILVUS_PORT=port, MILVUS_COLLECTION=CORPUS, PASSAGES_IN=way)
    import main as api  # noqa: F401
    from pymilvus import MilvusClient

    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.hybrid import retrieval_engine

    MilvusClient(uri=f"http://127.0.0.1:{port}").list_collections()  # both ways need the client
    ModelRegistry.get_embeddings().embed_query("warm up")
    ModelRegistry.get_reranker().predict([("warm up", "warm up")])
    seen = [load_test.private_megabytes()]
    if not retrieval_engine.list_documents():  # it also loads the passages, if this process has to hold them
        raise SystemExit("Milvus holds no passages. Run `compare` first.")
    seen.append(load_test.private_megabytes())
    for question in load_questions("dev")[:SEARCHES]:
        retrieval_engine.retrieve(queries=[question.question], top_k=5, user_roles=["public"])
    seen.append(load_test.private_megabytes())
    print("MEMORY " + json.dumps({"start": seen[0], "passages": seen[1] - seen[0], "searches": seen[2] - seen[1], "together": seen[2]}))


def memory(port: str) -> None:
    found = {"searches": SEARCHES}
    for way in ("memory", "milvus"):
        run = subprocess.run([sys.executable, __file__, "one-process", "--way", way, "--port", port], capture_output=True, text=True)
        lines = [line for line in run.stdout.splitlines() if line.startswith("MEMORY ")]
        if not lines:
            raise SystemExit(run.stderr[-2000:])
        found[way] = json.loads(lines[0][7:])
        log(f"{way} {found[way]}")
    save(memory=found)
    from pymilvus import MilvusClient

    client = MilvusClient(uri=f"http://127.0.0.1:{port}", timeout=60)
    for name in client.list_collections():
        if name.startswith("shared_study_"):
            client.drop_collection(name)


def report() -> None:
    run = json.loads(SAVED.read_text(encoding="utf-8"))
    text = shared_report(run, f"a {platform.system()} laptop with {os.cpu_count()} processor threads")
    REPORT.write_text(text, encoding="utf-8", newline="\n")
    log(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("compare", "memory", "one-process", "report"))
    parser.add_argument("--port")
    parser.add_argument("--way", choices=("memory", "milvus"))
    args = parser.parse_args()
    if args.step == "report":
        return report()
    if not args.port:
        parser.error("this step needs --port")
    if args.step == "one-process":
        return one_process(args.way, args.port)
    {"compare": compare, "memory": memory}[args.step](args.port)


if __name__ == "__main__":
    main()
