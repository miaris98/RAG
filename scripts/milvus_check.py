"""Checks a Milvus version before the app uses it, above all for the faults that Milvus 2.3 had.

  python scripts/milvus_check.py fill v3.0.8 --port 19630 --project ragtest-new
  (restart the Milvus container)
  python scripts/milvus_check.py restarted v3.0.8 --port 19630 --project ragtest-new
  (start it again without the setting for new passages in docker-compose.yml)
  python scripts/milvus_check.py unset v3.0.8 --port 19630 --project ragtest-new
  python scripts/milvus_check.py report

The passages now have fields for the keyword search, so a server before 2.5 can only be checked
with a commit from before December 31, 2026.

It needs a Milvus only for this test: it writes collections of its own there and deletes them at the end. `--project` is
the name of the Compose project, to read the memory of its containers.
"""

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "scripts")]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.evaluation.dataset import EVALS_DIR, load_questions  # noqa: E402
from app.evaluation.milvus_study import (  # noqa: E402
    BEST, CALLERS, milvus_report, random_rights, readable, share_found, similarities,
)  # fmt: skip

SAVED = EVALS_DIR / "runs" / "milvus"
REPORT = EVALS_DIR / "reports" / "milvus-versions.md"
CORPUS, RIGHTS, USUAL, COSINE = (f"milvus_check_{name}" for name in ("corpus", "rights", "usual_index", "cosine"))
ASKED, SEED = 300, 7
WAIT_S = 150  # so long the index may take. A check that ran before it was in use once hid a serious fault


def log(message: str) -> None:
    print(message, flush=True)


def memory_of(project: str) -> dict:
    """What the containers use now, without the files that the system keeps in memory."""
    names = subprocess.run(
        ["docker", "ps", "--filter", f"label=com.docker.compose.project={project}", "--format", "{{.Names}}"],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    lines = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.MemUsage}}", *names], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    units = {"GiB": 1024, "MiB": 1, "KiB": 1 / 1024}
    used = {}
    for line in lines:
        name, amount = line.split()[:2]
        used[name.split("-")[-2]] = round(float(amount[:-3]) * units[amount[-3:]], 1)
    return used


class Check:
    def __init__(self, port: str, project: str, fill: bool):
        import evaluate as ev
        import load_test

        self.project = project
        environment = {"MILVUS_PORT": port, "MILVUS_COLLECTION": CORPUS}
        if fill:
            from pymilvus import MilvusClient

            self.client = MilvusClient(uri=f"http://127.0.0.1:{port}", timeout=60)
            self.drop_all()  # an earlier run may have stopped in the middle
            load_test.index_the_corpus(**environment)
        else:
            ev.apply_environment(ev.load_version("baseline"))
            os.environ.update(environment)
            ev.use_real_models(EVALS_DIR / ".cache")
        from pymilvus import MilvusClient

        from app.retrieval.embeddings import ModelRegistry
        from app.retrieval.hybrid import retrieval_engine
        from app.retrieval.milvus_copy import MilvusCopy

        self.client = MilvusClient(uri=f"http://127.0.0.1:{port}", timeout=60)
        self.engine, self.embed = retrieval_engine, ModelRegistry.get_embeddings().embed_query
        self.copy = MilvusCopy(":memory:")
        self.copy.collection, self.copy._loaded = RIGHTS, True

    def load(self) -> float:
        began = time.perf_counter()
        self.engine.list_documents()
        seconds = time.perf_counter() - began
        if not self.engine._stored.loaded or not self.engine._stored.connected:
            raise SystemExit("Milvus did not answer.")
        return seconds

    def prepare(self) -> None:
        """The exact answers need the vectors and the rights. Both come from the corpus, in an order that never changes."""
        self.names = sorted(self.engine._chunks_by_id)
        self.rights = random_rights(len(self.names), SEED)
        index = self.engine._index
        self.vectors = index.vectors[[index.rows[name] for name in self.names]]
        self.questions = load_questions("dev")
        self.asked = [self.embed(question.question) for question in self.questions]

    def chunks_with_rights(self) -> list:
        """The same passages, but each belongs to a random company and needs random roles."""
        return [
            (self.engine._chunks_by_id[name].model_copy(update={"tenant_id": tenant, "access_roles": list(roles)}), vector.tolist())
            for name, (tenant, roles), vector in zip(self.names, self.rights, self.vectors)
        ]

    def look(self, collection: str = RIGHTS, search: dict = None) -> dict:
        """Random callers ask Milvus once, in the same way as the app."""
        from app.retrieval.milvus_copy import METRIC, SEARCHED_GROUPS

        dice, shares, few, times, forbidden = random.Random(SEED), [], [], [], 0
        search = search or {"metric_type": METRIC, "params": {"nprobe": SEARCHED_GROUPS}}
        for _ in range(ASKED):
            tenant, roles = dice.choice(CALLERS)
            asked = dice.choice(self.asked)
            rows = readable(self.rights, tenant, roles)
            if not rows:
                continue
            may_read = sorted({",".join(self.rights[row][1]) for row in rows})
            began = time.perf_counter()
            [hits] = self.client.search(
                collection, data=[asked], anns_field="vector", limit=BEST, search_params=search, consistency_level="Strong",
                filter=f"tenant_id == {json.dumps(tenant)} and access_roles in {json.dumps(may_read)}",
            )  # fmt: skip
            times.append(1000 * (time.perf_counter() - began))
            found, similar = [hit["id"] for hit in hits], similarities(asked, self.vectors, self.names, rows)
            forbidden += len(set(found) - similar.keys())
            shares.append(share_found(found, similar))
            if len(rows) < 100:
                few.append(shares[-1])
        return {"all": mean(shares), "few": mean(few), "worst": min(shares), "forbidden": forbidden, "ms": median(times)}

    def as_good_as_memory(self) -> int:
        """For how many questions the first list, before the reranker, holds the most similar passages."""
        engine, good = self.engine, 0
        rows = {name: row for row, name in enumerate(self.names)}
        for question, asked in zip(self.questions, self.asked):
            allowed = engine._authorized_chunk_ids("default", question.user_roles)[0]
            [found], where = engine._dense_rankings(engine._index, [asked], allowed, "default", engine._stored)
            if where != "milvus":
                raise SystemExit(f"The search ran in {where}, so the comparison would mean nothing.")
            similar = similarities(asked, self.vectors, self.names, [rows[name] for name in allowed])
            good += share_found([name for name, _ in found], similar, best=len(found)) == 1.0
        return good

    def same_as_memory(self) -> int:
        """The whole search with Milvus, and again without it."""
        stored, same = self.engine._stored, 0
        for question in self.questions:
            found = []
            for use_milvus in (True, False):
                stored._usable = use_milvus
                chunks = self.engine.retrieve([question.question], top_k=5, user_roles=question.user_roles)
                where = self.engine.get_last_funnel().get("dense_search_in")
                if where != ("milvus" if use_milvus else "memory"):
                    raise SystemExit(f"The search ran in {where}, so the comparison would mean nothing.")
                found.append([chunk.chunk_id for chunk in chunks])
            same += found[0] == found[1]
        stored._usable = True
        return same

    def wait_for_the_index(self, collections: list) -> None:
        for name in collections:
            self.client.flush(name)
        end = time.monotonic() + WAIT_S
        for name in collections:
            [index] = self.client.list_indexes(name)
            while True:
                facts = self.client.describe_index(name, index)
                if int(facts.get("pending_index_rows", 0)) == 0 and int(facts.get("indexed_rows", 0)) >= len(self.names):
                    break
                if time.monotonic() > end:
                    raise SystemExit(f"The index of {name} is not finished: {facts}")
                time.sleep(2)
        time.sleep(30)  # it is built, but the searches use it a bit later

    def other_collection(self, name: str, index: str, metric: str, params: dict) -> None:
        from pymilvus import DataType

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=256)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self.vectors.shape[1])
        for field in ("tenant_id", "access_roles"):
            schema.add_field(field, DataType.VARCHAR, max_length=1024)
        kind = self.client.prepare_index_params()
        kind.add_index("vector", index_type=index, metric_type=metric, params=params)
        self.client.create_collection(name, schema=schema, index_params=kind)
        rows = [
            {"id": key, "vector": vector.tolist(), "tenant_id": tenant, "access_roles": ",".join(roles)}
            for key, vector, (tenant, roles) in zip(self.names, self.vectors, self.rights)
        ]
        for start in range(0, len(rows), 1000):
            self.client.insert(name, rows[start : start + 1000])

    def old_faults(self) -> dict:
        """Each of them made the app do something in a roundabout way."""
        usual = self.look(USUAL, {"metric_type": "COSINE", "params": {}})
        wanted = {"filter": f"id in {json.dumps(self.names[:20])}", "output_fields": ["id", "vector"], "consistency_level": "Strong"}
        try:
            returned = len(self.client.query(COSINE, **wanted)) == 20
        except Exception as error:
            log(f"COSINE: {error}")
            returned = False
        try:
            self.client.delete(COSINE, filter='tenant_id == "north"')
            left = self.client.query(COSINE, filter="", output_fields=["count(*)"], consistency_level="Strong")[0]["count(*)"]
            deleted = left == sum(tenant != "north" for tenant, _ in self.rights)
        except Exception as error:
            log(f"delete with a filter: {error}")
            deleted = False
        return {"the usual index": usual["all"], "vectors with COSINE": returned, "delete by filter": deleted}

    def drop_all(self) -> None:
        for name in self.client.list_collections():
            if name.startswith("milvus_check_"):
                self.client.drop_collection(name)


def fill(name: str, port: str, project: str) -> None:
    check = Check(port, project, fill=True)
    check.load()
    check.prepare()
    row = {"passages": len(check.names), "questions": len(check.questions), "looks": {}, "memory_mb": {}}
    began = time.perf_counter()
    check.copy.save(check.chunks_with_rights())
    row["stored_s"] = time.perf_counter() - began
    row["looks"]["new"] = check.look()
    log(f"new {row['looks']['new']}")
    row["memory_mb"]["new"] = memory_of(project)
    check.other_collection(USUAL, "AUTOINDEX", "COSINE", {})
    check.other_collection(COSINE, "IVF_FLAT", "COSINE", {"nlist": 1024})
    check.wait_for_the_index([CORPUS, RIGHTS, USUAL, COSINE])
    row["looks"]["settled"] = check.look()
    log(f"settled {row['looks']['settled']}")
    row["old_faults"] = check.old_faults()
    log(f"old faults {row['old_faults']}")
    row["as_good"], row["same"] = check.as_good_as_memory(), check.same_as_memory()
    row["memory_mb"]["settled"] = memory_of(project)
    save(name, row)


def unset(name: str, port: str, project: str) -> None:
    """What happens if somebody forgets the setting, or if it got a new name."""
    row = json.loads((SAVED / f"{name}.json").read_text(encoding="utf-8"))
    check = Check(port, project, fill=True)
    check.load()
    check.prepare()
    check.copy.save(check.chunks_with_rights())
    row["without_our_setting"] = check.look()
    check.drop_all()
    save(name, row)


def restarted(name: str, port: str, project: str) -> None:
    row = json.loads((SAVED / f"{name}.json").read_text(encoding="utf-8"))
    check = Check(port, project, fill=False)  # first, because the app reads its settings when it is imported
    import numpy as np

    from app.data.erasure import erase_document
    from app.ingestion.pipeline import ingestion_pipeline
    from app.models import DocumentInput

    row["loaded_s"] = check.load()
    check.prepare()
    row["came_back"] = len(check.names)
    texts = [check.engine._chunks_by_id[key].content for key in check.names[:200]]
    made = np.asarray(check.engine._embedder.embed_documents(texts), dtype=np.float32)
    made /= np.linalg.norm(made, axis=1, keepdims=True)
    row["vectors_right"] = bool(np.allclose(made, check.vectors[:200], atol=1e-4))
    row["looks"]["restarted"] = check.look()
    row["memory_mb"]["restarted"] = memory_of(project)

    def finds(document: str) -> bool:
        engine = check.engine
        vector, allowed = check.embed("Who feeds the penguins in the archive?"), engine._authorized_chunk_ids("default", ["archive"])[0]
        found = engine._stored.search([vector], "default", ["archive"], set(allowed) or {"nothing"}, 1)
        return bool(found and any(engine._chunks_by_id[key].doc_id == document for key in found[0]))

    document = ingestion_pipeline.ingest(
        DocumentInput(content="Mr. Low feeds the penguins in the archive.", title="Penguins", access_roles=["archive"])
    )["doc_id"]
    row["new_found"] = finds(document)
    erase_document(document)
    rows = check.client.query(CORPUS, filter=f"doc_id == {json.dumps(document)}", output_fields=["id"], consistency_level="Strong")
    row["erased_gone"] = not rows
    check.drop_all()
    save(name, row)


def save(name: str, row: dict) -> None:
    SAVED.mkdir(parents=True, exist_ok=True)
    (SAVED / f"{name}.json").write_text(json.dumps(row, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(json.dumps(row))


def report() -> None:
    rows = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(SAVED.glob("*.json"))}
    text = milvus_report(rows, f"a {platform.system()} laptop with {os.cpu_count()} processor threads, Milvus in Docker")
    REPORT.write_text(text, encoding="utf-8", newline="\n")
    log(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("fill", "restarted", "unset", "report"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("--port")
    parser.add_argument("--project")
    args = parser.parse_args()
    if args.step == "report":
        report()
    elif not (args.name and args.port and args.project):
        parser.error("this step needs a name, --port and --project")
    else:
        {"fill": fill, "restarted": restarted, "unset": unset}[args.step](args.name, args.port, args.project)


if __name__ == "__main__":
    main()
