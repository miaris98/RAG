"""Fine-tuning of the evidence grader and the reranker. Models, data and logs go into the folder FINETUNE_HOME.

  python scripts/finetune.py questions     # a local model writes training questions (Ollama must run)
  python scripts/finetune.py rewrite       # says the questions in everyday words (Ollama must run)
  python scripts/finetune.py search        # finds passages for the questions; may run while questions are written
  python scripts/finetune.py examples      # labels the passages and checks for leaks
  python scripts/finetune.py check         # needs the GPU: does the longest example fit, are the tokens right?
  python scripts/finetune.py grader trial --seed 0
  python scripts/finetune.py pause         # saves a checkpoint and stops; continue with: grader --resume RUN
  python scripts/finetune.py monitor       # serves the state of the newest run for Prometheus

docs/FINE_TUNING.md explains the steps and the two Python environments.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from finetuning.telemetry import Run, home_dir, metrics_text, newest_run  # noqa: E402

MONITOR_PORT = 9109
SINGLES, PAIRS = 600, 450  # questions with one part and with two; only the second kind can be partly answered
CHOSEN = {"train": {"double": 170, "single": 115}, "validation": {"double": 30, "single": 30}}  # whole questions, see balance()


def log(message: str) -> None:
    print(message, flush=True)


def step_command(*command: str) -> int:
    return subprocess.run([sys.executable, __file__, *command]).returncode


def held_out():
    """All evaluation questions and the quotes that prove their answers. Training must not see either."""
    from app.evaluation.dataset import EVALS_DIR, read_question_file

    questions = [q for split in ("dev", "test", "tools") for q in read_question_file(EVALS_DIR / "questions" / f"{split}.jsonl")]
    return [{"id": q.id, "question": q.question} for q in questions], [e.quote for q in questions for e in q.evidence]


def search_models():
    """The real embedding and reranking models of the pipeline, with its settings."""
    from app.evaluation.dataset import EVALS_DIR
    from app.evaluation.experiment import apply_environment, load_version, use_real_models

    version = load_version("baseline")
    apply_environment(version)
    use_real_models(EVALS_DIR / ".cache")
    from app.retrieval.embeddings import ModelRegistry

    return version, ModelRegistry._embeddings


def sources(args) -> int:
    """Chooses the passages to write about. A process of its own, so that the search models free their memory."""
    from app.evaluation.dataset import chunk_documents, load_corpus
    from app.evaluation.experiment import parent_passages
    from finetuning import data

    _, embeddings = search_models()
    documents = [doc for doc in load_corpus() if not doc.simulated]
    _, quotes = held_out()
    free = data.make_sources(parent_passages(chunk_documents(documents)), quotes)
    pairs = data.choose_pairs(free, embeddings.embed_documents([s["text"] for s in free]), PAIRS)
    singles = random.Random(0).sample(free, SINGLES)
    data.write_jsonl(home_dir() / "data" / "sources.jsonl", [*([s] for s in singles), *pairs])
    log(f"{len(free)} free passages: {len(singles)} for simple questions and {len(pairs)} pairs")
    return 0


def questions(args) -> int:
    from finetuning import data

    home = home_dir()
    if step_command("sources"):
        return 1
    work = data.read_jsonl(home / "data" / "sources.jsonl")
    singles, pairs = [w[0] for w in work if len(w) == 1], [tuple(w) for w in work if len(w) == 2]
    config = {"writer": data.WRITER_MODEL, "sources": len(singles), "pairs": len(pairs)}
    url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    with Run("data", "questions", seed=0, config=config, home=home) as run:
        run.plan(len(work))
        begin = time.perf_counter()

        def step(number, **values):
            nonlocal begin
            run.step(number, seconds=round(time.perf_counter() - begin, 2), **values)
            begin = time.perf_counter()
            if number % 50 == 0:
                log(f"{number}/{len(work)} questions")

        rows = data.write_questions(
            singles, pairs, home / "data" / "questions.jsonl", lambda p, f: data.ask_writer(p, f, url), step
        )
        reasons = Counter(row["rejected"] or "kept" for row in rows)
        run.result = {"questions": len(rows), "outcome": dict(reasons), "hash": data.dataset_hash(rows)}
        log(str(run.result))
    return 0


def search(args) -> int:
    """Searches for every question that has no saved result yet. May run while questions are still written."""
    home = home_dir()
    version, _ = search_models()
    while missing := unsearched(home, usable_questions(home)):
        save_search(home, missing[:100], version)
    return 0


def usable_questions(home, everyday: bool = True, embed=None):
    """The accepted questions about the current choice of passages, in everyday words where that worked."""
    from finetuning import data

    folder = home / "data"
    planned = {data.row_key(work) for work in data.read_jsonl(folder / "sources.jsonl")}
    kept = [row for row in data.read_jsonl(folder / "questions.jsonl") if not row["rejected"] and row["id"] in planned]
    rewritten = data.read_jsonl(folder / "rewritten.jsonl") if everyday else []
    return data.final_questions(kept, data.reject_drifted(rewritten, embed) if embed else rewritten)


def rewrite(args) -> int:
    from finetuning import data

    home = home_dir()
    rows = usable_questions(home, everyday=False)
    rows = sorted(rows, key=lambda row: -len(row["quotes"]))[: args.limit]  # all two-part questions first, they are rarer
    url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    inputs = {"questions": data.dataset_hash(rows)}
    with Run("data", "rewrite", seed=0, config={"writer": data.REWRITER_MODEL, "prompt": data.REWRITE}, inputs=inputs, home=home) as run:
        run.plan(len(rows))
        begin = time.perf_counter()

        def step(number, **values):
            nonlocal begin
            run.step(number, seconds=round(time.perf_counter() - begin, 2), **values)
            begin = time.perf_counter()

        done = data.rewrite_questions(rows, home / "data" / "rewritten.jsonl", lambda p, a: data.ask_rewriter(p, a, url), step)
        run.result = {"questions": len(done), "outcome": dict(Counter(row["rejected"] or "kept" for row in done))}
        log(str(run.result))
    return 0


def unsearched(home, rows):
    from app.evaluation.experiment import pipeline_hash
    from finetuning import data

    code = pipeline_hash()  # results of an older pipeline are not reused
    saved = data.read_jsonl(home / "data" / "retrieved.jsonl")
    done = {(row["id"], row["question"]) for row in saved if row["pipeline_hash"] == code}
    return [row for row in rows if (row["id"], row["question"]) not in done]


def save_search(home, rows, version) -> None:
    from app.evaluation.experiment import pipeline_hash

    with open(home / "data" / "retrieved.jsonl", "a", encoding="utf-8") as out:
        for row in retrieve(rows, version):
            out.write(json.dumps({**row, "pipeline_hash": pipeline_hash()}, ensure_ascii=False) + "\n")


def retrieve(rows, version):
    """The passages that the real pipeline finds for each question, best first."""
    from app.evaluation.dataset import Evidence, Question, load_corpus
    from app.evaluation.experiment import run_version
    from finetuning import data

    asked = []
    for number, row in enumerate(rows):
        evidence = [
            Evidence(doc=doc, quote=quotes[0], part=int(part)) for doc, (part, quotes) in zip(row["docs"], row["quotes"].items())
        ]
        asked.append(
            Question(
                id=f"t{chr(97 + number // 1000)}-{number % 1000:03d}",
                type="multi_document" if len(evidence) > 1 else "single_fact",
                group="training",
                question=row["question"],
                expected="answer",
                reference_answer="See the evidence.",
                evidence=evidence,
                drafted_by=data.WRITER_MODEL,
            )
        )
    result = run_version({**version, "query": {"top_k": data.RETRIEVED}}, asked, load_corpus(), answers=False, log=log)
    from app.evaluation.dataset import contains_quote
    from app.retrieval.hybrid import retrieval_engine

    pieces = {key: chunk.content for key, chunk in retrieval_engine._chunks_by_id.items()}
    for row, record in zip(rows, result["records"]):
        texts = [result["passages"][item["chunk"]]["text"] for item in record["retrieved"]]
        proof = [quote for part in row["quotes"].values() for quote in part]
        yield {
            **row,
            "passages": list(dict.fromkeys(texts)),
            "probs": {text: item["prob"] for text, item in reversed(list(zip(texts, record["retrieved"])))},  # the best one stays
            "chunks": [pieces[item["chunk"]] for item in record["retrieved"]],  # the reranker reads the small pieces
            "source_chunks": [text for text in pieces.values() if any(contains_quote(text, quote) for quote in proof)],
        }


def examples(args) -> int:
    from finetuning import data
    from finetuning.grader import dev_examples
    from finetuning.reranker import rerank_rows

    home = home_dir()
    folder = home / "data"
    works = {data.row_key(work): work for work in data.read_jsonl(folder / "sources.jsonl")}
    version, embeddings = search_models()
    kept = usable_questions(home, embed=embeddings.embed_documents)
    evaluation, quotes = held_out()
    inputs = {"questions": data.dataset_hash(kept)}
    with Run("data", "examples", seed=0, config={"chosen": CHOSEN, "too_similar": data.TOO_SIMILAR}, inputs=inputs, home=home) as run:
        leaks = data.find_leaks([{**row, "passages": []} for row in kept], evaluation, [], embeddings.embed_documents)
        leaking = {problem.split(":")[0] for problem in leaks}
        run.event("too_close_to_evaluation", problems=leaks)
        if missing := unsearched(home, kept):
            save_search(home, missing, version)
        saved = {row["id"]: row for row in data.read_jsonl(folder / "retrieved.jsonl")}
        found = [
            {
                **saved[row["id"]],
                "sources": dict(zip(sorted(row["quotes"]), (passage["text"] for passage in works[row["source_id"]]))),
                "decoys": data.choose_decoys(works[row["source_id"]], row["quotes"], list(works.values()), seed=number),
            }
            for number, row in enumerate(kept)
            if row["id"] not in leaking
        ]
        built = data.build_examples(found, quotes)
        run.event("examples_built", labels=dict(Counter(f"{e['side']} {e['label']}" for e in built)))
        sets = {side: data.balance([e for e in built if e["side"] == side], **counts) for side, counts in CHOSEN.items()}
        problems = data.find_leaks(sets["train"] + sets["validation"], evaluation, quotes, embeddings.embed_documents)
        if problems:
            run.event("leaks", problems=problems)
            raise SystemExit(f"{len(problems)} leaks, for example {problems[0]}")
        sets["dev"] = dev_examples()
        ranking = rerank_rows(found, quotes)
        data.write_jsonl(folder / "rerank.jsonl", ranking)
        run.outputs["rerank"] = {
            "hash": data.dataset_hash(ranking),
            "questions": dict(Counter(f"{row['side']} {'found' if row['found'] else 'missed'}" for row in ranking)),
        }
        for name, rows in sets.items():
            data.write_jsonl(folder / f"{name}.jsonl", rows)
            run.outputs[name] = {
                "hash": data.dataset_hash(rows),
                "labels": dict(Counter(row["label"] for row in rows)),
                "by_parts": dict(Counter(f"{len(row['quotes'])} {row['label']}" for row in rows)),
                "with_inserted_source": dict(Counter(row["label"] for row in rows if row.get("inserted"))),
                "with_inserted_passage": dict(Counter(row["label"] for row in rows if row.get("inserted") or row.get("decoys"))),
            }
        everyday = sum(row["id"] != row["source_id"] for row in kept)
        run.result = {"questions": len(kept), "in_everyday_words": everyday, "too_close_to_evaluation": len(leaking), "built": len(built), "leaks": 0}
        log(f"{run.result} {run.outputs}")
    return 0


def load_sets():
    from finetuning import data

    folder = home_dir() / "data"
    sets = {name: data.read_jsonl(folder / f"{name}.jsonl") for name in ("train", "validation", "dev")}
    if not all(sets.values()):
        raise SystemExit("There are no examples yet. Run the commands questions and examples first.")
    return sets, {name: data.dataset_hash(rows) for name, rows in sets.items()}


def check(args) -> int:
    """Trains a few steps on the longest examples. Only the measurements are kept."""
    from finetuning import grader

    home = home_dir()
    grader.set_environment(home)
    sets, hashes = load_sets()
    longest = sorted(sets["train"], key=lambda e: sum(map(len, e["passages"])), reverse=True)[:16]
    config = {**grader.CONFIG, "epochs": 1}
    with Run("check", "grader", seed=0, config=config, inputs=hashes, home=home) as run:
        run.plan(2)
        trainer, tokenizer = grader.make_trainer(config, longest, run.folder, 0, [grader.make_callback(run, lambda _: False)])
        grader.evaluate(run, trainer.model, tokenizer, "longest", longest[:4], 0)
        trainer.train()
        lengths = [len(grader.serving_ids(tokenizer, e)) for rows in sets.values() for e in rows]
        grader.check_lengths(lengths, config["max_length"])
        run.result = {"examples": len(lengths), "longest": max(lengths), "median": sorted(lengths)[len(lengths) // 2]}
        log(str(run.result))
    return 0


def grader_command(args) -> int:
    from finetuning import grader

    home = home_dir()
    grader.set_environment(home)
    sets, hashes = load_sets()
    changes = {name: value for name, value in (("learning_rate", args.learning_rate), ("epochs", args.epochs)) if value}
    config = {**grader.CONFIG, **changes}
    with Run("grader", args.name, seed=args.seed, config=config, inputs=hashes, home=home, resume=args.resume) as run:
        if args.resume:  # exactly the settings and data of the first part
            if run.manifest["inputs"] != hashes:
                raise SystemExit("The data changed since this run started.")
            config, args.seed = run.manifest["config"], run.manifest["seed"]
        grader.train(run, config, sets, args.seed)
        log(str(run.result))
    return 0


def regrade(args) -> int:
    """Loads the saved models of a training, grades again, and chooses the epoch again on the validation examples."""
    from finetuning import grader, grading

    home = home_dir()
    grader.set_environment(home)
    import torch

    sets, hashes = load_sets()
    folder = home / "runs" / args.model
    trained = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if trained["inputs"] != hashes:
        raise SystemExit("This model was trained with other data.")
    saved = {trained["outputs"]["best_epoch"]: folder / "adapter"}
    if last := sorted((folder / "checkpoints").glob("checkpoint-*")):
        saved.setdefault(trained["config"]["epochs"], last[-1])
    config = {**trained["config"], "run": args.model}
    with Run("regrade", trained["name"], seed=trained["seed"], config=config, inputs=hashes, home=home) as run:
        views = {"validation": sets["validation"], "dev": sets["dev"], "dev, passages in use": grader.passages_in_use(sets["dev"])}
        rule_rows = [{**row, "predicted": row["rule"]} for row in views["dev, passages in use"]]
        found = {}
        for epoch, adapter in sorted(saved.items()):
            model, tokenizer = grader.load(config, adapter)
            loaded = torch.cuda.memory_allocated()
            if args.untuned and 0 not in found:
                with model.disable_adapter():
                    found[0] = {name: grader.evaluate(run, model, tokenizer, name, rows, 0) for name, rows in views.items()}
            found[epoch] = {name: grader.evaluate(run, model, tokenizer, name, rows, epoch) for name, rows in views.items()}
            del model
            torch.cuda.empty_cache()
        best = grader.best_epoch([result["validation"] for result in found.values()])["epoch"]
        run.outputs = {"best_epoch": best, "best_epoch_in_training": trained["outputs"]["best_epoch"]}
        run.result = {
            "gpu_mib_loaded": round(loaded / 2**20),
            "gpu_mib_peak": round(torch.cuda.max_memory_reserved() / 2**20),
            "macro_f1": {str(epoch): {name: result["macro_f1"] for name, result in views.items()} for epoch, views in found.items()},
            "in_use_rule": grading.scores(rule_rows),
            "in_use_minus_rule": grading.compare(rule_rows, found[best]["dev, passages in use"]["rows"]),
        }
        log(f"{run.outputs} {run.result}")
    return 0


def reranker_command(args) -> int:
    from finetuning import data, grader, reranker

    home = home_dir()
    grader.set_environment(home)
    rows = data.read_jsonl(home / "data" / "rerank.jsonl")
    if not rows:
        raise SystemExit("There are no examples yet. Run the commands questions and examples first.")
    inputs = {"rerank": data.dataset_hash(rows)}
    with Run("reranker", args.name, seed=args.seed, config=reranker.CONFIG, inputs=inputs, home=home) as run:
        reranker.train(run, reranker.CONFIG, rows, args.seed)
        log(str(run.result))
    return 0


def reranker_dev(args) -> int:
    """Runs the real pipeline on the dev questions, with a tuned reranker or with the original one."""
    home = home_dir()
    name, folder = "original", home / "data"
    if args.model:
        name, folder = args.model, home / "runs" / args.model
        os.environ["RERANKER_MODEL"] = str(folder / "model")
    version, _ = search_models()
    from app.evaluation.dataset import load_corpus, load_questions
    from app.evaluation.experiment import run_version, save_run

    with Run("eval", "reranker", seed=0, config={"reranker": name}, home=home) as run:
        result = run_version(version, load_questions("dev"), load_corpus(), answers=False, log=log)
        save_run(result, folder / "dev_retrieval.json")
        names = sorted({key for record in result["records"] for key in record["scores"]})
        values = {key: [r["scores"][key] for r in result["records"] if key in r["scores"]] for key in names}
        run.result = {key: round(sum(numbers) / len(numbers), 4) for key, numbers in values.items()}
        run.evaluation("dev", run.result, [{"id": r["id"], **r["scores"]} for r in result["records"]])
        log(f"{name}: {run.result}")
    return 0


def rule(args) -> int:
    """Fits the limits of the current rule to the training data. This is what a tuned model has to beat."""
    from finetuning import grading

    home = home_dir()
    sets, hashes = load_sets()
    with Run("eval", "rule", seed=0, config={"rule": "two limits for the best score"}, inputs=hashes, home=home) as run:
        limits = grading.fit_rule([row for row in sets["train"] if not row["inserted"] and not row["decoys"]])  # the others have no score
        for name, grade in (
            ("current", lambda row: row["rule"]),
            ("fitted", lambda row: grading.rule_with_limits(limits, row["probs"])),
        ):
            rows = [{key: row[key] for key in ("id", "group", "type", "label")} | {"predicted": grade(row)} for row in sets["dev"]]
            run.result[name] = grading.scores(rows)
            run.evaluation(f"dev {name}", run.result[name], rows)
            log(f"{name}: macro-F1 {run.result[name]['macro_f1']}, accuracy {run.result[name]['accuracy']}")
        run.result["limits"] = limits
    return 0


def prompted_command(args) -> int:
    from finetuning import grading, prompted

    home = home_dir()
    sets, hashes = load_sets()
    url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    name = f"prompted-{args.model.replace(':', '-')}" + ("" if args.reply == "word" else f"-{args.reply}")
    with Run("eval", name, seed=0, config={"model": args.model, "reply": args.reply}, inputs=hashes, home=home) as run:
        prompted.grade(sets["dev"][:1], args.model, url, args.reply)  # loads the model
        rows = prompted.grade(sets["dev"], args.model, url, args.reply)
        times = sorted(row["ms"] for row in rows)
        run.result = {**grading.scores(rows), "median_ms": times[len(times) // 2], **prompted.memory_mib(args.model, url)}
        run.evaluation("dev", run.result, rows)
        log(str(run.result))
    return 0


def results(args) -> int:
    from finetuning.results import dev_grades, opponents, public_record, seed_means, table

    _, hashes = load_sets()
    grades = dev_grades(home_dir(), hashes["dev"])
    against = opponents(grades)
    for row in table(grades, *against):
        log(f"{row['grader']}: macro-F1 {row['macro_f1']} {row['interval']}, accuracy {row['accuracy']}, F1 {row['f1']}")
    for row in seed_means(grades, *against):
        log(f"\nMean of {row['seeds']} seeds, {row['grader']}: macro-F1 {row['macro_f1']} ({row['lowest']} to {row['highest']})")
        for name in against:
            minus = row[f"minus_{name}"]
            log(f"    minus {name}: {minus['difference']:+} ({minus['low']:+} to {minus['high']:+})")
    if args.save:
        file = ROOT / "evals" / "finetuning" / "results.json"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(public_record(home_dir(), hashes["dev"]), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        log(f"Saved {file.relative_to(ROOT)}")
    return 0


def pause(args) -> int:
    folder = newest_run(home_dir())
    (folder / "PAUSE").touch()
    log(f"{folder.name} stops after the current step. Continue with: grader --resume {folder.name}")
    return 0


def monitor(args) -> int:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    home = home_dir()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            folder = newest_run(home)
            body = (metrics_text(folder) if folder else "").encode("utf-8")
            self.send_response(200 if self.path == "/metrics" else 404)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.end_headers()
            self.wfile.write(body if self.path == "/metrics" else b"")

        def log_message(self, *_):
            pass

    log(f"Serving the newest run at http://127.0.0.1:{MONITOR_PORT}/metrics")
    ThreadingHTTPServer(("127.0.0.1", MONITOR_PORT), Handler).serve_forever()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sources", help="choose the passages to write about (questions does this first)").set_defaults(run=sources)
    commands.add_parser("questions", help="a local model writes training questions").set_defaults(run=questions)
    everyday = commands.add_parser("rewrite", help="say the questions in everyday words")
    everyday.add_argument("--limit", type=int, help="only so many questions; those with two parts come first")
    everyday.set_defaults(run=rewrite)
    commands.add_parser("search", help="find passages for all questions written so far").set_defaults(run=search)
    commands.add_parser("examples", help="label the passages and check for leaks").set_defaults(run=examples)
    commands.add_parser("check", help="train a few steps on the longest examples").set_defaults(run=check)
    train = commands.add_parser("grader", help="train the evidence grader with QLoRA")
    train.add_argument("name", nargs="?", default="trial")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--epochs", type=int)
    train.add_argument("--resume", metavar="RUN", help="continue a paused or crashed run")
    train.set_defaults(run=grader_command)
    ranker = commands.add_parser("reranker", help="train the reranker with LoRA")
    ranker.add_argument("name", nargs="?", default="lora")
    ranker.add_argument("--seed", type=int, default=0)
    ranker.set_defaults(run=reranker_command)
    ranking = commands.add_parser("reranker-dev", help="run the pipeline on the dev questions with a tuned reranker")
    ranking.add_argument("--model", metavar="RUN", help="without it, the original reranker is measured")
    ranking.set_defaults(run=reranker_dev)
    commands.add_parser("rule", help="fit the limits of the current rule, as an opponent for the tuned grader").set_defaults(run=rule)
    again = commands.add_parser("regrade", help="load the saved models of a training again and grade with them")
    again.add_argument("model", metavar="RUN", help="name of a folder in runs/")
    again.add_argument("--untuned", action="store_true", help="also grade with the model without training")
    again.set_defaults(run=regrade)
    larger = commands.add_parser("prompted", help="grade the dev questions with a larger model that is only prompted")
    larger.add_argument("model", help="a model on the Ollama server, for example qwen3:4b")
    larger.add_argument("--reply", choices=("word", "object", "reason"), default="word", help="format of the reply")
    larger.set_defaults(run=prompted_command)
    compared = commands.add_parser("results", help="compare all graders on the dev questions")
    compared.add_argument("--save", action="store_true", help="also write the public record into evals/finetuning")
    compared.set_defaults(run=results)
    commands.add_parser("pause", help="save a checkpoint and stop the newest run").set_defaults(run=pause)
    commands.add_parser("monitor", help="serve the state of the newest run for Prometheus").set_defaults(run=monitor)
    args = parser.parse_args()
    # The search code loops over sets, and their order changes from process to process without a fixed seed.
    if os.environ.get("PYTHONHASHSEED") != "0":
        return subprocess.run([sys.executable, *sys.argv], env={**os.environ, "PYTHONHASHSEED": "0"}).returncode
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
