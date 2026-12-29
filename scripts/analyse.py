"""Analyses a saved run or the documents without asking a language model again, and writes a Markdown report.

  python scripts/analyse.py failures
  python scripts/analyse.py path
  python scripts/analyse.py documents    also needs the real embedding model, to compare the times (some minutes)

The reports hold only totals, because the owner labels the same answers without knowing their grades.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.evaluation.agent_path import path_report  # noqa: E402
from app.evaluation.dataset import EVALS_DIR, load_corpus, load_questions  # noqa: E402
from app.evaluation.document_faults import quality_report  # noqa: E402
from app.evaluation.experiment import apply_environment, load_run, load_version  # noqa: E402
from app.evaluation.failures import failure_report  # noqa: E402
from app.evaluation.few_labels import few_labels_report  # noqa: E402
from app.evaluation.grader_report import grader_report  # noqa: E402
from app.evaluation.labelling import accepted_labels, majority_labels, read_labels  # noqa: E402
from app.evaluation.number_accuracy import number_report  # noqa: E402
from app.evaluation.selective import selective_report  # noqa: E402

# Only dev: the test questions are kept for confirming a decision.
RUN_FILE = EVALS_DIR / "runs" / "dev" / "baseline.json"


def save(name: str, text: str) -> int:
    path = EVALS_DIR / "reports" / name
    path.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"Saved {path.relative_to(ROOT).as_posix()}")
    return 0


def failures(args) -> int:
    return save("failure-analysis-dev.md", failure_report(load_run(RUN_FILE)))


def selective(args) -> int:
    return save("selective-answers-dev.md", selective_report(load_run(RUN_FILE)))


def numbers(args) -> int:
    questions = {question.id: question.question for question in load_questions("dev")}
    titles = {document.id: document.title for document in load_corpus()}
    return save("number-check-dev.md", number_report(load_run(RUN_FILE), questions, titles))


def sentences(args) -> int:
    from app.evaluation.sentence_study import sentence_report, study  # reads the settings, which `documents` must set first
    from app.guardrails.sentence_check import MODEL

    labels = [json.loads(line) for line in (EVALS_DIR / "ai_grades" / "sentences.jsonl").read_text("utf-8").splitlines()]
    return save("sentence-check-dev.md", sentence_report(study(load_run(RUN_FILE), labels), MODEL))


def path(args) -> int:
    needed = {question.id: question.tools for question in load_questions("tools")}
    documents, tools = (load_run(EVALS_DIR / "runs" / split / "agent.json")["records"] for split in ("dev", "tools"))
    return save("agent-path.md", path_report(documents, tools, needed))


def labels(args) -> int:
    from evaluate import AI_VOTES_FILE, LABELS_FILE, all_questions, full_runs

    everything, grader = accepted_labels(LABELS_FILE, AI_VOTES_FILE)
    if grader == "person":
        return save("few-labels.md", few_labels_report(full_runs(), all_questions(), everything))
    few = [label for label in everything if label["graders"] == 3]
    return save("few-labels.md", few_labels_report(full_runs(), all_questions(), few, "majority of three AIs", everything))


def graders(args) -> int:
    from evaluate import AI_VOTES_FILE, all_questions, full_runs

    runs = {name: run for name, run in full_runs().items() if name.split("/")[0] in ("dev", "tools")}
    pairs = [("dev/baseline", "dev/agent"), ("dev/baseline", "dev/low-threshold"), ("tools/baseline", "tools/agent")]
    return save("ai-graders.md", grader_report(runs, all_questions(), majority_labels(read_labels(AI_VOTES_FILE))[0], pairs))


def _time_the_check(documents) -> list:
    """Adds each document to an empty app of this process, with the real embedding model."""
    from app.config import settings
    from app.ingestion import entry_check
    from app.ingestion.pipeline import ingestion_pipeline
    from app.models import DocumentInput
    from app.retrieval.embeddings import ModelRegistry

    if settings.milvus_port != "1":
        raise SystemExit("The settings were read too early, so this would write into a real database.")
    ModelRegistry.get_embeddings().embed_query("The model loads before the clock starts.")
    if "Fallback" in ModelRegistry.status()["embeddings_backend"]:
        raise SystemExit("The real embedding model did not load, so the times would be misleading.")
    spent = [0.0]

    def with_clock(function):
        def run(*args, **options):
            started = time.perf_counter()
            try:
                return function(*args, **options)
            finally:
                spent[0] += (time.perf_counter() - started) * 1000

        return run

    usual = entry_check.check, entry_check.near_duplicates
    entry_check.check, entry_check.near_duplicates = map(with_clock, usual)
    rows = []
    try:
        for doc in documents:
            spent[0], started = 0.0, time.perf_counter()
            result = ingestion_pipeline.ingest(DocumentInput(content=doc.text, title=doc.title))
            took = (time.perf_counter() - started) * 1000
            passages = result["chunks_total_generated"]
            rows.append({"id": doc.id, "letters": len(doc.text), "passages": passages, "check_ms": spent[0], "all_ms": took})
            print(rows[-1], flush=True)
    finally:
        entry_check.check, entry_check.near_duplicates = usual
    return rows


def _time_many(count: int = 1000) -> dict:
    """How long the search for near duplicates takes when many documents are known. The texts are invented."""
    import random

    from app.evaluation.experiment import use_ci_substitutes
    from app.ingestion import entry_check
    from app.ingestion.chunking import ChunkingEngine
    from app.retrieval.hybrid import retrieval_engine

    use_ci_substitutes()  # the vectors do not matter here
    retrieval_engine.clear()
    rng, chunker = random.Random(0), ChunkingEngine()
    texts = [" ".join(f"word{rng.randrange(5000)}" for _ in range(300)) for _ in range(count + 2)]
    chunks = [chunker.chunk_document(text, title=f"Document {n}") for n, text in enumerate(texts[:count])]
    retrieval_engine.add_chunks([chunk for document in chunks for chunk in document])
    entry_check.near_duplicates(texts[count], "new", "default", ["public"])  # makes the sketches once
    started = time.perf_counter()
    entry_check.near_duplicates(texts[count + 1], "newer", "default", ["public"])
    return {"documents": count, "ms": (time.perf_counter() - started) * 1000}


def documents(args) -> int:
    apply_environment(load_version("baseline"))
    corpus = load_corpus()
    timing = _time_the_check(corpus[:8])
    return save("document-quality.md", quality_report(corpus, timing, _time_many()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for function, help_text in (
        (failures, "find the stage at which each wrong answer failed"),
        (selective, "measure what holding back uncertain answers would bring"),
        (numbers, "look for numbers in answers that stand in no source"),
        (sentences, "compare the check of single sentences with the rules that count words"),
        (path, "grade every tool call of the agent"),
        (documents, "check the corpus for faults, and count which planted faults are found"),
        (labels, "combine a few accepted grades with many of the judge"),
        (graders, "compare the judge with the AI graders, and repeat the comparisons with their grades"),
    ):
        commands.add_parser(function.__name__, help=help_text).set_defaults(function=function)
    args = parser.parse_args()
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
