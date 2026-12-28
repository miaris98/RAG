"""Analyses a saved run without asking a language model again and writes a Markdown report.

  python scripts/analyse.py failures
  python scripts/analyse.py path

The reports hold only totals, because the owner labels the same answers without knowing their grades.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.evaluation.agent_path import path_report  # noqa: E402
from app.evaluation.dataset import EVALS_DIR, load_corpus, load_questions  # noqa: E402
from app.evaluation.experiment import load_run  # noqa: E402
from app.evaluation.failures import failure_report  # noqa: E402
from app.evaluation.few_labels import few_labels_report  # noqa: E402
from app.evaluation.labelling import read_labels  # noqa: E402
from app.evaluation.number_accuracy import number_report  # noqa: E402
from app.evaluation.selective import selective_report  # noqa: E402
from app.evaluation.sentence_study import sentence_report, study  # noqa: E402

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
    from app.guardrails.sentence_check import MODEL

    labels = [json.loads(line) for line in (EVALS_DIR / "ai_grades" / "sentences.jsonl").read_text("utf-8").splitlines()]
    return save("sentence-check-dev.md", sentence_report(study(load_run(RUN_FILE), labels), MODEL))


def path(args) -> int:
    needed = {question.id: question.tools for question in load_questions("tools")}
    documents, tools = (load_run(EVALS_DIR / "runs" / split / "agent.json")["records"] for split in ("dev", "tools"))
    return save("agent-path.md", path_report(documents, tools, needed))


def labels(args) -> int:
    from evaluate import LABELS_FILE, all_questions, full_runs

    return save("few-labels.md", few_labels_report(full_runs(), all_questions(), read_labels(LABELS_FILE)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for function, help_text in (
        (failures, "find the stage at which each wrong answer failed"),
        (selective, "measure what holding back uncertain answers would bring"),
        (numbers, "look for numbers in answers that stand in no source"),
        (sentences, "compare the check of single sentences with the rules that count words"),
        (path, "grade every tool call of the agent"),
        (labels, "combine the grades of a person with those of the judge"),
    ):
        commands.add_parser(function.__name__, help=help_text).set_defaults(function=function)
    args = parser.parse_args()
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
