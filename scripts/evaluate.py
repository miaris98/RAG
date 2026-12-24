"""Command line for the evaluation set. Run `python scripts/evaluate.py --help`."""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
# The large personal-data model would take hours on this corpus. The regex rules stay on.
os.environ.setdefault("ENABLE_GLINER_PII", "false")


def validate(args) -> int:
    from app.evaluation.dataset import EVALS_DIR, find_problems, load_corpus, read_question_file

    paths = args.files or sorted((EVALS_DIR / "questions").glob("*.jsonl"))
    questions = [q for path in paths for q in read_question_file(path)]
    problems = find_problems(questions, load_corpus())
    print("\n".join(problems))
    print(f"{len(questions)} questions, {len(problems)} problems: {dict(Counter(q.type for q in questions))}")
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("validate", help="check question files against the corpus")
    command.add_argument("files", nargs="*", type=Path)
    command.set_defaults(run=validate)

    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
