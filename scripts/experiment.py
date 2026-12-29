"""A/B tests: plan them, read their results, and check the statistics with simulated traffic.

    python scripts/experiment.py size --baseline 0.54 --effect 0.05   # how many users does a test need?
    python scripts/experiment.py plans                                # the tests that are written down
    python scripts/experiment.py report low-threshold                 # the state or the result of a test
    python scripts/experiment.py simulate                             # writes the two reports about the statistics
    python scripts/experiment.py paired                               # compares the saved evaluation runs in pairs
    python scripts/experiment.py drift                                # how much drift does the monitor notice?
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.experiments import analysis, paired, plans, simulation  # noqa: E402
from app.experiments.statistics import users_needed  # noqa: E402
from app.experiments.store import ExperimentStore  # noqa: E402

REPORTS = ROOT / "evals" / "reports"


def save(name: str, text: str) -> None:
    (REPORTS / f"{name}.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


def main(arguments: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    size = commands.add_parser("size", help="users for each variant that a test needs")
    size.add_argument("--baseline", type=float, required=True, help="the share today, such as 0.54")
    size.add_argument("--effect", type=float, required=True, help="the smallest change that matters, such as 0.05")
    size.add_argument("--early-looks", action="store_true", help="for a plan that may be read before the end")
    commands.add_parser("plans", help="list the plans")
    show = commands.add_parser("report", help="the state or the result of a test")
    show.add_argument("name")
    show.add_argument("--db", default=str(ROOT / "backend" / "experiments.sqlite"), help="the file of the running API")
    commands.add_parser("simulate", help="check the statistics with simulated traffic")
    commands.add_parser("paired", help="compare the saved evaluation runs on the same questions")
    commands.add_parser("drift", help="simulate drift with the real embedding model")
    options = parser.parse_args(arguments)

    try:
        if options.command == "size":
            users = users_needed(options.baseline, options.effect, early_looks=options.early_looks)
            most = "at most " if options.early_looks else ""
            print(f"{most}{users} users for each variant (95 % confidence, 80 % power)")
        elif options.command == "plans":
            for name in plans.names():
                plan = plans.load(name)
                print(f"{name}: {plan.users_per_variant} users for each variant. {plan.hypothesis}")
        elif options.command == "report":
            if not Path(options.db).exists():
                raise ValueError(f"There is no file {options.db}. No user has taken part in a test yet.")
            print(analysis.report(analysis.analyse(plans.load(options.name), ExperimentStore(options.db))))
        elif options.command == "simulate":
            save("ab-test-check", simulation.ab_report())
            save("causal-simulation", simulation.causal_report())
        elif options.command == "drift":
            save("drift-simulation", simulation.drift_report())
        else:
            save("paired-vs-unpaired", paired.paired_report())
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
