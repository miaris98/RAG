"""The list of all models, data, packages and containers of the app, in the CycloneDX format.

  python scripts/bill_of_materials.py write FOLDER         write the list from two reports of pip (see below)
  python scripts/bill_of_materials.py models               renew only the models in the list, without pip
  python scripts/bill_of_materials.py check                compare the list with the code, without internet
  python scripts/bill_of_materials.py files                compare the model files on this computer with the list
  python scripts/bill_of_materials.py weaknesses           ask the public OSV database about all packages

pip knows the packages of packages and their hashes. This asks it for Linux, as in the container of the app, and
installs nothing. Run it in the main folder for backend and for frontend, with an empty FOLDER outside of it:

  docker run --rm -v ".:/work:ro" -v "FOLDER:/out" python:3.12-slim pip install --dry-run --ignore-installed \\
      --report /out/backend.json -r /work/backend/requirements.txt
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app import supply_chain  # noqa: E402


def load():
    return json.loads(supply_chain.BILL.read_text(encoding="utf-8"))


def save(bill) -> int:
    supply_chain.BILL.write_text(json.dumps(bill, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(bill['components'])} parts written to {supply_chain.BILL.relative_to(ROOT).as_posix()}")
    return check()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def models() -> int:
    return save(supply_chain.with_models(load(), now()))


def write(folder: str) -> int:
    reports = {part: json.loads((Path(folder) / f"{part}.json").read_text(encoding="utf-8")) for part in supply_chain.PARTS}
    return save(supply_chain.build(reports, now()))


def check() -> int:
    unlisted = [f"{name} is not in {supply_chain.MODELS.name}, see {', '.join(files)}"
                for name, files in supply_chain.models_in_use().items() if supply_chain.model(name) is None]
    problems = unlisted + supply_chain.differences(load())
    print("\n".join(problems) or "The list matches the code")
    return int(bool(problems))


def files() -> int:
    from huggingface_hub import try_to_load_from_cache

    changed = 0
    for name, facts in supply_chain.models().items():
        if facts["source"] != "huggingface":
            continue
        for file, expected in facts["files"].items():
            path = try_to_load_from_cache(name, file, revision=facts["revision"])
            state = "not on this computer"
            if isinstance(path, str):
                same = supply_chain.file_hash(Path(path)) == expected
                state, changed = ("as listed", changed) if same else ("CHANGED", changed + 1)
            print(f"{state:22}{name}  {file}")
    return int(changed > 0)


def weaknesses() -> int:
    found = supply_chain.weaknesses(load())
    for row in found:
        repair = f"repaired in {', '.join(row['repaired_in'])}" if row["repaired_in"] else "no repaired version named"
        print(f"{row['severity'] or 'UNKNOWN':10}{row['package']} {row['version']}  {row['name']}  {repair}  {row['summary']}")
    print(f"{len(found)} known weaknesses")
    return int(bool(found))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("write").add_argument("folder")
    for command in (models, check, files, weaknesses):
        commands.add_parser(command.__name__)
    options = parser.parse_args()
    sys.exit(write(options.folder) if options.command == "write" else {"models": models, "check": check, "files": files, "weaknesses": weaknesses}[options.command]())
