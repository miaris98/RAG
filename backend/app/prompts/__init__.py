"""Every instruction for a language model, as a file with a version.

A text like agent_rules.v1.txt never changes after it was used: a new wording is a new file, agent_rules.v2.txt.
versions.json says which version the app uses, and holds a fingerprint of each one, so that a test notices a change.
Traces and saved runs name the version and the fingerprint. So a number can always be traced back to its exact words.

PROMPT_VERSIONS chooses others without a change in the code, for example to compare two in an evaluation:
PROMPT_VERSIONS=agent_rules=v2,judge_support=v3
"""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, NamedTuple

FOLDER = Path(__file__).parent


class Prompt(NamedTuple):
    name: str
    version: str
    text: str

    def fill(self, **values: Any) -> str:
        """Puts the values into {places}. Braces inside a value are safe, because only the prompt is read as a pattern."""
        return self.text.format(**values)

    @property
    def id(self) -> str:
        return f"{self.version}-{hashlib.sha256(self.text.encode('utf-8')).hexdigest()[:8]}"


@lru_cache(maxsize=1)
def versions() -> Dict[str, Dict[str, Any]]:
    return json.loads((FOLDER / "versions.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _read(name: str, version: str) -> Prompt:
    return Prompt(name, version, (FOLDER / f"{name}.{version}.txt").read_text(encoding="utf-8").removesuffix("\n"))


def _chosen() -> Dict[str, str]:
    """The version of each prompt. A typing mistake is an error, or a comparison would measure the same text twice."""
    known = versions()
    chosen = {name: entry["use"] for name, entry in known.items()}
    for part in filter(None, (part.strip() for part in os.getenv("PROMPT_VERSIONS", "").split(","))):
        name, _, version = part.partition("=")
        if version not in known.get(name, {}).get("fingerprints", {}):
            raise ValueError(f"PROMPT_VERSIONS: there is no prompt '{part}'. Known prompts: {', '.join(known)}")
        chosen[name] = version
    return chosen


def prompt(name: str) -> Prompt:
    return _read(name, _chosen()[name])


def in_use(*names: str) -> Dict[str, str]:
    """Version and fingerprint of these prompts, or of all."""
    return {name: _read(name, version).id for name, version in _chosen().items() if not names or name in names}
