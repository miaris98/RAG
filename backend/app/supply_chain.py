"""What the app is made of: models, data, packages and containers, as a list in the CycloneDX format.

The list has two uses. The app loads exactly the listed version of each model, because the newest version could
change what the app does. And a public database can be asked about known weaknesses of all packages at once.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(__file__).with_name("model_versions.json")
BILL = ROOT / "docs" / "bill-of-materials.cdx.json"
CODE = ("backend", "scripts", "frontend")
LOADERS = {"CrossEncoder", "SentenceTransformer", "HuggingFaceEmbeddings", "from_pretrained", "snapshot_download", "hf_hub_download"}
MODEL_NAME = re.compile(r"^(?=.*[a-zA-Z])[\w.-]+(/[\w.-]+)?(:[\w.-]+)?$")
NO_NAMES = {"none", "unknown", "model"}  # stand-ins in reports, and the folder of a trained model
PARTS = ("backend", "frontend")
SPDX = re.compile(r"^[A-Za-z0-9.+-]+$")
ADVISORIES = "https://api.osv.dev/v1"


# ---- Models ----


@lru_cache(maxsize=1)
def models() -> Dict[str, Dict[str, Any]]:
    return json.loads(MODELS.read_text(encoding="utf-8"))["models"]


def model(name: str) -> Optional[Dict[str, Any]]:
    """`all-MiniLM-L6-v2` is the short name of a model of sentence-transformers, and `:latest` is the same as no tag."""
    listed = models()
    return listed.get(name) or listed.get(f"sentence-transformers/{name}") or listed.get(name.removesuffix(":latest"))


def pinned_revision(name: str) -> Optional[str]:
    """The version to load. A model that somebody chose in the settings has none and loads in its newest version."""
    facts = model(name)
    if facts is None:
        print(f"The model {name} is not in {MODELS.name}, so its newest version is loaded and can change.", file=sys.stderr)
        return None
    return facts["revision"]


def _text(node: Optional[ast.AST]) -> Optional[str]:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _is_model(name: Optional[str]) -> bool:
    """`model`, `JUDGE_MODEL` and `model_name`, but not `model_path` or `embedding_model_kwargs`."""
    return bool(re.search(r"(^|_)model(_name|_id|_name_or_path)?$", name or "", re.I))


def _names(tree: ast.AST) -> Iterator[Optional[str]]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(_is_model(getattr(target, "id", getattr(target, "attr", ""))) for target in targets):
                yield _text(node.value)
        elif isinstance(node, ast.Dict):
            yield from (_text(value) for key, value in zip(node.keys, node.values) if _is_model(_text(key)))
        elif isinstance(node, ast.arguments):
            places = node.posonlyargs + node.args
            pairs = list(zip(places[len(places) - len(node.defaults) :], node.defaults)) + list(zip(node.kwonlyargs, node.kw_defaults))
            yield from (_text(default) for place, default in pairs if _is_model(place.arg))
        elif isinstance(node, ast.Call):
            yield from (_text(word.value) for word in node.keywords if _is_model(word.arg))
            called = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if called in LOADERS and node.args:
                yield _text(node.args[0])
            if called in ("getenv", "get") and len(node.args) == 2 and _is_model(_text(node.args[0])):
                yield _text(node.args[1])


def models_in_use(root: Path = ROOT) -> Dict[str, List[str]]:
    """Every model that the code or the compose file names, with the files that name it. Tests are left out."""
    found: Dict[str, List[str]] = {}

    def add(name: Optional[str], path: Path) -> None:
        if name and name not in NO_NAMES and MODEL_NAME.match(name):
            files = found.setdefault(name, [])
            place = path.relative_to(root).as_posix()
            files.extend([place] if place not in files else [])

    for folder in CODE:
        for path in sorted((root / folder).rglob("*.py")):
            if not {"tests", "__pycache__", ".venv", "site-packages"} & set(path.relative_to(root).parts):
                for name in _names(ast.parse(path.read_text(encoding="utf-8-sig"))):
                    add(name, path)
    compose = root / "docker-compose.yml"
    if compose.exists():
        for value in re.findall(r"^\s*-?\s*\w*MODEL\s*[=:]\s*(\S+)", compose.read_text(encoding="utf-8"), re.M):
            add(re.sub(r"^\$\{\w+:-(.*)\}$", r"\1", value), compose)
    return found


# ---- Packages, containers and data ----


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def required_packages(root: Path = ROOT) -> List[Tuple[str, str]]:
    texts = [(root / part / "requirements.txt").read_text(encoding="utf-8") for part in PARTS]
    pairs = re.findall(r"^([\w.-]+)(?:\[.*?\])?==(\S+)", "\n".join(texts), re.M)
    return sorted({(_canonical(name), version) for name, version in pairs})


def containers(root: Path = ROOT) -> Dict[str, str]:
    images = re.findall(r"^\s*image:\s*(\S+)", (root / "docker-compose.yml").read_text(encoding="utf-8"), re.M)
    for part in PARTS:
        images += re.findall(r"^FROM\s+(\S+)", (root / part / "Dockerfile").read_text(encoding="utf-8"), re.M)
    return dict(image.rsplit(":", 1) for image in images)


def documents(root: Path = ROOT) -> List[Dict[str, Any]]:
    return json.loads((root / "evals" / "corpus" / "sources.json").read_text(encoding="utf-8"))["documents"]


# ---- The list ----


def _licences(expression: Optional[str], name: Optional[str] = None) -> List[Dict[str, Any]]:
    if expression:
        known = SPDX.match(expression) and not expression.startswith("LicenseRef-")  # that is an own licence
        return [{"license": {"id": expression}} if known else {"expression": expression}]
    return [{"license": {"name": name}}] if name else []


def _package_licence(metadata: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Older packages name the licence only in a classifier, or paste its whole text into the field."""
    classes = [line.rsplit(" :: ", 1)[-1] for line in metadata.get("classifier", []) if line.startswith("License ::")]
    text = (metadata.get("license") or "").strip().splitlines()
    return _licences(metadata.get("license_expression"), " / ".join(classes) or (text[0][:80] if text else None))


def _hash(value: str) -> Dict[str, str]:
    return {"alg": "SHA-256", "content": value}


def _model_part(name: str, facts: Mapping[str, Any]) -> Dict[str, Any]:
    if facts["source"] == "huggingface":
        ref, page = f"pkg:huggingface/{name}@{facts['revision']}", f"https://huggingface.co/{name}/tree/{facts['revision']}"
    else:
        ref, page = f"ollama:{name}@sha256:{facts['revision']}", f"https://ollama.com/library/{name}"
    part = {
        "type": "machine-learning-model",
        "bom-ref": ref,
        "name": name,
        "version": facts["revision"],
        "description": " ".join(filter(None, [facts["used_for"] + ".", facts.get("note")])),
        "hashes": [_hash(value) for value in facts["files"].values()],
        "licenses": _licences(facts["licence"]) if SPDX.match(facts["licence"]) else _licences(None, facts["licence"]),
        "externalReferences": [{"type": "distribution", "url": page}],
        "modelCard": {"modelParameters": {"task": facts["used_for"]}},
    }
    return {**part, "purl": ref} if ref.startswith("pkg:") else part


def _package_parts(reports: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    parts: Dict[str, Dict[str, Any]] = {}
    for place, report in reports.items():
        for item in report["install"]:
            name, version = _canonical(item["metadata"]["name"]), item["metadata"]["version"]
            ref = f"pkg:pypi/{name}@{version}"
            if ref not in parts:
                parts[ref] = {"type": "library", "bom-ref": ref, "name": name, "version": version, "purl": ref}
                parts[ref]["hashes"] = [_hash(item["download_info"]["archive_info"]["hashes"]["sha256"])]
                parts[ref].update({"licenses": licences} if (licences := _package_licence(item["metadata"])) else {})
                parts[ref]["properties"] = []
            parts[ref]["properties"].append({"name": place, "value": "required" if item["requested"] else "needed by a package"})
    return [parts[ref] for ref in sorted(parts)]


def build(reports: Mapping[str, Mapping[str, Any]], when: str, root: Path = ROOT) -> Dict[str, Any]:
    """`reports`: for each part of the app the report of `pip install --dry-run --report`, which also has the
    packages of packages."""
    parts = [_model_part(name, facts) for name, facts in models().items()]
    for document in documents(root):
        parts.append(
            {
                "type": "data",
                "bom-ref": f"data:{document['id']}",
                "name": document["id"],
                "version": str(document["version"]),
                "description": document["title"],
                "hashes": [_hash(document["text_sha256"])],
                "externalReferences": [{"type": "distribution", "url": document["url"], "hashes": [_hash(document["source_sha256"])]}],
            }
        )
    parts += _package_parts(reports)
    for image, tag in containers(root).items():
        parts.append({"type": "container", "bom-ref": f"container:{image}:{tag}", "name": image, "version": tag})
    return {
        "$schema": "http://cyclonedx.org/schema/bom-1.7.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": "1.7",
        "version": 1,
        "metadata": {"timestamp": when, "component": {"type": "application", "bom-ref": "app", "name": "rag-platform"}},
        "components": parts,
    }


def with_models(bill: Mapping[str, Any], when: str) -> Dict[str, Any]:
    """The same list with the models of today. The packages, documents and containers stay as they are."""
    others = [part for part in bill["components"] if part["type"] != "machine-learning-model"]
    parts = [_model_part(name, facts) for name, facts in models().items()] + others
    return {**bill, "metadata": {**bill["metadata"], "timestamp": when}, "components": parts}


def differences(bill: Mapping[str, Any], root: Path = ROOT) -> List[str]:
    """What the app uses today and the list says otherwise. Needs no internet, so it runs with the tests."""
    today = {(("library", name), version) for name, version in required_packages(root)}
    today |= {(("container", name), tag) for name, tag in containers(root).items()}
    today |= {(("machine-learning-model", name), facts["revision"]) for name, facts in models().items()}
    # The hash of the text belongs to the version of a document: a changed text is another document.
    today |= {(("data", row["id"]), f"{row['version']}, text {row['text_sha256']}") for row in documents(root)}
    listed, needed = set(), set()
    for part in bill["components"]:
        version = f"{part['version']}, text {part['hashes'][0]['content']}" if part["type"] == "data" else part["version"]
        listed.add(((part["type"], part["name"]), version))
        if part["type"] != "library" or any(row["value"] == "required" for row in part["properties"]):
            needed.add((part["type"], part["name"]))
    names = {key for key, _ in listed}
    found = [f"{key[1]} {version} is {'in the list with another version' if key in names else 'missing'}" for key, version in sorted(today - listed)]
    return found + [f"{name} is in the list, but nothing uses it" for _, name in sorted(needed - {key for key, _ in today})]


# ---- Questions to the list ----


def file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def changed_files(folder: Path, files: Mapping[str, str]) -> List[str]:
    return [name for name, value in files.items() if (folder / name).exists() and file_hash(folder / name) != value]


def _ask(url: str, payload: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    import requests

    reply = requests.post(url, json=payload, timeout=60) if payload is not None else requests.get(url, timeout=30)
    reply.raise_for_status()
    return reply.json()


def weaknesses(bill: Mapping[str, Any], ask: Callable[..., Dict[str, Any]] = _ask) -> List[Dict[str, Any]]:
    """Known weaknesses of the packages from the OSV database. It receives only names and versions of public packages."""
    packages = [part for part in bill["components"] if part["type"] == "library"]
    queries = [{"package": {"name": part["name"], "ecosystem": "PyPI"}, "version": part["version"]} for part in packages]
    found: List[Dict[str, Any]] = []
    for part, result in zip(packages, ask(f"{ADVISORIES}/querybatch", {"queries": queries})["results"]):
        for entry in result.get("vulns", []):
            facts = ask(f"{ADVISORIES}/vulns/{entry['id']}")
            names = {facts["id"], *facts.get("aliases", [])}
            same = next((row for row in found if row["package"] == part["name"] and row["names"] & names), None)
            if same is None:
                same = {"package": part["name"], "version": part["version"], "names": set(), "severity": "", "summary": "", "fixed": set()}
                found.append(same)
            same["names"] |= names
            same["severity"] = same["severity"] or facts.get("database_specific", {}).get("severity", "")
            same["summary"] = same["summary"] or facts.get("summary", "")
            same["fixed"] |= set(_repairs(facts.get("affected", [])))
    for row in found:
        names = row.pop("names")
        row["name"] = min((name for name in names if name.startswith("CVE-")), default=min(names))
        row["repaired_in"] = sorted(row.pop("fixed"))
    return found


def _repairs(affected: Sequence[Mapping[str, Any]]) -> Iterable[str]:
    spans = (span for part in affected for span in part.get("ranges", []) if span.get("type") != "GIT")  # commits
    return (event["fixed"] for span in spans for event in span["events"] if "fixed" in event)
