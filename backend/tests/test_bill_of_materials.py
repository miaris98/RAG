"""The list of models, data and packages (specification 002, N34).

A model is code that somebody else can change. So every model has a pinned version, and a new one cannot come in
without standing in the list."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import supply_chain
from app.config import settings

ROOT = Path(__file__).resolve().parents[2]
SHA256 = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture(scope="module")
def bill():
    return json.loads(supply_chain.BILL.read_text(encoding="utf-8"))


def parts(bill, kind):
    return {part["name"]: part for part in bill["components"] if part["type"] == kind}


def test_every_model_named_in_the_code_or_the_settings_is_in_the_list():
    used = supply_chain.models_in_use(ROOT)
    assert {"llama3.1", "qwen3:4b", "cross-encoder/ms-marco-MiniLM-L-6-v2", "ibm-granite/granite-4.0-1b"} <= set(used)
    missing = {name: files for name, files in used.items() if supply_chain.model(name) is None}
    assert not missing, f"add these to {supply_chain.MODELS.name}: {missing}"


@pytest.mark.parametrize(
    "line",
    [
        'JUDGE_MODEL = "acme/new-model"',
        'CONFIG = {"model": "acme/new-model"}',
        'name = os.getenv("SMALL_MODEL", "acme/new-model")',
        'reader = load(model_name="acme/new-model")',
        'reader = CrossEncoder("acme/new-model")',
        'reader = AutoModel.from_pretrained("acme/new-model")',
        'def load(model="acme/new-model"): ...',
        'JUDGE_MODEL: str = "acme/new-model"',
    ],
)
def test_a_new_model_is_found_however_the_code_names_it(tmp_path, line):
    folder = tmp_path / "backend" / "app"
    folder.mkdir(parents=True)
    (folder / "new.py").write_text(line, encoding="utf-8")
    assert list(supply_chain.models_in_use(tmp_path)) == ["acme/new-model"]
    assert supply_chain.model("acme/new-model") is None


def test_a_model_in_the_compose_file_is_found(tmp_path):
    (tmp_path / "docker-compose.yml").write_text(
        "services:\n  app:\n    environment:\n      - LLM_MODEL=${LLM_MODEL:-acme:7b}\n      - RERANKER_MODEL=acme/small\n", encoding="utf-8"
    )
    assert set(supply_chain.models_in_use(tmp_path)) == {"acme:7b", "acme/small"}


def test_every_model_has_a_fixed_version_a_licence_and_the_hash_of_its_weights():
    for name, facts in supply_chain.models().items():
        length = 40 if facts["source"] == "huggingface" else 64
        assert re.fullmatch(rf"[0-9a-f]{{{length}}}", facts["revision"]), name
        assert facts["licence"] and facts["used_for"], name
        assert facts["files"] and all(SHA256.match(value) for value in facts["files"].values()), name


@pytest.mark.parametrize("reranker", ["onnx", "cross-encoder"])
def test_the_app_loads_exactly_the_listed_versions(monkeypatch, reranker):
    """Without a version, the library takes the newest files, so the owner of the model could change the app."""
    from app.guardrails import security
    from app.retrieval.embeddings import ModelRegistry

    loaded = {}

    class Detector:
        @staticmethod
        def from_pretrained(name, revision=None):
            loaded[name] = revision
            return object()

    def embeddings(model_name, model_kwargs):
        loaded[model_name] = model_kwargs["revision"]

    # Stand-ins for the whole libraries, because CI does not install them
    libraries = {
        "langchain_huggingface": {"HuggingFaceEmbeddings": embeddings},
        "sentence_transformers": {"CrossEncoder": Detector.from_pretrained},
        "gliner": {"GLiNER": Detector},
        "huggingface_hub": {"hf_hub_download": lambda name, file, revision=None: Detector.from_pretrained(name, revision) and file},
        "onnxruntime": {"InferenceSession": lambda file, providers: object()},
        "tokenizers": {"Tokenizer": SimpleNamespace(from_file=lambda file: SimpleNamespace(enable_truncation=lambda longest: None, no_padding=lambda: None))},
    }
    for name, content in libraries.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**content))
    monkeypatch.setattr(settings, "enable_gliner_pii", True)
    monkeypatch.setattr(settings, "reranker", reranker)
    monkeypatch.setattr(ModelRegistry, "reranker_gate", ModelRegistry.reranker_gate.__class__())
    for field in ("_embeddings", "_reranker"):
        monkeypatch.setattr(ModelRegistry, field, None)
    for field in ("_embeddings_backend", "_reranker_backend"):
        monkeypatch.setattr(ModelRegistry, field, "uninitialized")
    for field, value in (("_model", None), ("_loaded_model_name", None), ("_backend_status", "uninitialized")):
        monkeypatch.setattr(security._GlinerPIIRegistry, field, value)

    ModelRegistry.get_embeddings(), ModelRegistry.get_reranker()
    security._GlinerPIIRegistry.get_model()
    assert ModelRegistry._reranker_backend.startswith({"onnx": "ONNX", "cross-encoder": "CrossEncoder"}[reranker])
    names = (settings.embedding_model, settings.reranker_model, settings.pii_model_name)
    assert loaded == {name: supply_chain.model(name)["revision"] for name in names}


def test_an_own_model_still_loads_but_the_log_says_that_its_version_is_open(capsys):
    assert supply_chain.pinned_revision("acme/own-model") is None
    assert "acme/own-model" in capsys.readouterr().err


def test_training_uses_the_same_versions():
    from finetuning import grader, reranker

    for config in (grader.CONFIG, reranker.CONFIG):
        assert supply_chain.model(config["model"])["revision"] == config["revision"]


def test_the_list_is_up_to_date(bill):
    """Models, data, containers and direct packages come from the files that the app really uses."""
    assert supply_chain.differences(bill, ROOT) == []


def test_a_change_without_a_new_list_is_noticed(bill):
    older = json.loads(json.dumps(bill))
    parts(older, "library")["torch"]["version"] = "1.0"
    parts(older, "machine-learning-model")["qwen3:4b"]["version"] = "0" * 64
    older["components"] = [part for part in older["components"] if part["name"] != "sp800-61r3"]
    text = " ".join(supply_chain.differences(older, ROOT))
    assert "torch" in text and "qwen3:4b" in text and "sp800-61r3" in text


def test_new_models_come_into_the_list_without_a_new_list_of_packages(bill):
    """The packages need reports of pip from a container. A model that only a study uses does not change them."""
    older = json.loads(json.dumps(bill))
    older["components"] = [part for part in older["components"] if part["name"] != "BAAI/bge-small-en-v1.5"]
    parts(older, "machine-learning-model")["qwen3:4b"]["version"] = "0" * 64
    renewed = supply_chain.with_models(older, "2026-01-01T00:00:00Z")
    assert renewed["components"] == bill["components"] and renewed["metadata"]["timestamp"] == "2026-01-01T00:00:00Z"


def test_the_list_has_the_indirect_packages_too_each_with_a_hash_and_a_licence(bill):
    libraries = parts(bill, "library")
    direct = supply_chain.required_packages(ROOT)
    assert len(libraries) > 2 * len(dict(direct)), "most packages come in through other packages"
    for name, part in libraries.items():
        assert part["purl"] == f"pkg:pypi/{name}@{part['version']}" and part["properties"], name
        assert SHA256.match(part["hashes"][0]["content"]), name
    without = [name for name, part in libraries.items() if not part.get("licenses")]
    assert without == ["cuda-toolkit"], "say so in the report if a package names no licence"


def test_a_licence_outside_of_the_public_list_is_not_given_as_one():
    """The official schema of CycloneDX refused the first version of the list for this."""
    assert supply_chain._licences("MIT") == [{"license": {"id": "MIT"}}]
    for text in ("LicenseRef-NVIDIA-Proprietary", "MIT OR Apache-2.0"):
        assert supply_chain._licences(text) == [{"expression": text}]


def test_the_form_is_cyclonedx(bill):
    assert (bill["bomFormat"], bill["specVersion"]) == ("CycloneDX", "1.7")
    refs = [part["bom-ref"] for part in bill["components"]]
    assert len(refs) == len(set(refs))
    for part in bill["components"]:
        assert ("modelCard" in part) == (part["type"] == "machine-learning-model"), "the format allows it only there"


def test_a_changed_model_file_is_noticed(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    good = {"model.safetensors": "9b9ad1a4f9a4a2e5a2a1a3e1c4a1d6a0c0b1f5b5b3f7a7b8f8c9d9e0f0a1b2c3"}
    assert supply_chain.changed_files(tmp_path, good) == ["model.safetensors"]
    assert supply_chain.changed_files(tmp_path, {"model.safetensors": supply_chain.file_hash(tmp_path / "model.safetensors")}) == []
    assert supply_chain.changed_files(tmp_path, {"other.bin": "0" * 64}) == [], "a file that is not on this computer is not changed"


def test_known_weaknesses_are_counted_once_and_name_the_repair(bill):
    """The public database has the same weakness under several numbers."""

    def answer(url, payload=None):
        if payload is not None:
            names = [query["package"]["name"] for query in payload["queries"]]
            return {"results": [{"vulns": [{"id": "GHSA-1"}, {"id": "PYSEC-1"}]} if name == "torch" else {} for name in names]}
        other = "PYSEC-1" if url.endswith("GHSA-1") else "GHSA-1"
        return {
            "id": url.rsplit("/", 1)[1],
            "aliases": ["CVE-2026-1", other],
            "summary": "Runs code",
            "database_specific": {"severity": "HIGH"},
            "affected": [
                {"ranges": [{"type": "GIT", "events": [{"fixed": "506b3fa"}]}]},
                {"ranges": [{"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "9.9"}]}]},
            ],
        }

    (found,) = supply_chain.weaknesses(bill, ask=answer)
    assert found["package"] == "torch" and found["name"] == "CVE-2026-1" and found["severity"] == "HIGH" and found["repaired_in"] == ["9.9"]
