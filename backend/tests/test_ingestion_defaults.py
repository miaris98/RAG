"""Two options for adding documents did not help in our own tests (docs/BASELINE.md), so every way in leaves them off."""

import importlib.util
import inspect
import sys
from pathlib import Path

import pytest
from api_client import signed_client
from test_phase2_agent import small_models  # noqa: F401
from test_todo_late_chunking_and_pdf_parser import _build_minimal_pdf

import main
from app.ingestion.pipeline import ingestion_pipeline
from app.models import DocumentInput
from app.retrieval.hybrid import retrieval_engine

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
PDF = _build_minimal_pdf(["Quarterly Report of the Greenhouse", "The greenhouse of Helsinki grows one plant."])


@pytest.fixture
def client():
    retrieval_engine.clear()
    yield signed_client(main.app)
    retrieval_engine.clear()


def test_a_text_and_a_pdf_are_stored_in_the_same_way(client):
    text = client.post("/ingest", json={"title": "Text", "content": "The greenhouse of Helsinki grows one plant."})
    file = client.post("/ingest/pdf", files={"file": ("report.pdf", PDF, "application/pdf")}, data={"title": "File"})
    for way, reply in (("/ingest", text.json()), ("/ingest/pdf", file.json())):
        assert reply["contextual_enrichment_enabled"] is False, way
        assert reply["late_chunking_enabled"] is False, way


def test_the_function_for_pdfs_has_the_defaults_of_the_model():
    options = inspect.signature(ingestion_pipeline.ingest_pdf).parameters
    for name in ("enable_contextual_enrichment", "enable_late_chunking"):
        assert options[name].default is DocumentInput.model_fields[name].default is False


def test_both_boxes_of_the_web_ui_start_empty_and_name_what_they_do(monkeypatch):
    monkeypatch.syspath_prepend(str(FRONTEND))
    spec = importlib.util.spec_from_file_location("studio_frontend_defaults", FRONTEND / "app.py")
    ui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui)
    boxes = {block.label: block.value for block in ui.demo.blocks.values() if type(block).__name__ == "Checkbox"}
    assert boxes["Add a summary of the document to each passage"] is False
    assert boxes["Mix the beginning of the document into each vector"] is False
    assert not [label for label in boxes if "Late Chunking" in label], "that is another method"
