"""Phase 1: the same question gives the same ranking in every process, or an evaluation cannot be repeated."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RANK_TIED_CHUNKS = """
from app.retrieval.entity_graph import EntityKnowledgeGraph
graph = EntityKnowledgeGraph()
for number in range(14):
    graph.add_chunk(f"chk_{number:02}", f"ERR_LEDGER_9042 is logged with ERR_OTHER_{number}")
print([chunk for chunk, _ in graph.score_chunks(["What is ERR_LEDGER_9042?"], top_k=10)])
"""


def test_graph_search_orders_ties_the_same_way_in_every_process():
    outputs = set()
    for seed in ("0", "1", "2"):
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "backend"), "PYTHONHASHSEED": seed}
        result = subprocess.run([sys.executable, "-c", RANK_TIED_CHUNKS], capture_output=True, text=True, env=env, timeout=120)
        assert result.returncode == 0, result.stderr
        outputs.add(result.stdout)
    assert len(outputs) == 1


def test_evaluation_runs_use_a_fixed_hash_seed():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import evaluate

    assert evaluate.REPEATABLE["PYTHONHASHSEED"] == "0"


def test_a_text_that_a_document_repeats_counts_once():
    """Its passages get the same id. The index held such a passage twice, so its words seemed less rare than they are."""
    from app.models import ChunkRecord
    from app.retrieval.hybrid import HybridRetrievalEngine

    names = {"doc_id": "doc_forms", "parent_id": "par_1", "title": "Forms", "source": "forms.pdf", "section": "All"}
    more = {"chunk_index": 0, "token_estimate": 5, "tenant_id": "forms", "access_roles": ["public"]}
    texts = [("chk_same", "Sign the penguin form."), ("chk_same", "Sign the penguin form."), ("chk_other", "Close the door.")]
    engine = HybridRetrievalEngine()
    chunks = [ChunkRecord(chunk_id=key, content=text, parent_content=text, **names, **more) for key, text in texts]
    try:
        assert engine.add_chunks(chunks) == (2, 1)
        assert engine._index.order == ["chk_same", "chk_other"] and engine.stats()["total_chunks"] == 2
    finally:
        engine.delete_by_doc_id("doc_forms")
