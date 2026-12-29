"""The order of the prompt (#12), and answers that are prepared for frequent questions (#22)."""

import os

from api_client import signed_client

from main import app
from app.agent.graph import execute_rag_pipeline
from app.agent.nodes import answer_prompt
from app.ingestion.pipeline import ingestion_pipeline
from app.models import QueryInput
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.semantic_cache import semantic_cache


client = signed_client(app)


def test_two_questions_about_the_same_documents_share_the_beginning_of_the_prompt():
    """A model server can only use its work again up to the first difference, so the question comes last."""
    documents = ["[Doc 1] ERR_LEDGER_9042 occurs when the quorum lease expires."]
    one, two = (answer_prompt(documents, question) for question in ("What triggers it?", "How is it repaired?"))
    same = os.path.commonprefix([one, two])
    assert documents[0] in same and same.rstrip().endswith("USER QUESTION:")


def test_instacart_head_query_cache_prewarming_serves_subsequent_head_queries_from_cache(working_model):
    """#22 Instacart: POST /cache/prewarm warms semantic_cache so subsequent live queries get instant cache_hit=True."""
    retrieval_engine.clear()
    semantic_cache.clear()
    ingestion_pipeline.ingest_sample_corpus(strategy="parent_child")

    head_queries = [
        "What triggers ERR_LEDGER_9042 and what is the remediation command?",
        "What is the p95 retrieval latency SLO for production RAG?",
    ]
    resp = client.post(
        "/cache/prewarm",
        json={
            "queries": head_queries,
            "tenant_id": "default",
            "user_roles": ["public", "engineering"],
            "retrieval_mode": "hybrid_graph_rerank",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert data["prewarmed_count"] == 2

    # Subsequent live execution of the head query must hit semantic_cache immediately
    live_out = execute_rag_pipeline(
        QueryInput(
            text=head_queries[0],
            tenant_id="default",
            user_roles=["public", "engineering"],
            retrieval_mode="hybrid_graph_rerank",
            enable_web_search=False,
            enable_semantic_cache=True,
        )
    )
    assert live_out["trace"]["cache_hit"] is True

    c_stats = client.get("/cache/stats")
    assert c_stats.status_code == 200
    assert "semantic_cache" in c_stats.json()
