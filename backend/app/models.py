"""Pydantic data contracts for ingestion, RBAC, hybrid/graph retrieval, agent traces, and evaluation."""

from datetime import date, datetime, time, timezone
from typing import Annotated, Any, Dict, List, Literal, Optional, Sequence
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictBool

from app.config import settings


ChunkingStrategy = Literal["parent_child", "contextual_recursive", "fixed"]
RetrievalMode = Literal["dense", "sparse", "hybrid_rrf", "hybrid_rerank", "hybrid_graph_rerank"]


def at_least_one_reader(roles: Sequence[str]) -> List[str]:
    """An empty list could mean "nobody" or "everybody", so it is refused."""
    readers = [role.strip().lower() for role in roles if role and role.strip()]
    if not readers:
        raise ValueError("Name at least one role that may read the document. 'public' means everybody.")
    return readers


Readers = Annotated[List[str], AfterValidator(at_least_one_reader)]


def point_in_time(text: Optional[str]) -> Optional[str]:
    """One spelling for each moment, in UTC. A date means its last moment, and today means now."""
    if text is None:
        return None
    if not settings.document_history:
        raise ValueError("This server keeps no old versions, so as_of does not work without DOCUMENT_HISTORY=true.")
    now = datetime.now(timezone.utc)
    try:
        try:
            day = date.fromisoformat(text)
            moment = now if day == now.date() else datetime.combine(day, time.max, timezone.utc)
        except ValueError:
            moment = datetime.fromisoformat(text)
            moment = moment.replace(tzinfo=moment.tzinfo or timezone.utc).astimezone(timezone.utc)
    except (ValueError, OverflowError):
        raise ValueError("as_of must be a date or time in ISO 8601, such as 2026-03-31T09:00:00Z.") from None
    if moment > now:
        raise ValueError("as_of lies in the future, and nobody knows the documents of the future.")
    return moment.isoformat()


AsOf = Annotated[Optional[str], AfterValidator(point_in_time)]


class DocumentInput(BaseModel):
    """Input payload for document ingestion (backward-compatible with legacy {'content': '...'})."""

    content: str = Field(..., description="Raw document text to chunk and index.")
    title: str = Field(default="Untitled Document", description="Human-readable document title.")
    source: str = Field(default="manual_input", description="Origin URI, filename, or system identifier.")
    chunking_strategy: ChunkingStrategy = Field(
        default="parent_child",
        description="Chunking strategy: 'parent_child' (Small-to-Big), 'contextual_recursive', or 'fixed'.",
    )
    tenant_id: str = Field(default="default", description="Multi-tenant isolation namespace.")
    access_roles: Readers = Field(
        default_factory=lambda: ["public"],
        description="Roles authorized to retrieve chunks from this document.",
    )
    apply_guardrails: bool = Field(
        default=True,
        description="Run PII redaction and indirect prompt injection sanitization before indexing.",
    )
    pii_policy: Optional[Literal["contact_and_secrets", "full_anonymization"]] = Field(
        default=None,
        description="PII redaction policy: 'contact_and_secrets' (preserves names/orgs for RAG search) or 'full_anonymization'.",
    )
    retention_days: int = Field(default=90, ge=1, le=3650, description="GDPR data retention TTL in days.")
    lawful_basis: str = Field(default="legitimate_interest", description="GDPR Article 6 lawful basis.")
    version: int = Field(default=1, ge=1, description="Document version for precedence ranking.")
    updated_at: Optional[float] = Field(
        default=None,
        description="Optional UNIX epoch timestamp of the document (defaults to now). Questions with `as_of` use it.",
    )
    enable_contextual_enrichment: bool = Field(
        default=False,
        description="Prepend Anthropic-style document-level contextual summary prefix to each chunk.",
    )
    use_llm_contextualizer: bool = Field(
        default=False,
        description="When contextual enrichment is enabled, attempt local Ollama LLM prefixing with extractive fallback.",
    )
    enable_late_chunking: bool = Field(
        default=False,
        description="Perplexity-style Late Chunking: blend full-document boundary embedding into each chunk vector.",
    )
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Optional custom metadata tags.")


class CDCEventRequest(BaseModel):
    """Shopify/Notion-style Change Data Capture (CDC) webhook event for incremental upserts & deletes."""

    external_id: str = Field(..., min_length=1, max_length=200, description="Stable upstream record ID.")
    action: Literal["upsert", "delete"] = Field(default="upsert")
    content: str = Field(default="", description="Updated document content (required for upsert).")
    title: str = Field(default="CDC Document")
    source: str = Field(default="cdc_webhook")
    chunking_strategy: ChunkingStrategy = Field(default="parent_child")
    tenant_id: str = Field(default="default")
    access_roles: Readers = Field(default_factory=lambda: ["public"])
    version: int = Field(default=1, ge=1)
    updated_at: Optional[float] = Field(default=None)
    enable_contextual_enrichment: bool = Field(default=False)
    metadata: Optional[Dict[str, Any]] = Field(default=None)


class UserFeedbackRequest(BaseModel):
    """Zendesk-style user thumbs-up/down feedback payload tied to a RAG query/trace."""

    rating: Literal["up", "down"]
    query: str = Field(..., min_length=1, max_length=1000)
    trace_id: Optional[str] = Field(default=None)
    chunk_ids: List[str] = Field(default_factory=list)
    user_roles: List[str] = Field(default_factory=lambda: ["public"])
    comment: str = Field(default="", max_length=1000)


class ChunkRecord(BaseModel):
    """Canonical representation of an indexed chunk across Milvus, BM25, and Entity Graph."""

    chunk_id: str
    doc_id: str
    parent_id: str
    title: str
    source: str
    section: str = "General"
    tenant_id: str = "default"
    access_roles: List[str] = Field(default_factory=lambda: ["public"])
    content: str  # Child chunk text (with contextual header) used for retrieval
    parent_content: str  # Expanded parent context window passed to the LLM
    chunk_index: int = 0
    token_estimate: int = 0
    chunking_strategy: str = "parent_child"
    entities: List[str] = Field(default_factory=list)
    semantic_id: str = ""
    shard_id: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A candidate chunk scored by Dense, Sparse (BM25), Entity Graph, RRF, and Cross-Encoder stages."""

    chunk_id: str
    doc_id: str
    parent_id: str
    title: str
    source: str
    section: str = "General"
    tenant_id: str = "default"
    access_roles: List[str] = Field(default_factory=lambda: ["public"])
    content: str
    parent_content: str
    dense_rank: Optional[int] = None
    dense_score: Optional[float] = None
    sparse_rank: Optional[int] = None
    sparse_score: Optional[float] = None
    graph_rank: Optional[int] = None
    graph_score: Optional[float] = None
    rrf_score: float = 0.0
    rerank_logit: Optional[float] = None
    calibrated_prob: float = 0.0
    is_relevant: bool = True
    matched_terms: List[str] = Field(default_factory=list)
    matched_entities: List[str] = Field(default_factory=list)
    rrf_breakdown: Dict[str, float] = Field(default_factory=dict)
    # Both are always 1: the app has no bonus for new documents or high version numbers, see evals/reports/bonuses-dev.md
    freshness_boost: float = 1.0
    version_boost: float = 1.0
    semantic_id: str = ""
    shard_id: str = ""
    prompt_position: Optional[int] = None


class CitationItem(BaseModel):
    """Structured inline citation linking generated claims back to exact retrieved evidence."""

    ref_id: str
    doc_id: str
    chunk_id: str
    title: str
    source: str
    section: str = "General"
    calibrated_prob: float = 0.0
    supporting_quote: str = ""
    matched_terms: List[str] = Field(default_factory=list)
    matched_entities: List[str] = Field(default_factory=list)


class QueryInput(BaseModel):
    """Input payload for RAG query jobs (backward-compatible with legacy {'text': '...'})."""

    text: str = Field(..., description="User question or information request.")
    retrieval_mode: RetrievalMode = Field(
        default="hybrid_graph_rerank",
        description="Retrieval pipeline mode: 'dense', 'sparse', 'hybrid_rrf', 'hybrid_rerank', or 'hybrid_graph_rerank'.",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of final chunks to pass to generation.")
    tenant_id: str = Field(default="default", description="Multi-tenant isolation namespace.")
    user_roles: List[str] = Field(
        default_factory=lambda: ["public"],
        description="Caller RBAC roles used for pre-filtered retrieval.",
    )
    enable_query_expansion: bool = Field(
        default=True,
        description="Use Adaptive Query Router (Lexical / HyDE / Multi-Hop Decomposition).",
    )
    enable_web_search: bool = Field(
        default=True,
        description="Allow a DuckDuckGo search if the documents do not hold enough evidence.",
    )
    enable_self_rag: bool = Field(
        default=True,
        description="Run post-generation faithfulness & citation verification.",
    )
    enable_semantic_cache: bool = Field(
        default=True,
        description="Check role-scoped Semantic Query Cache before executing pipeline.",
    )
    enable_guardrails: bool = Field(
        default=True,
        description="Run PII redaction & prompt injection defense on incoming query.",
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session ID for multi-turn conversational memory & coreference resolution.",
    )
    user_key: Optional[str] = Field(
        default=None,
        max_length=200,
        description="A stable id of the user, for A/B tests only. Send a pseudonym, not a name. Without it, the "
        "question takes part in no test.",
    )
    as_of: AsOf = Field(
        default=None,
        description="Answer from the documents as they were at this time, in ISO 8601, such as 2026-03-31 (the end of "
        "that day in UTC) or 2026-03-31T09:00:00+02:00. Needs DOCUMENT_HISTORY=true. Without it: the current versions.",
    )
    max_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Maximum cyclic Self-RAG retry loops if faithfulness falls below threshold.",
    )
    time_budget_ms: Optional[int] = Field(
        default=None,
        ge=200,
        le=600_000,
        description="Answer within this time. Steps that take too long are given up, and `trace.skipped_steps` names "
        "them. Without it: TIME_BUDGET_MS of the server, or no limit. In a queue, the time starts with the work.",
    )


class RetrieveDebugRequest(BaseModel):
    """Direct retrieval debugging request without LLM generation."""

    query: str
    retrieval_mode: RetrievalMode = "hybrid_graph_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    tenant_id: str = "default"
    user_roles: List[str] = Field(default_factory=lambda: ["public"])
    semantic_id_prefix: Optional[str] = Field(
        default=None,
        description="Optional Spotify-style hierarchical Semantic ID prefix filter (e.g. 'sem.payments').",
    )
    as_of: AsOf = Field(
        default=None,
        description="Answer from the documents as they were at this time, in ISO 8601, such as 2026-03-31 (the end of "
        "that day in UTC) or 2026-03-31T09:00:00+02:00. Needs DOCUMENT_HISTORY=true. Without it: the current versions.",
    )


class PipelineTrace(BaseModel):
    """End-to-end observability telemetry attached to every completed RAG job."""

    trace_id: Optional[str] = None
    original_query: str
    query_route: str = "standard"
    expanded_queries: List[str] = Field(default_factory=list)
    retrieval_mode: str = "hybrid_graph_rerank"
    tenant_id: str = "default"
    user_roles: List[str] = Field(default_factory=list)
    as_of: Optional[str] = Field(default=None, description="The answer holds for this time. Null: for now.")
    cache_hit: bool = False
    guardrail_flags: List[str] = Field(default_factory=list)
    candidates_retrieved_count: int = 0
    relevant_chunks_count: int = 0
    crag_decision: str = "sufficient"
    self_rag_verdict: str = "grounded"
    faithfulness_score: float = 1.0
    citation_count: int = 0
    checked_sentences: Optional[int] = Field(default=None, description="Null if SENTENCE_CHECK is off or failed.")
    unproven_sentences: List[Dict[str, Any]] = Field(
        default_factory=list, description="A hint and no proof of an error: about half of them are fine."
    )
    disagreements: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Passages that state different values. Null if DISAGREEMENT_CHECK is off or failed. Only a hint.",
    )
    ask_back: Optional[Dict[str, Any]] = Field(
        default=None, description="The `reason` and the `choices` if the app asked back instead of answering (ASK_BACK)."
    )
    open_parts: Optional[List[str]] = Field(
        default=None,
        description="Parts of the question for which nothing was found. Null if OPEN_PARTS is off or failed. Only a hint.",
    )
    retry_count: int = 0
    critique_history: List[str] = Field(default_factory=list)
    session_id: Optional[str] = None
    stage_latencies_ms: Dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0
    time_budget_ms: Optional[int] = None
    skipped_steps: List[str] = Field(default_factory=list, description="Given up, because the time ran out.")
    degraded: List[str] = Field(
        default_factory=list,
        description="What did not work, so the answer is worse than usual and is not kept: model_failed, model_off, model_busy, documents_missing.",
    )
    model_wait_ms: Optional[float] = Field(default=None, description="From asking the language model to its first word.")
    first_token_ms: Optional[float] = Field(
        default=None, description="From the question to the first word of the language model. The user gets it at the end."
    )
    tokens_per_second: Optional[float] = Field(default=None, description="How fast the model wrote after its first word.")
    tokens_in: int = 0
    tokens_out: int = 0
    llm_model: str = ""
    cost: Optional[float] = Field(default=None, description="Price of the tokens. Null if it is not known.")
    cost_currency: str = ""
    prompts: Dict[str, str] = Field(default_factory=dict, description="Version and fingerprint of each prompt.")
    experiment: Optional[Dict[str, str]] = None
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    retrieval_funnel: Dict[str, Any] = Field(default_factory=dict)
    citations: List[CitationItem] = Field(default_factory=list)
    waterfall_markdown: str = ""
    web_search_triggered: bool = False
    web_snippets_preview: str = ""


class EvaluationRequest(BaseModel):
    """Configuration for running the RAG retrieval & grounding ablation suite."""

    top_k: int = Field(default=3, ge=1, le=10)
    modes: List[RetrievalMode] = Field(
        default_factory=lambda: ["dense", "sparse", "hybrid_rrf", "hybrid_rerank", "hybrid_graph_rerank"]
    )
    seed_golden_corpus: bool = Field(
        default=True,
        description="Ensure the golden technical benchmark documents are indexed before evaluating.",
    )
    enable_judge_eval: bool = Field(
        default=False,
        description="Also check the answers: support, invented sources, and 4 written examples. With fixed rules, unless use_llm_judge is on.",
    )
    use_llm_judge: bool = Field(
        default=False,
        description="Blend local Ollama judge scores when reachable (falls back cleanly to deterministic rubric).",
    )


class StructuredQueryRequest(BaseModel):
    """DoorDash Inverted RAG + Ramp Rule-Grounded Structured JSON query request."""

    text: str = Field(..., min_length=1, max_length=2000)
    allowed_labels: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Constrained taxonomy enum values permitted for classification_label.",
    )
    retrieval_mode: RetrievalMode = Field(default="hybrid_graph_rerank")
    top_k: int = Field(default=5, ge=1, le=20)
    tenant_id: str = Field(default="default")
    user_roles: List[str] = Field(default_factory=lambda: ["public"])


class StructuredQueryResponse(BaseModel):
    """Strictly typed Pydantic response constraining classification to allowed_labels with verifiable rules."""

    classification_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    candidate_label_scores: Dict[str, float]
    rationale: str
    verifiable_rules_matched: List[str] = Field(default_factory=list)
    extracted_entities: List[str] = Field(default_factory=list)
    citations: List[CitationItem] = Field(default_factory=list)
    audit_event_hash: str


class PrewarmCacheRequest(BaseModel):
    """#22 Instacart offline head-query cache pre-warming request."""

    queries: List[str] = Field(
        default_factory=lambda: [
            "What triggers ERR_LEDGER_9042 and what is the remediation command?",
            "What is the p95 retrieval latency SLO and maximum unfaithfulness rate for production RAG?",
            "Which MinIO bucket and encryption cipher store transaction audit embeddings?",
        ],
        min_length=1,
        max_length=50,
    )
    tenant_id: str = Field(default="default")
    user_roles: List[str] = Field(default_factory=lambda: ["public"])
    retrieval_mode: RetrievalMode = Field(default="hybrid_graph_rerank")
    top_k: int = Field(default=5, ge=1, le=20)


class SQLQueryRequest(BaseModel):
    """#25 Agoda OpsBot read-only SQL query payload."""

    sql: str = Field(..., min_length=6, max_length=1000, description="Read-only SELECT SQL query.")


class AgentQueryRequest(BaseModel):
    """A question for the tool-calling agent. Roles are not accepted here: they come from the signed token."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=2, max_length=2000)
    session_id: Optional[str] = Field(default=None, max_length=64, description="Continues a session of the same user.")
    enable_web_search: bool = Field(default=True)


class AgentApprovalRequest(BaseModel):
    """A person's decision on the one action that the agent waits for."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., max_length=64)
    approval_id: str = Field(..., max_length=100, description="The id of the action that was shown to the person.")
    approved: StrictBool


class OrchestrateRequest(BaseModel):
    """P3.3 Multi-Agent Supervisor request dispatching parallel Specialist Subagents."""

    query: str = Field(..., min_length=1, max_length=2000)
    tenant_id: str = Field(default="default")
    user_roles: List[str] = Field(default_factory=lambda: ["public"])
    retrieval_mode: RetrievalMode = Field(default="hybrid_graph_rerank")
    top_k: int = Field(default=5, ge=1, le=20)
    enable_web_search: bool = Field(default=False)
    force_all_subagents: bool = Field(default=False)
    allowed_labels: Optional[List[str]] = Field(default=None)


class SubagentResult(BaseModel):
    """Execution telemetry and output summary from a single least-privilege Specialist Subagent."""

    agent_id: str
    role: str
    status: str
    latency_ms: float
    tools_used: List[str] = Field(default_factory=list)
    summary: str
    output_preview: str = ""


class OrchestrateResponse(BaseModel):
    """Structured multi-agent supervisor synthesis, compliance audit, and trace waterfall."""

    query: str
    final_answer: str
    subagent_results: List[SubagentResult] = Field(default_factory=list)
    citations: List[CitationItem] = Field(default_factory=list)
    compliance_audit: Dict[str, Any] = Field(default_factory=dict)
    trace_id: str
    waterfall_markdown: str
    total_latency_ms: float
    audit_event_hash: str


class ServiceRegistrationRequest(BaseModel):
    """P4.2 Dynamic Service Discovery registration payload."""

    service_name: str = Field(..., min_length=1, max_length=100)
    instance_id: str = Field(..., min_length=1, max_length=100)
    host: str = Field(..., min_length=1, max_length=200)
    port: int = Field(..., ge=1, le=65535)
    ttl_sec: float = Field(default=30.0, ge=0.01, le=86400.0)
    version: str = Field(default="1.0.0", max_length=40)
    metadata: Optional[Dict[str, Any]] = Field(default=None)


class ServiceTokenRequest(BaseModel):
    """P4.4 Zero Trust short-lived service-to-service JWT issuance request."""

    subject: str = Field(..., min_length=1, max_length=100)
    audience: str = Field(default="rag-gateway-api", min_length=1, max_length=100)
    roles: List[str] = Field(default_factory=lambda: ["public"])
    ttl_sec: float = Field(default=120.0, gt=0.0, le=300.0)


class FeatureFlagUpdateRequest(BaseModel):
    """P4.5 Progressive Delivery Canary percentage & Blue-Green release track update payload."""

    flag_name: str = Field(..., min_length=1, max_length=100)
    enabled: bool = Field(default=True)
    rollout_percentage: int = Field(default=100, ge=0, le=100)
    description: Optional[str] = Field(default=None, max_length=300)
    active_release_track: Optional[str] = Field(default=None, max_length=20)


class EmbeddingMoveRequest(BaseModel):
    """One step of the move to another embedding model, see retrieval/model_move.py."""

    step: Literal["begin", "switch", "finish"]
    model: str = Field(default="", max_length=200, description="Only for `begin`: a name from model_versions.json.")


class ChaosConfigRequest(BaseModel):
    """P4.5 Gated Chaos Engineering fault injection configuration."""

    enabled: bool = Field(default=False)
    target: str = Field(default="ollama", min_length=1, max_length=50)
    mode: str = Field(default="failure", min_length=1, max_length=20)
    failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: int = Field(default=0, ge=0, le=10000)
