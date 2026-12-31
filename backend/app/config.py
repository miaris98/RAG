"""Centralized configuration for the Staff RAG Engine.

Fixes the legacy bug where OLLAMA_BASE_URL was defined from the environment
but ignored in favor of a hardcoded 'http://host.docker.internal:11434/v1'.
"""

import os
from dataclasses import dataclass, field


@dataclass
class RAGSettings:
    """Environment-backed configuration for all RAG pipeline stages."""

    # Infrastructure endpoints
    rabbitmq_host: str = field(default_factory=lambda: os.getenv("RABBITMQ_HOST", "127.0.0.1"))
    rabbitmq_port: int = field(default_factory=lambda: int(os.getenv("RABBITMQ_PORT", "5672")))
    rabbitmq_queue: str = field(default_factory=lambda: os.getenv("RABBITMQ_QUEUE", "rag_jobs"))
    rabbitmq_dlq: str = field(default_factory=lambda: os.getenv("RABBITMQ_DLQ", "rag_jobs_dlq"))
    async_fallback_on_broker_down: bool = field(
        default_factory=lambda: os.getenv("ASYNC_FALLBACK_ON_BROKER_DOWN", "true").lower() == "true"
    )

    milvus_host: str = field(default_factory=lambda: os.getenv("MILVUS_HOST", "127.0.0.1"))
    milvus_port: str = field(default_factory=lambda: os.getenv("MILVUS_PORT", "19530"))
    milvus_collection: str = field(default_factory=lambda: os.getenv("MILVUS_COLLECTION", "rag_documents"))
    # "memory": this process holds all passages, and Milvus a copy. It also works without Milvus, but only for one process.
    # "milvus": only Milvus holds them, so any number of processes finds the same. See retrieval/shared.py
    passages_in: str = field(default_factory=lambda: os.getenv("PASSAGES_IN", "").strip().lower() or "memory")
    processes: int = field(default_factory=lambda: int(os.getenv("WEB_CONCURRENCY") or 1))  # uvicorn reads it too
    # Where the processes keep what all of them must know, such as used tokens. Empty: in the memory. See shared_state.py
    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "").strip(), repr=False)  # it can hold a password

    # LLM & Model Configuration (100% local Ollama by default, OpenAI-compatible override)
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "ollama"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "llama3.1"))
    llm_temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.0")))

    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    # "onnx" is the fast one. "cross-encoder" runs the same model with PyTorch. "none" sorts the passages by shared words
    # and by their places in the first searches, and loads no model
    reranker: str = field(default_factory=lambda: os.getenv("RERANKER") or "onnx")
    # At most four questions use the language model at once, and eight more wait at most this long for a place
    llm_wait_seconds: float = field(default_factory=lambda: float(os.getenv("LLM_WAIT_SECONDS") or 20))
    # A saved answer is thrown away after this time, even if nothing seems to have changed. 0: never
    cache_max_age_hours: float = field(default_factory=lambda: float(os.getenv("CACHE_MAX_AGE_HOURS") or 24))
    # No passage, no page of the web and nothing from the database: the app says so itself and does not ask the model
    refuse_without_evidence: bool = field(default_factory=lambda: os.getenv("REFUSE_WITHOUT_EVIDENCE", "true").lower() != "false")
    # A question that waited this long for its turn keeps the order of the first searches. 0: it waits
    reranker_wait_ms: int = field(default_factory=lambda: int(os.getenv("RERANKER_WAIT_MS") or 1000))
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )

    # Chunking Hyperparameters
    parent_chunk_size: int = field(default_factory=lambda: int(os.getenv("PARENT_CHUNK_SIZE", "1200")))
    parent_chunk_overlap: int = field(default_factory=lambda: int(os.getenv("PARENT_CHUNK_OVERLAP", "200")))
    child_chunk_size: int = field(default_factory=lambda: int(os.getenv("CHILD_CHUNK_SIZE", "380")))
    child_chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHILD_CHUNK_OVERLAP", "60")))

    # Retrieval & Reranking Hyperparameters
    retrieval_top_k_dense: int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K_DENSE", "10")))
    retrieval_top_k_sparse: int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K_SPARSE", "10")))
    rerank_top_k: int = field(default_factory=lambda: int(os.getenv("RERANK_TOP_K", "5")))
    rrf_k: int = field(default_factory=lambda: int(os.getenv("RRF_K", "60")))
    dense_weight: float = field(default_factory=lambda: float(os.getenv("DENSE_WEIGHT", "1.0")))
    sparse_weight: float = field(default_factory=lambda: float(os.getenv("SPARSE_WEIGHT", "1.0")))
    relevance_threshold: float = field(default_factory=lambda: float(os.getenv("RELEVANCE_THRESHOLD", "0.25")))
    # Also searches with typing errors corrected, see retrieval/spelling.py and evals/reports/question-stability-dev.md
    correct_typos: bool = field(default_factory=lambda: os.getenv("CORRECT_TYPOS", "false").lower() == "true")
    # Adds the sentences that no cited passage proves to the trace, see guardrails/sentence_check.py
    sentence_check: bool = field(default_factory=lambda: os.getenv("SENTENCE_CHECK", "false").lower() == "true")
    # Tells the user if two passages state different values, see guardrails/disagreement.py
    disagreement_check: bool = field(default_factory=lambda: os.getenv("DISAGREEMENT_CHECK", "false").lower() == "true")
    # Milliseconds for one question if the caller sets no `time_budget_ms`. 0: no limit. See resilience/time_budget.py
    time_budget_ms: int = field(default_factory=lambda: int(os.getenv("TIME_BUDGET_MS") or "0"))

    # Tool-calling agent. A run that reaches a limit stops and says so.
    agent_max_steps: int = field(default_factory=lambda: int(os.getenv("AGENT_MAX_STEPS", "6")))
    agent_max_seconds: float = field(default_factory=lambda: float(os.getenv("AGENT_MAX_SECONDS", "120")))
    agent_max_tokens: int = field(default_factory=lambda: int(os.getenv("AGENT_MAX_TOKENS", "20000")))
    # Above this, old tool results leave the conversation. The tools and the reply need another 1,700 of 8,192 tokens.
    agent_context_tokens: int = field(default_factory=lambda: int(os.getenv("AGENT_CONTEXT_TOKENS", "5000")))
    # Erasures that Milvus has not done yet, see milvus_copy.py. It holds ids and no texts.
    erasures_db: str = field(default_factory=lambda: os.getenv("ERASURES_DB", "erasures.sqlite"))
    # Lets the agent keep a few facts about a signed-in user for later sessions, see agent/user_memory.py
    agent_memory: bool = field(default_factory=lambda: os.getenv("AGENT_MEMORY", "false").lower() == "true")
    agent_sessions_db: str = field(default_factory=lambda: os.getenv("AGENT_SESSIONS_DB", "agent_sessions.sqlite"))
    agent_session_days: float = field(default_factory=lambda: float(os.getenv("AGENT_SESSION_DAYS") or 30))
    agent_approval_hours: float = field(default_factory=lambda: float(os.getenv("AGENT_APPROVAL_HOURS") or 24))
    # Tells the agent's model what a document search can find. Titles are not listed automatically, because anyone
    # who can upload a document could then write into the instructions of the model.
    agent_documents: str = field(
        default_factory=lambda: os.getenv("AGENT_DOCUMENTS", "standards, security guidelines, policies and runbooks")
    )
    # The agent calls its tools through the MCP server at this address. It must be the one of this same API, because
    # erasing a document must also reach the agent's saved sessions. Empty: the agent calls the functions directly.
    agent_mcp_url: str = field(default_factory=lambda: os.getenv("AGENT_MCP_URL", ""))
    # Only these roles are offered tools that add or delete documents, by the agent and over MCP.
    agent_write_roles: frozenset = field(
        default_factory=lambda: frozenset(os.getenv("AGENT_WRITE_ROLES", "compliance,admin").split(","))
    )

    # The A/B test that runs now: the name of a plan in app/experiments/plans. Empty: no test.
    experiment: str = field(default_factory=lambda: os.getenv("EXPERIMENT", ""))
    experiments_db: str = field(default_factory=lambda: os.getenv("EXPERIMENTS_DB", "experiments.sqlite"))

    # Keeps badly rated questions as candidates for test questions, see evaluation/candidates.py. Off by default, because
    # it writes questions of users to the disk for a new purpose, and the operator has to decide that.
    feedback_candidates: bool = field(default_factory=lambda: os.getenv("FEEDBACK_CANDIDATES", "false").lower() == "true")
    feedback_candidates_db: str = field(
        default_factory=lambda: os.getenv("FEEDBACK_CANDIDATES_DB") or "feedback_candidates.sqlite"
    )
    candidate_days: float = field(default_factory=lambda: float(os.getenv("FEEDBACK_CANDIDATE_DAYS", "30")))

    # Own prices of models, in the form of app/observability/model_prices.json. Empty: only the built-in list.
    model_prices_file: str = field(default_factory=lambda: os.getenv("MODEL_PRICES_FILE", ""))

    # Monitoring. A judge rate above 0 sends that share of the answers to the judge model on the Ollama server.
    judge_sample_rate: float = field(default_factory=lambda: float(os.getenv("JUDGE_SAMPLE_RATE", "0")))
    monitor_reference_file: str = field(
        default_factory=lambda: os.getenv("MONITOR_REFERENCE_FILE", "monitor_reference.json")
    )

    # Guardrails & SOTA GLiNER-PII Settings
    enable_gliner_pii: bool = field(
        default_factory=lambda: os.getenv("ENABLE_GLINER_PII", "true").lower() == "true"
    )
    pii_model_name: str = field(
        default_factory=lambda: os.getenv("PII_MODEL_NAME", "urchade/gliner_multi_pii-v1")
    )
    pii_score_threshold: float = field(
        default_factory=lambda: float(os.getenv("PII_SCORE_THRESHOLD", "0.5"))
    )
    pii_redaction_policy: str = field(
        default_factory=lambda: os.getenv("PII_REDACTION_POLICY", "contact_and_secrets")
    )

    # Removes images from answers, and links whose address no source holds, see guardrails/output_links.py.
    clean_answer_links: bool = field(
        default_factory=lambda: os.getenv("CLEAN_ANSWER_LINKS", "true").lower() != "false"
    )

    # Keeps replaced versions of documents for questions with `as_of`, see retrieval/history.py. Off by default: a text
    # that somebody has corrected or taken back should not stay readable unless the operator wants that.
    document_history: bool = field(
        default_factory=lambda: os.getenv("DOCUMENT_HISTORY", "false").lower() == "true"
    )

    # What happens to a document with faults: off, warn or refuse, see ingestion/entry_check.py. The default only warns:
    # a rule can be wrong, and the documents that people add today must still enter tomorrow.
    document_check: str = field(default_factory=lambda: os.getenv("DOCUMENT_CHECK", "").strip().lower() or "warn")

    # Hidden marks that raise an alarm if a prompt or a restricted document leaks, see guardrails/canary.py.
    canary_marks: bool = field(default_factory=lambda: os.getenv("CANARY_MARKS", "false").lower() == "true")

    # Says below an answer which part of the question the documents do not answer, see guardrails/open_parts.py.
    open_parts: bool = field(default_factory=lambda: os.getenv("OPEN_PARTS", "false").lower() == "true")

    # Asks the user what they mean if a question has several meanings, see agent/ask_back.py.
    ask_back: bool = field(default_factory=lambda: os.getenv("ASK_BACK", "false").lower() == "true")

    # Marks the text of documents and web pages for the model: off, quoted or marked, see guardrails/spotlight.py.
    spotlight: str = field(default_factory=lambda: os.getenv("SPOTLIGHT", "").strip().lower() or "off")

    def __post_init__(self) -> None:
        if self.spotlight not in ("off", "quoted", "marked"):
            raise ValueError("SPOTLIGHT must be off, quoted or marked.")
        if self.document_check not in ("off", "warn", "refuse"):
            raise ValueError("DOCUMENT_CHECK must be off, warn or refuse.")
        if self.passages_in not in ("memory", "milvus"):
            raise ValueError("PASSAGES_IN must be memory or milvus.")
        if self.passages_in == "memory" and self.processes > 1:
            raise ValueError(
                "With PASSAGES_IN=memory, each process has its own documents: a new one would only be found by some, and an "
                "erased one still by others. Set PASSAGES_IN=milvus, or start one process."
            )
        if self.processes > 1 and not self.redis_url:
            raise ValueError(
                "Several processes need REDIS_URL. Without it, each one has its own list of used tokens, its own saved answers "
                "and its own audit log. Set it, or start one process."
            )
        if self.passages_in == "milvus" and (self.correct_typos or self.document_history):
            raise ValueError(
                "CORRECT_TYPOS and DOCUMENT_HISTORY need all passages in the memory of one process. Turn them off, or set "
                "PASSAGES_IN=memory and start only one process."
            )

    @property
    def llm_api_base(self) -> str:
        """Resolves the OpenAI-compatible base URL from LLM_API_BASE or OLLAMA_BASE_URL."""
        explicit_base = os.getenv("LLM_API_BASE")
        if explicit_base:
            return explicit_base.rstrip("/")
        return f"{self.ollama_base_url.rstrip('/')}/v1"


settings = RAGSettings()
