"""Node implementations for the Corrective RAG (CRAG) + Self-RAG LangGraph pipeline."""

import re
import time
from typing import Any, Dict, List, Optional, Tuple

from app.agent import ask_back, web_tool
from app.agent.state import RAGGraphState
from app.config import settings
from app.guardrails import canary, spotlight
from app.guardrails.security import guardrails
from app.memory.conversation import conversation_memory
from app.models import RetrievedChunk
from app.observability import otel, service_goals
from app.observability import writing as writing_times
from app.observability.metrics import llm_circuit_breaker
from app.prompts import prompt
from app.resilience import BulkheadRejectedError, bulkhead_registry, chaos_controller, retry_with_backoff
from app.resilience.time_budget import HALF, OutOfTime, within
from app.retrieval.embeddings import ModelRegistry
from app.retrieval.hybrid import retrieval_engine
from app.retrieval.postprocessor import context_postprocessor
from app.retrieval.reranker import tokenize_content_words


TECHNICAL_ID_PATTERN = re.compile(r"\b[A-Z]{2,}(?:_[A-Z0-9]+)+|\b[A-Z]{2,}-[A-Z0-9-]{2,}\b")
MULTIHOP_CONNECTORS = re.compile(r"\b(compare|versus|vs\.?|difference between|and also|both)\b", re.IGNORECASE)
SECOND_ROUND = ("hybrid_retrieval_rerank_ms", "generation_ms")
SEARCH_TOO_SLOW = (
    "The search in the internal documents did not finish in time, so I cannot say what they contain. "
    "Please ask again, or allow more time."
)
BUSY = "The language model is busy right now, so these are only the passages that were found. Please ask again in a moment."
NO_EVIDENCE = "The documents do not contain verified information that answers this question."
QUOTED_TEXT = re.compile(r"[\"\u201c][^\"\u201d]{40,}[\"\u201d]")
LISTED_OPTIONS = re.compile(r"[\w-]+(?:, [\w-]+){2,}|(?:[\w-]+, )+[\w-]+,? or [\w-]+")
CONCEPTUAL_PREFIX = re.compile(r"^(explain|how does|why does|describe|what is the architecture)\b", re.IGNORECASE)


def analyze_and_expand_query(state: RAGGraphState) -> Dict[str, Any]:
    """Node 1 (Adaptive Query Router): Sanitizes query via Guardrails, classifies route
    (lexical_lookup | conceptual_hyde | multi_hop | standard), and generates targeted sub-queries.
    """
    t0 = time.perf_counter()
    raw_query = state.get("query", "").strip()
    enable_expansion = state.get("enable_query_expansion", True)
    enable_guardrails = state.get("enable_guardrails", True)

    guardrail_flags: List[str] = []
    if enable_guardrails and raw_query:
        raw_query, guardrail_flags = guardrails.sanitize_text(raw_query)

    session_id = state.get("session_id") or ""
    if session_id and raw_query:
        raw_query = conversation_memory.resolve_query(session_id, raw_query)

    expanded: List[str] = [raw_query] if raw_query else []
    query_route = "standard"
    dense_weight = settings.dense_weight
    sparse_weight = settings.sparse_weight

    if enable_expansion and raw_query:
        content_tokens = tokenize_content_words(raw_query)

        if TECHNICAL_ID_PATTERN.search(raw_query):
            # Route A: Exact code / identifier lookup -> boost BM25 sparse weight
            query_route = "lexical_lookup"
            sparse_weight = 1.6
            dense_weight = 0.8
            if content_tokens:
                lex_q = " ".join(content_tokens)
                if lex_q.lower() != raw_query.lower():
                    expanded.append(lex_q)

        elif MULTIHOP_CONNECTORS.search(raw_query):
            # Route B: Multi-Hop decomposition -> split compound comparison into independent sub-queries
            query_route = "multi_hop"
            parts = re.split(r"\b(?:with|and|versus|vs\.?|compared to)\b", raw_query, flags=re.IGNORECASE)
            for part in parts:
                cleaned_part = re.sub(r"^(compare|difference between)\s+", "", part.strip(), flags=re.IGNORECASE).strip(" ?.,")
                if len(cleaned_part.split()) >= 2 and cleaned_part not in expanded:
                    expanded.append(cleaned_part)
            if content_tokens and len(expanded) < 3:
                expanded.append(" ".join(content_tokens))

        elif CONCEPTUAL_PREFIX.search(raw_query):
            # Route C: Conceptual / architectural query -> HyDE (Hypothetical Document Embedding)
            query_route = "conceptual_hyde"
            dense_weight = 1.3
            hyde_passage = (
                f"Technical Architecture & Specification: {' '.join(content_tokens)}. "
                f"In production systems, {' '.join(content_tokens)} operates through structured "
                f"retrieval, verification, and consensus mechanisms to guarantee reliability."
            )
            expanded.append(hyde_passage)
            if content_tokens:
                expanded.append(" ".join(content_tokens))

        else:
            if content_tokens:
                lex_q = " ".join(content_tokens)
                if lex_q.lower() != raw_query.lower():
                    expanded.append(lex_q)

    tools = list(state.get("tools_used") or [])
    if guardrail_flags and "security_guardrails" not in tools:
        tools.append("security_guardrails")

    latencies = dict(state.get("stage_latencies_ms") or {})
    latencies["query_routing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "query": raw_query,
        "guardrail_flags": guardrail_flags,
        "query_route": query_route,
        "expanded_queries": expanded,
        "dense_weight": dense_weight,
        "sparse_weight": sparse_weight,
        "tools_used": tools,
        "stage_latencies_ms": latencies,
    }


def retrieve_and_rerank(state: RAGGraphState) -> Dict[str, Any]:
    """Node 2: Runs Pre-Filtered RBAC + Tri-Modal Hybrid Retrieval + Cross-Encoder Reranking."""
    t0 = time.perf_counter()
    queries = state.get("expanded_queries") or [state.get("query", "")]
    mode = state.get("retrieval_mode", "hybrid_graph_rerank")
    top_k = state.get("top_k", settings.rerank_top_k)
    tenant_id = state.get("tenant_id", "default")
    user_roles = state.get("user_roles")

    budget = state.get("time_budget")

    def search() -> Tuple[List[RetrievedChunk], Dict[str, Any]]:
        found = retrieval_engine.retrieve(
            queries=queries,
            mode=mode,  # type: ignore[arg-type]
            top_k=top_k,
            promote_parents=True,
            tenant_id=tenant_id,
            user_roles=user_roles,
            dense_weight=float(state.get("dense_weight", settings.dense_weight)),
            sparse_weight=float(state.get("sparse_weight", settings.sparse_weight)),
            as_of=state.get("as_of"),
            **({"budget": budget} if budget else {}),
        )
        return found, retrieval_engine.get_last_funnel()  # it only knows the search of its own thread

    try:
        chunks, retrieval_funnel = within(budget, "search", search)
    except OutOfTime:  # a second round keeps what the first one found
        spent = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"stage_latencies_ms": {**(state.get("stage_latencies_ms") or {}), "hybrid_retrieval_rerank_ms": spent}}
    if "relevance_threshold" in state:
        for chunk in chunks:
            chunk.is_relevant = chunk.calibrated_prob >= state["relevance_threshold"]
    relevant_objs = context_postprocessor.lost_in_the_middle_reorder([c for c in chunks if c.is_relevant])
    pos_map: Dict[str, int] = {}
    for pos_idx, rel_chk in enumerate(relevant_objs, start=1):
        rel_chk.prompt_position = pos_idx
        pos_map[rel_chk.chunk_id] = pos_idx
    for chk in chunks:
        if chk.chunk_id in pos_map:
            chk.prompt_position = pos_map[chk.chunk_id]

    serialized_all = [c.model_dump() for c in chunks]
    serialized_relevant = [c.model_dump() for c in relevant_objs]

    tools = list(state.get("tools_used") or [])
    if "document_retriever" not in tools:
        tools.append("document_retriever")
    if mode == "hybrid_graph_rerank" and "entity_knowledge_graph" not in tools:
        tools.append("entity_knowledge_graph")
    given_up = bool(retrieval_funnel.get("reranker_given_up"))
    if mode in ("hybrid_rerank", "hybrid_graph_rerank") and not given_up and "cross_encoder_reranker" not in tools:
        tools.append("cross_encoder_reranker")

    latencies = dict(state.get("stage_latencies_ms") or {})
    latencies["hybrid_retrieval_rerank_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "retrieved_chunks": serialized_all,
        "relevant_chunks": serialized_relevant,
        "retrieval_funnel": retrieval_funnel,
        "skipped_without_budget": ["reranker"] if given_up and not budget else [],
        "documents_missing": retrieval_engine.documents_missing,
        "tools_used": tools,
        "stage_latencies_ms": latencies,
    }


def grade_retrieval_crag(state: RAGGraphState) -> Dict[str, Any]:
    """Node 3 (CRAG Gate): Evaluates whether retrieved internal chunks are sufficient, ambiguous, or insufficient."""
    t0 = time.perf_counter()
    relevant = state.get("relevant_chunks") or []
    enable_web = state.get("enable_web_search", True)

    back = _ask_back(state) if settings.ask_back and not state.get("retry_count") else None
    if back:
        decision = "unclear_question"
    elif not relevant:
        decision = "insufficient_web_fallback"
    else:
        top_prob = float(relevant[0].get("calibrated_prob", 0.0))
        if top_prob >= 0.40:
            decision = "sufficient"
        else:
            decision = "ambiguous_web_augmented"

    latencies = dict(state.get("stage_latencies_ms") or {})
    latencies["crag_grading_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "crag_decision": decision,
        "stage_latencies_ms": latencies,
        **(back or {}),
    }


def _ask_back(state: RAGGraphState) -> Optional[Dict[str, Any]]:
    """The question to the user if this one has several meanings. It replaces the answer, so no model is asked."""
    session_id = state.get("session_id") or ""
    known = list(state.get("retrieved_chunks") or [])

    def dated(passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """With the date of the document, so that the newest version can come first."""
        return [{**p, "updated_at": retrieval_engine.updated_at(p["chunk_id"])} for p in passages]

    def wider() -> List[Dict[str, Any]]:
        more = {**state, "top_k": ask_back.PLACES, "time_budget": None}
        try:
            found = within(state.get("time_budget"), "ask_back", lambda: retrieve_and_rerank(more))  # type: ignore[arg-type]
        except OutOfTime:
            return []
        ids = {passage["chunk_id"] for passage in known}
        known.extend(passage for passage in found["retrieved_chunks"] if passage["chunk_id"] not in ids)
        return dated(found["relevant_chunks"])

    found = ask_back.find(
        state.get("query", ""),
        dated(state.get("relevant_chunks") or []),
        wider=wider,
        first_question=not (session_id and conversation_memory.get_history(session_id)),
        any_version=not state.get("as_of"),
    )
    if not found:
        return None
    text = ask_back.text(found)
    return {
        "ask_back": found._asdict(),
        "draft_answer": text,
        "final_answer": text,
        "self_rag_verdict": "skipped",
        # The choices are titles. An erasure finds a trace by its passages, so the ones behind the titles belong to it.
        "retrieved_chunks": [passage for passage in known if passage["title"] in found.choices],
    }


def route_after_crag(state: RAGGraphState) -> str:
    """Conditional edge router after the CRAG Relevance Grader. Good evidence needs no web search."""
    decision = state.get("crag_decision", "sufficient")
    if decision == "unclear_question":
        return "end"
    if decision == "ambiguous_web_augmented" and state.get("enable_web_search", True):
        return "external_web_search"
    if decision == "insufficient_web_fallback":  # if the web is not allowed, that step only says so
        return "external_web_search"
    return "synthesize_cited_answer"


def external_web_search(state: RAGGraphState) -> Dict[str, Any]:
    """Node 4: Queries DuckDuckGo for external context to compare or fall back when internal docs miss."""
    t0 = time.perf_counter()
    query = state.get("query", "")
    web_text = ""
    asked = state.get("enable_web_search", True)

    if asked:
        try:
            web_text = within(state.get("time_budget"), "web_search", lambda: web_tool.search_web(query), share=HALF)
        except OutOfTime:
            asked, web_text = False, "External web search skipped (no time left)."
    else:
        web_text = "External web search disabled by request configuration."

    tools = list(state.get("tools_used") or [])
    if asked and "internet_search" not in tools:
        tools.append("internet_search")

    latencies = dict(state.get("stage_latencies_ms") or {})
    latencies["web_search_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "web_search_triggered": bool(asked),
        "web_results": web_text,
        "tools_used": tools,
        "stage_latencies_ms": latencies,
    }


def _extract_best_supporting_quote(query: str, chunk_dict: Dict[str, Any]) -> str:
    """Extracts the most query-relevant sentence/line from the chunk as an inline evidence quote."""
    raw = chunk_dict.get("parent_content") or chunk_dict.get("content", "")
    clean = re.sub(r"^\[Document:.*?\]\n?", "", raw).strip()
    candidates = [s.strip(" -*#\t") for s in re.split(r"(?<=[.!?])\s+|\n+", clean) if len(s.strip()) >= 12]
    if not candidates:
        return clean[:240]

    q_tokens = set(tokenize_content_words(query))
    best_sent = candidates[0]
    best_score = -1.0
    for sent in candidates:
        s_tokens = set(tokenize_content_words(sent))
        overlap = len(q_tokens & s_tokens)
        id_bonus = 2.0 if TECHNICAL_ID_PATTERN.search(sent) else 0.0
        score = overlap + id_bonus
        if score > best_score:
            best_score = score
            best_sent = sent
    return best_sent[:240]


def _build_structured_citations(query: str, relevant_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Builds structured CitationItem dictionaries with exact evidence quotes for each verified chunk."""
    citations: List[Dict[str, Any]] = []
    for idx, chk in enumerate(relevant_chunks, start=1):
        citations.append(
            {
                "ref_id": f"[Doc {idx}]",
                "doc_id": chk.get("doc_id", ""),
                "chunk_id": chk.get("chunk_id", ""),
                "title": chk.get("title", "Untitled"),
                "source": chk.get("source", ""),
                "section": chk.get("section", "General"),
                "calibrated_prob": float(chk.get("calibrated_prob", 0.0)),
                "supporting_quote": _extract_best_supporting_quote(query, chk),
                "matched_terms": list(chk.get("matched_terms") or []),
                "matched_entities": list(chk.get("matched_entities") or []),
            }
        )
    return citations


def own_words(reply: str) -> str:
    """The reply of the model without a list of sources that it wrote itself. The app adds the real one."""
    return re.split(r"(?im)^\W*verified inline citations", reply)[0].rstrip()


def _format_citations_bibliography(citations: List[Dict[str, Any]]) -> str:
    """Formats the verified inline citations bibliography block appended to grounded answers."""
    if not citations:
        return ""
    lines = ["\n\n### Verified Inline Citations & Evidence Quotes"]
    for cit in citations:
        terms = ", ".join(f"`{t}`" for t in cit.get("matched_terms", [])[:6]) or "semantic"
        lines.append(
            f"- **{cit['ref_id']}** **{cit['title']}** (§{cit['section']}, `{cit['chunk_id']}`, "
            f"source=`{cit['source']}`, prob=`{cit['calibrated_prob']:.3f}`, matched={terms})\n"
            f"  > \"{cit['supporting_quote']}\""
        )
    return "\n".join(lines)


def _build_extractive_fallback_answer(
    query: str,
    relevant_chunks: List[Dict[str, Any]],
    web_results: str,
) -> str:
    """Deterministic citation-grounded synthesis used when the local Ollama LLM is offline or unreachable."""
    service_goals.note_fallback()
    if relevant_chunks:
        internal_lines = []
        for idx, chk in enumerate(relevant_chunks, start=1):
            section = chk.get("section", "General")
            citation = f"[Doc {idx}: {chk['title']} §{section}]"
            parent_text = chk.get("parent_content") or chk.get("content", "")
            clean_body = re.sub(r"^\[Document:.*?\]\n?", "", parent_text).strip()
            internal_lines.append(f"- {citation}: {clean_body}")
        internal_block = "\n".join(internal_lines)
    else:
        internal_block = (
            "My internal documents do not contain verified information matching this query "
            f"(0 chunks passed the Cross-Encoder relevance threshold of {settings.relevance_threshold})."
        )

    web_block = web_results if web_results else "No external web results retrieved."

    if relevant_chunks and web_results and not web_results.startswith("External web search"):
        comparison_block = (
            "Internal documents provide verified domain-specific ground truth (cited above via [Doc i]), "
            "which takes precedence over general internet search results whenever technical specifications "
            "or internal governance records differ."
        )
    elif relevant_chunks:
        comparison_block = (
            "Answer is grounded directly in high-confidence internal documents verified by the Cross-Encoder reranker."
        )
    else:
        comparison_block = (
            "Because no internal chunks passed the CRAG relevance threshold, the response relies on external web fallback "
            "rather than hallucinating from low-similarity vector matches."
        )

    return (
        f"### According to internal documents:\n{internal_block}\n\n"
        f"### According to the internet:\n{web_block}\n\n"
        f"### Comparison:\n{comparison_block}"
    )


def answer_prompt(blocks: List[str], question: str, web_results: str = "External web search was not executed.") -> str:
    """The instructions and the documents come first, the question last. A model server that keeps the beginning of a
    prompt can use it again for the next question about the same documents. How often it does that is not known here."""
    documents = "\n\n---\n\n".join(blocks) if blocks else "NO_RELEVANT_INTERNAL_DOCUMENTS_FOUND"
    before, after = prompt("pipeline_answer").text.split("{documents}")
    return before + documents + after.format(web_results=web_results, question=question)


def brings_its_own_text(question: str) -> bool:
    """Which of these labels fits this text? For such a question, the documents are not needed. If it asks a second
    thing, they may be."""
    text = QUOTED_TEXT.search(question)
    if not text:
        return False
    rest = question[: text.start()] + question[text.end() :]
    return bool(LISTED_OPTIONS.search(rest)) and rest.count("?") <= 1


def _has_web_pages(state: RAGGraphState) -> bool:
    """`search_web` returns a sentence that says why, if there are no pages."""
    text = (state.get("web_results") or "").strip()
    return bool(state.get("web_search_triggered") and text and not text.startswith("External web search"))


def synthesize_cited_answer(state: RAGGraphState) -> Dict[str, Any]:
    """Node 5: Synthesizes a grounded response with mandatory [Doc i] inline citations."""
    t0 = time.perf_counter()
    query = state.get("query", "")
    relevant_chunks = state.get("relevant_chunks") or []
    web_results = state.get("web_results") or "External web search was not executed."
    budget = state.get("time_budget")
    if budget and "search" in budget.skipped and not relevant_chunks:
        service_goals.note_fallback()
        return {"draft_answer": SEARCH_TOO_SLOW, "final_answer": SEARCH_TOO_SLOW}

    if relevant_chunks:
        formatted_context_blocks = []
        for idx, chk in enumerate(relevant_chunks, start=1):
            formatted_context_blocks.append(
                f"[Doc {idx}] Title: {chk['title']} | ChunkID: {chk['chunk_id']} | "
                f"CalibratedRelevance: {chk['calibrated_prob']:.3f}\n"
                f"Content:\n{chk.get('parent_content') or chk.get('content', '')}"
            )
    else:
        formatted_context_blocks = []

    from app.agent.sql_tool import sql_inventory_tool

    # The database only knows the present, so it cannot help with a question about the past
    sql_result = None if state.get("as_of") else sql_inventory_tool.maybe_answer_from_live_sql(query)
    tools = list(state.get("tools_used") or [])
    if sql_result is not None:
        formatted_context_blocks.append(f"[Live SQL OpsBot DB]\n{sql_result['markdown']}")
        if "sql_live_inventory_tool" not in tools:
            tools.append("sql_live_inventory_tool")
    if (
        settings.refuse_without_evidence
        and not formatted_context_blocks
        and not _has_web_pages(state)
        and not brings_its_own_text(query)
    ):
        return {"draft_answer": NO_EVIDENCE, "final_answer": NO_EVIDENCE, "tools_used": tools}

    full_prompt = canary.mark_prompt(answer_prompt(formatted_context_blocks, query, web_results), relevant_chunks)
    foreign = [chunk.get("parent_content") or chunk.get("content", "") for chunk in relevant_chunks]
    full_prompt = spotlight.mark_prompt(full_prompt, foreign + [web_results] * bool(state.get("web_search_triggered")))
    tokens_in, tokens_out = state.get("tokens_in", 0), state.get("tokens_out", 0)  # a repeated round adds to them
    uncounted_calls = state.get("uncounted_calls", 0)
    times: Dict[str, Optional[float]] = {"model_wait_ms": None, "first_token_at": None, "tokens_per_second": None}

    trouble: List[str] = []
    if llm_circuit_breaker.is_blocked():
        trouble = ["model_off"]
        draft = _build_extractive_fallback_answer(query, relevant_chunks, web_results)
    else:
        try:
            def _invoke_llm() -> str:
                nonlocal tokens_in, tokens_out, uncounted_calls
                limit = {"timeout": budget.left()} if budget else {}  # else it goes on writing for nobody
                if budget and budget.left() <= 0:
                    raise OutOfTime("model_answer")
                patience = settings.llm_wait_seconds
                with bulkhead_registry.get("ollama_llm").slot(min(patience, budget.left()) if budget else patience):
                    chaos_controller.maybe_inject("ollama")
                    llm = ModelRegistry.get_llm()
                    uncounted_calls += 1  # until the numbers are here: a call that breaks off may cost money too
                    try:
                        response, writing = writing_times.ask(llm, full_prompt, **limit)
                    except Exception as error:
                        if budget and budget.from_caller and budget.left() <= 0:
                            # The caller had little time. That says nothing about the model, so it stays on for others.
                            raise OutOfTime("model_answer") from error
                        raise
                    otel.note_reply(response)
                    usage = getattr(response, "usage_metadata", None) or {}
                    if usage.get("input_tokens") and usage.get("output_tokens") is not None:
                        uncounted_calls -= 1
                    tokens_in += usage.get("input_tokens", 0)
                    tokens_out += usage.get("output_tokens", 0)
                    if writing.wait is not None:
                        otel.note(gen_ai__request__stream=True, gen_ai__response__time_to_first_chunk=round(writing.wait, 4))
                        times.update(
                            model_wait_ms=round(1000 * writing.wait, 2),
                            first_token_at=writing.first,
                            tokens_per_second=writing.tokens_per_second(usage.get("output_tokens", 0)),
                        )
                    return own_words(spotlight.clean(str(response.content))).strip()

            with otel.chat(prompt("pipeline_answer")):
                draft = within(budget, "model_answer", lambda: retry_with_backoff(
                    _invoke_llm,
                    max_attempts=2,
                    base_delay_sec=0.01,
                    jitter_ratio=0.1,
                    circuit_breaker=llm_circuit_breaker,
                    give_up_on=(OutOfTime, writing_times.BrokenOff),  # asked again, it would break off again
                ))  # fmt: skip
            if not draft:
                trouble = ["model_failed"]
                draft = _build_extractive_fallback_answer(query, relevant_chunks, web_results)
        except BulkheadRejectedError:
            trouble = ["model_busy"]
            draft = f"{BUSY}\n\n{_build_extractive_fallback_answer(query, relevant_chunks, web_results)}"
        except Exception as exc:
            if not isinstance(exc, OutOfTime):  # the trace names that among the skipped steps
                trouble = ["model_failed"]
            print(f"[synthesize_cited_answer] LLM call failed, using deterministic grounded synthesis: {exc}")
            draft = _build_extractive_fallback_answer(query, relevant_chunks, web_results)

    if sql_result is not None and "Live SQL Inventory" not in draft:
        draft = f"{draft}\n\n{sql_result['markdown']}"

    latencies = dict(state.get("stage_latencies_ms") or {})
    latencies["generation_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "draft_answer": draft,
        "final_answer": draft,
        "tools_used": tools,
        "stage_latencies_ms": latencies,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "uncounted_calls": uncounted_calls,
        # In a second round, the model may be off because of the first one. The first reason says more.
        "model_trouble": trouble and (state.get("model_trouble") or trouble),
        **times,
    }


def verify_faithfulness_self_rag(state: RAGGraphState) -> Dict[str, Any]:
    """Node 6 (Self-RAG Grader): Audits citation presence, builds structured citations, and verifies grounding."""
    t0 = time.perf_counter()
    query = state.get("query", "")
    draft = state.get("draft_answer", "")
    relevant_chunks = state.get("relevant_chunks") or []
    enable_self_rag = state.get("enable_self_rag", True)

    structured_citations = _build_structured_citations(query, relevant_chunks)
    citations = re.findall(r"\[Doc\s*\d+[^\]]*\]", draft, flags=re.IGNORECASE)
    citation_count = len(citations)

    if not enable_self_rag:
        verdict = "skipped"
        faithfulness = 1.0
        final_answer = draft
    elif not relevant_chunks:
        verdict = "no_evidence" if draft == NO_EVIDENCE else "no_internal_context"
        faithfulness = 1.0 if "do not contain" in draft.lower() or "0 chunks" in draft.lower() else 0.7
        final_answer = draft
    else:
        internal_section = draft.split("### According to the internet:")[0]
        answer_tokens = tokenize_content_words(internal_section)
        source_corpus_text = " ".join(
            (c.get("parent_content") or c.get("content", "")) for c in relevant_chunks
        )
        source_token_set = set(tokenize_content_words(source_corpus_text))

        if answer_tokens:
            supported = sum(1 for tok in answer_tokens if tok in source_token_set)
            support_ratio = supported / len(answer_tokens)
        else:
            support_ratio = 1.0

        if citation_count == 0:
            inline_badges = " ".join(f"{c['ref_id']}" for c in structured_citations)
            final_answer = draft + (f"\n\n**Verified Sources:** {inline_badges}" if inline_badges else "")
            citation_count = len(structured_citations)
            verdict = "revised"
        else:
            final_answer = draft
            verdict = "grounded"

        citation_bonus = 0.25 if citation_count > 0 else 0.0
        faithfulness = round(min(1.0, 0.75 * min(1.0, support_ratio * 1.35) + citation_bonus), 4)

    if structured_citations:
        final_answer = final_answer + _format_citations_bibliography(structured_citations)

    tools = list(state.get("tools_used") or [])
    if enable_self_rag and "self_rag_verifier" not in tools:
        tools.append("self_rag_verifier")

    latencies = dict(state.get("stage_latencies_ms") or {})
    latencies["self_rag_verification_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_retries", 1))
    critique_history = list(state.get("critique_history") or [])
    top_k = int(state.get("top_k", settings.rerank_top_k))

    again = enable_self_rag and relevant_chunks and faithfulness < 0.75 and retry_count < max_retries
    budget = state.get("time_budget")
    if again and budget and budget.left() * 1000 < sum(latencies.get(step, 0) for step in SECOND_ROUND):
        again = False
        if "model_answer" not in budget.skipped:  # else the trace already says why
            budget.note("second_round")

    if again:
        critique_history.append(
            f"Retry {retry_count + 1}: faithfulness={faithfulness:.3f} < 0.75; broadening top_k from {top_k} to {min(10, top_k + 2)}."
        )
        return {
            "final_answer": final_answer,
            "self_rag_verdict": "retrying",
            "faithfulness_score": faithfulness,
            "citation_count": citation_count,
            "citations": structured_citations,
            "retry_count": retry_count + 1,
            "top_k": min(10, top_k + 2),
            "critique_history": critique_history,
            "tools_used": tools,
            "stage_latencies_ms": latencies,
        }

    t0 = time.perf_counter()
    sentences = _check_sentences(state)  # only the answer that the user gets, and not a draft before another round
    if sentences:
        latencies["sentence_check_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    t0 = time.perf_counter()
    disagreements, hint = _find_disagreements(state)
    if disagreements:
        latencies["disagreement_check_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    open_parts, missing = _find_open_parts(state)
    if open_parts:
        latencies["open_parts_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        **sentences,
        **disagreements,
        **open_parts,
        "final_answer": final_answer + missing + hint,
        "self_rag_verdict": verdict,
        "faithfulness_score": faithfulness,
        "citation_count": citation_count,
        "citations": structured_citations,
        "retry_count": retry_count,
        "critique_history": critique_history,
        "tools_used": tools,
        "stage_latencies_ms": latencies,
    }


def _check_sentences(state: RAGGraphState) -> Dict[str, Any]:
    """Which sentences no passage proves. A check that fails or takes too long must not cost the user the answer."""
    if not settings.sentence_check or not state.get("relevant_chunks"):
        return {}
    from app.guardrails.sentence_check import check_sentences

    passages = [chunk.get("parent_content") or chunk.get("content", "") for chunk in state["relevant_chunks"]]
    try:
        verdicts = within(
            state.get("time_budget"), "sentence_check", lambda: check_sentences(state.get("draft_answer", ""), passages)
        )
    except Exception as exc:
        print(f"[sentence_check] No result: {type(exc).__name__}: {exc}")
        return {"checked_sentences": None, "unproven_sentences": []}
    return {
        "checked_sentences": len(verdicts),
        "unproven_sentences": [
            {"sentence": one.claim.text, "cited": list(one.claim.cited), "in_another_passage": one.elsewhere}
            for one in verdicts
            if not one.proven
        ],
    }


def _find_disagreements(state: RAGGraphState) -> Tuple[Dict[str, Any], str]:
    """The passages that state different values, and the hint for the user. A failure must not cost the answer."""
    if not settings.disagreement_check:
        return {}, ""
    from app.guardrails.disagreement import find_disagreements, note

    def look() -> list:
        return find_disagreements(
            state.get("relevant_chunks") or [], lambda texts: ModelRegistry.get_embeddings().embed_documents(texts)
        )

    try:
        found = within(state.get("time_budget"), "disagreement_check", look)
    except Exception as exc:
        print(f"[disagreement_check] No result: {type(exc).__name__}: {exc}")
        return {"disagreements": None}, ""
    rows = [
        {
            "similarity": one.similarity,
            "statements": [
                {"doc_id": side.document, "title": side.title, "sentence": side.sentence} for side in (one.first, one.second)
            ],
        }
        for one in found
    ]
    return {"disagreements": rows}, note(found)


def _find_open_parts(state: RAGGraphState) -> Tuple[Dict[str, Any], str]:
    """The parts of the question for which nothing was found, and the hint for the user. A failure must not cost the answer."""
    if not settings.open_parts:
        return {}, ""
    from app.guardrails.open_parts import find_open_parts, note

    budget = state.get("time_budget")
    used = {"tokens_in": state.get("tokens_in", 0), "tokens_out": state.get("tokens_out", 0),
            "uncounted_calls": state.get("uncounted_calls", 0)}  # fmt: skip

    def search(part: str) -> List[Dict[str, Any]]:
        found = retrieve_and_rerank({**state, "query": part, "expanded_queries": [part], "time_budget": None})  # type: ignore[typeddict-item]
        return found.get("relevant_chunks") or []

    def ask(text: str) -> str:
        used["uncounted_calls"] += 1  # until the numbers are here
        with bulkhead_registry.get("ollama_llm").slot(timeout_sec=0.2):
            reply = ModelRegistry.get_llm().invoke(text, **({"timeout": max(0.1, budget.left())} if budget else {}))
        usage = getattr(reply, "usage_metadata", None) or {}
        if usage.get("input_tokens") and usage.get("output_tokens") is not None:
            used["uncounted_calls"] -= 1
            used["tokens_in"] += usage["input_tokens"]
            used["tokens_out"] += usage["output_tokens"]
        return str(reply.content)

    try:
        found = within(budget, "open_parts", lambda: find_open_parts(state.get("query", ""), search, ask))
    except Exception as exc:
        print(f"[open_parts] No result: {type(exc).__name__}: {exc}")
        return {"open_parts": None, **used}, ""
    return {"open_parts": found, **used}, note(found)


def route_after_self_rag(state: RAGGraphState) -> str:
    """Cyclic Self-Correction Router: loops back to retrieve_and_rerank when verdict == 'retrying'."""
    if state.get("self_rag_verdict") == "retrying":
        return "retrieve_and_rerank"
    return "end"
