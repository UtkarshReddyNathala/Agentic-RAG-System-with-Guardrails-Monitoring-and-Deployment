"""
Retriever node: finds the document sections that answer the question.
"""

import logfire

from app.agents.state import AgentState
from app.config import settings
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_chunks


def take_in_turn(lists: list[list[dict]]) -> list[dict]:
    """
    Joins the results of each question part: the 1st result of every part, then the 2nd of every part, and so on.
    Repeated sections are skipped. This way, if the context gets too long, no part of the question is lost.
    """
    seen, ordered = set(), []
    for i in range(max((len(chunks) for chunks in lists), default=0)):
        for chunks in lists:
            if i < len(chunks) and chunks[i]["parent_id"] not in seen:
                seen.add(chunks[i]["parent_id"])
                ordered.append(chunks[i])
    return ordered


def within_limit(chunks: list[dict], max_chars: int) -> list[dict]:
    """Keeps sections in order until adding the next one would go over the character limit."""
    kept, used = [], 0
    for chunk in chunks:
        if used + len(chunk["content"]) > max_chars:
            logfire.warning("Context limit reached; remaining chunks dropped.")
            break
        kept.append(chunk)
        used += len(chunk["content"])
    return kept


def format_docs(chunks: list[dict]) -> list[str]:
    """Numbers each section and adds its file name, so the LLM can cite it as [1], [2], ..."""
    return [f"[{i}] {chunk['source']}\n{chunk['content']}" for i, chunk in enumerate(chunks, 1)]


def retrieve_node(state: AgentState) -> AgentState:
    """
    For each part of the question:
    1. Search Qdrant by meaning and by keywords, in trusted documents only.
    2. Keep the best 5 sections using the Jina reranker.
    Then the parts' results are joined and numbered for the LLM.
    """
    queries = state.get("search_queries") or [state["current_query"]]

    with logfire.span("🔍 Knowledge Retrieval"):
        results_per_part = []
        for query in queries:
            logfire.info(f"Hybrid search in Qdrant for: {query}")
            candidates = search_enterprise_knowledge(query, limit=settings.SEARCH_DEPTH)
            logfire.info(f"Retrieved {len(candidates)} parent chunks")
            with logfire.span("⚖️ Semantic Reranking"):
                results_per_part.append(rerank_chunks(query, candidates, top_n=settings.RERANK_TOP_K))

        chunks = within_limit(take_in_turn(results_per_part), settings.MAX_CONTEXT_CHARS)
        documents = format_docs(chunks)
        logfire.info(f"Sending {len(documents)} chunks to the LLM.")

    return {
        "documents": documents,
        "status": "Found technical context.",
        "plan": state["plan"] + ["Context Retrieved"],
    }
