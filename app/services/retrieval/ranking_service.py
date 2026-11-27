"""
Reranking with the Jina reranker.

The search returns about 15 sections. The reranker reads the question together with each section
and keeps the ones that really answer it.
"""

import time

import logfire
import requests
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_exponential

from app.config import settings

_JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
_JINA_RERANK_MODEL = "jina-reranker-v3"

_ranker = None


class _JinaReranker:
    """Sends sections to the Jina Reranker API."""

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[str]:
        """Asks Jina to score each section against the question and returns the best `top_n`, best first."""
        response = requests.post(
            _JINA_RERANK_URL,
            headers={
                "Authorization": f"Bearer {settings.JINA_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": _JINA_RERANK_MODEL,
                "query": query,
                "documents": documents,
                "top_n": top_n,
                "return_documents": False,
            },
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()

        # Jina returns the results best first. Each result has the position ("index") of the
        # section we sent, so we return our original text.
        results = payload.get("results", [])
        return [documents[res["index"]] for res in results[:top_n] if 0 <= res.get("index", -1) < len(documents)]


def _get_ranker() -> _JinaReranker:
    """Creates the reranker the first time it is needed and reuses it after that."""
    global _ranker
    if _ranker is None:
        logfire.info("🧠 Initializing Jina Reranker v3 via API...")
        _ranker = _JinaReranker()
    return _ranker


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    before_sleep=before_sleep_log(logfire, "warning"),
)
def _rerank(query: str, documents: list[str], top_n: int) -> list[str]:
    """Calls the reranker. If the call fails, it is tried again up to 3 times."""
    ranker = _get_ranker()
    return ranker.rerank(query, documents, top_n)


def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """
    Reorders text sections so the ones that best answer the question come first.
    If the reranker keeps failing, the search order is kept, so the user still gets an answer.
    """
    if not documents:
        return []

    if not settings.JINA_API_KEY:
        logfire.warning("⚠️ JINA_API_KEY not set — skipping reranking.")
        return documents[:top_n]

    start_time = time.time()
    logfire.info(f"📡 [Reranker] Sending {len(documents)} docs to Jina Reranker API...")

    try:
        reranked_docs = _rerank(query, documents, top_n)
        duration = time.time() - start_time
        logfire.info(f"✅ [Reranker] Done in {duration:.2f}s.")
        return reranked_docs
    except Exception as e:
        logfire.error(f"❌ [Reranker] Semantic Reranking Failed after retries: {e}")
        # Keep the search order so the user still gets an answer.
        return documents[:top_n]


def rerank_chunks(query: str, chunks: list[dict], top_n: int = 5) -> list[dict]:
    """Same as rerank_documents, but for sections stored as dicts, so their file name and id are kept."""
    if not chunks:
        return []
    texts = [chunk["content"] for chunk in chunks]
    ranked_texts = rerank_documents(query, texts, top_n=top_n)
    by_text = {}
    for chunk in chunks:
        by_text.setdefault(chunk["content"], chunk)
    return [by_text[text] for text in ranked_texts if text in by_text]
