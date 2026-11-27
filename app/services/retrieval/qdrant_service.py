"""
Hybrid search in Qdrant: by meaning and by keywords at the same time.
"""

from collections import Counter

import logfire
from qdrant_client import QdrantClient, models
from tenacity import before_sleep_log, retry, stop_after_attempt, wait_exponential

from app.config import settings
from app.services.retrieval import keywords
from app.services.retrieval.embedding import embed_query

# Connection to the Qdrant vector database.
client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)

RRF_K = 60  # the usual number used in reciprocal rank fusion (see fuse below)


def _trusted_filter() -> models.Filter | None:
    """A filter that keeps only the trusted documents (source_type = "true"). Noisy documents are never returned."""
    if not settings.TRUSTED_SOURCES_ONLY:
        return None
    return models.Filter(must=[models.FieldCondition(key="source_type", match=models.MatchValue(value="true"))])


def fuse(result_lists: list[list[str]], limit: int) -> list[str]:
    """
    Joins several ranked lists into one (reciprocal rank fusion).

    Each result gets 1 / (60 + its rank) from every list it appears in,
    so results found by both the meaning search and the keyword search move to the top.
    """
    scores = Counter()
    for ids in result_lists:
        for rank, point_id in enumerate(ids, 1):
            scores[point_id] += 1 / (RRF_K + rank)
    return [point_id for point_id, _ in scores.most_common(limit)]


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    before_sleep=before_sleep_log(logfire, "warning"),
)
def _hybrid_search(query: str, limit: int) -> list[dict]:
    """
    1. Search the small child pieces by meaning and by keywords (one request for both).
    2. Join the two result lists with fuse().
    3. Swap each child for its parent section, keeping each parent only once.
    If Qdrant fails, it is tried again up to 3 times.
    """
    child_limit = limit * 3  # children are small, so we fetch more of them
    search_filter = _trusted_filter()
    requests = [
        models.QueryRequest(
            query=embed_query(query), using="dense", filter=search_filter, limit=child_limit, with_payload=True
        ),
        models.QueryRequest(
            query=keywords.query_vector(query), using="bm25", filter=search_filter, limit=child_limit, with_payload=True
        ),
    ]
    responses = client.query_batch_points(collection_name=settings.QDRANT_COLLECTION, requests=requests)

    payloads = {}
    result_lists = []
    for response in responses:
        ids = []
        for point in response.points:
            payloads[point.id] = point.payload
            ids.append(point.id)
        result_lists.append(ids)

    # Keep each parent once, in the order of its best-ranked child.
    parents = {}
    for point_id in fuse(result_lists, child_limit):
        payload = payloads[point_id]
        parent_id = payload.get("parent_id", point_id)
        if parent_id not in parents:
            parents[parent_id] = {
                "parent_id": parent_id,
                "content": payload.get("parent_text") or payload.get("text", ""),
                "source": payload.get("source", "Unknown"),
            }
    return list(parents.values())[:limit]


def search_enterprise_knowledge(query: str, limit: int = 15) -> list[dict]:
    """
    Searches the documents and returns up to `limit` sections like {"parent_id", "content", "source"}.
    If Qdrant is still down after the retries, it returns an empty list instead of crashing.
    """
    try:
        return _hybrid_search(query, limit)
    except Exception as e:
        logfire.error(f"❌ Qdrant Search Failed after retries: {e}")
        return []
