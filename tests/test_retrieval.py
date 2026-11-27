"""Tests for the retrieval pipeline: chunking, keyword vectors, fusion, parent recovery and the agent nodes."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.agents.nodes import planner, responder, retriever
from app.ingestion.chunking.splitter import split_parent_child
from app.services.retrieval import keywords
from app.services.retrieval.qdrant_service import fuse, search_enterprise_knowledge


def test_parent_child_sizes():
    text = "\n".join(f"Line {i}: " + "kubernetes job " * 12 for i in range(200))
    groups = split_parent_child(text)
    assert groups
    for group in groups:
        assert len(group["parent"]) <= 1600
        assert all(len(child) <= 500 for child in group["children"])
        assert all(child.strip() in group["parent"] for child in group["children"])


def test_tokenize_keeps_commands_whole():
    words = keywords.tokenize("Run ./hack/vpa-up.sh for the batch/v1 Job job-wq-2")
    assert "hack/vpa-up.sh" in words
    assert "batch/v1" in words
    assert "job-wq-2" in words
    assert "the" not in words


def test_keyword_vectors_match_on_shared_words():
    doc = keywords.document_vector("kubectl apply -f components.yaml installs the metrics server")
    query = keywords.query_vector("how to install metrics server")
    assert set(query.indices) & set(doc.indices)


def test_fuse_rewards_ids_found_by_both_searches():
    dense = ["a", "b", "c"]
    bm25 = ["c", "d", "a"]
    assert fuse([dense, bm25], limit=2) == ["a", "c"]


def _point(point_id, parent_id, source_type="true"):
    return MagicMock(
        id=point_id,
        payload={
            "text": f"child {point_id}",
            "parent_id": parent_id,
            "parent_text": f"parent {parent_id}",
            "source": "doc.html",
            "source_type": source_type,
        },
    )


def test_search_returns_each_parent_once():
    dense = MagicMock(points=[_point("c1", "p1"), _point("c2", "p1"), _point("c3", "p2")])
    bm25 = MagicMock(points=[_point("c3", "p2")])
    with (
        patch("app.services.retrieval.qdrant_service.client") as mock_client,
        patch("app.services.retrieval.qdrant_service.embed_query", return_value=[0.0] * 4),
    ):
        mock_client.query_batch_points.return_value = [dense, bm25]
        results = search_enterprise_knowledge("query", limit=5)
    assert [r["parent_id"] for r in results] == ["p2", "p1"]
    assert results[0]["content"] == "parent p2"


def test_take_in_turn_keeps_both_parts():
    part_one = [{"parent_id": "a", "content": "x" * 10}, {"parent_id": "b", "content": "x" * 10}]
    part_two = [{"parent_id": "c", "content": "x" * 10}]
    ordered = retriever.take_in_turn([part_one, part_two])
    assert [c["parent_id"] for c in ordered] == ["a", "c", "b"]
    assert [c["parent_id"] for c in retriever.within_limit(ordered, 25)] == ["a", "c"]


def fake_llm(plan, texts=()):
    """Stands in for get_llm(): returns the plan for the structured call and the given texts for text calls."""
    replies = iter(texts)

    def get_llm(schema=None):
        if schema is not None:
            return RunnableLambda(lambda _: plan)
        return RunnableLambda(lambda _: AIMessage(content=next(replies)))

    return get_llm


def test_planner_splits_and_rewrites():
    plan = planner.QuestionPlan(conversational=False, questions=["What is etcd?", "How do I start minikube?"])
    with patch("app.agents.nodes.planner.get_llm", fake_llm(plan, ["etcd datastore", "minikube start"])):
        state = planner.planner_node({"messages": [{"role": "user", "content": "etcd and minikube?"}]})
    assert state["search_queries"] == ["etcd datastore", "minikube start"]
    assert "Intent: Technical" in state["plan"]


def test_planner_conversational():
    plan = planner.QuestionPlan(conversational=True, questions=[])
    with patch("app.agents.nodes.planner.get_llm", fake_llm(plan)):
        state = planner.planner_node({"messages": [{"role": "user", "content": "hi"}]})
    assert state["current_query"] == "CONVERSATIONAL"


def test_retriever_formats_numbered_sources():
    chunk = {"parent_id": "p1", "content": "etcd is the datastore", "source": "architecture.pptx"}
    with (
        patch("app.agents.nodes.retriever.search_enterprise_knowledge", return_value=[chunk]),
        patch("app.agents.nodes.retriever.rerank_chunks", return_value=[chunk]),
    ):
        state = retriever.retrieve_node({"search_queries": ["etcd"], "current_query": "etcd", "plan": []})
    assert state["documents"] == ["[1] architecture.pptx\netcd is the datastore"]


def test_responder_uses_sources_and_refusal_rule():
    state = {
        "messages": [{"role": "user", "content": "What is etcd?"}],
        "current_query": "etcd",
        "documents": ["[1] architecture.pptx\netcd is the datastore"],
        "plan": [],
    }
    seen = []

    def answer(prompt_value):
        seen.extend(prompt_value.to_messages())
        return AIMessage(content="etcd is the cluster datastore [1].")

    with patch("app.agents.nodes.responder.get_llm", return_value=RunnableLambda(answer)):
        result = responder.generate_node(state)
    system, user = seen[0].content, seen[1].content
    assert responder.REFUSAL in system
    assert "[1] architecture.pptx" in user
    assert result["final_answer"].endswith("[1].")


class BrokenModel(FakeListChatModel):
    """A chat model that always fails, like Gemini when it is down."""

    def _call(self, *args, **kwargs):
        raise RuntimeError("gemini down")


def test_gateway_falls_back_to_openai():
    from app.gateway import client as gateway

    with (
        patch.object(gateway, "gemini_llm", BrokenModel(responses=["unused"])),
        patch.object(gateway, "backup_llm", FakeListChatModel(responses=["ok"])),
    ):
        assert gateway.get_llm().invoke("hi").content == "ok"


def test_gateway_without_backup_raises():
    from app.gateway import client as gateway

    with (
        patch.object(gateway, "gemini_llm", BrokenModel(responses=["unused"])),
        patch.object(gateway, "backup_llm", None),
        pytest.raises(RuntimeError),
    ):
        gateway.get_llm().invoke("hi")
