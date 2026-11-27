"""
Query APIs: the user asks a question here and gets the agent's answer.

- POST /query : ask a question
- GET  /graph : see a picture of the agent's steps
"""

import time
import uuid

import logfire
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from prometheus_client import Counter, Histogram
from pydantic import BaseModel

from app.dependencies import check_rate_limit, verify_api_key
from app.guardrails import guard
from app.logging import set_request_id

router = APIRouter(tags=["Query"])

# Numbers shown on the /metrics page (read by Prometheus).
RAG_REQUESTS_TOTAL = Counter("rag_requests_total", "Total number of /query requests", ["status"])
RAG_REQUEST_DURATION = Histogram("rag_request_duration_seconds", "Latency of /query requests in seconds")
GUARDRAILS_BLOCKS_TOTAL = Counter(
    "guardrails_blocks_total", "Number of requests blocked or allowed by guardrails", ["blocked"]
)


class QueryRequest(BaseModel):
    q: str  # the user's question
    thread_id: str = "default_user"  # each user/chat gets its own memory


@router.post("/query")
def ask_question(
    data: QueryRequest,
    request: Request,
    api_key: str = Depends(verify_api_key),
    rate_limit: None = Depends(check_rate_limit),
):
    """
    Answers one question.

    1. Guardrails check the message. A blocked message gets a refusal straight away.
    2. A safe message goes through the agent: planner → retriever → responder.
    3. The answer is returned with the steps taken and the sources used.
    """
    request_id = str(uuid.uuid4())
    set_request_id(request_id)
    start = time.perf_counter()

    with logfire.span("🔍 /query", request_id=request_id, thread_id=data.thread_id):
        # Step 1: guardrails. A blocked message never reaches the agent.
        blocked, refusal = guard(data.q)
        if blocked:
            GUARDRAILS_BLOCKS_TOTAL.labels(blocked="true").inc()
            RAG_REQUESTS_TOTAL.labels(status="blocked").inc()
            RAG_REQUEST_DURATION.observe(time.perf_counter() - start)
            logfire.info("🛡️ Request blocked by guardrails", request_id=request_id)
            return {
                "question": data.q,
                "answer": refusal,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": [],
            }

        GUARDRAILS_BLOCKS_TOTAL.labels(blocked="false").inc()

        # Step 2: run the agent. The thread_id tells it which conversation memory to use.
        try:
            rag_agent = request.app.state.rag_agent
            initial_state = {
                "messages": [{"role": "user", "content": data.q}],
                "current_query": data.q,
                "search_queries": [],
                "documents": [],
                "plan": ["Start"],
                "status": "Initializing Graph...",
            }
            config = {"configurable": {"thread_id": data.thread_id}}
            result = rag_agent.invoke(initial_state, config=config)
        except Exception as e:
            RAG_REQUESTS_TOTAL.labels(status="error").inc()
            RAG_REQUEST_DURATION.observe(time.perf_counter() - start)
            logfire.error(f"❌ RAG pipeline failed: {e}", request_id=request_id)
            raise HTTPException(
                status_code=500,
                detail=f"Failed to process request (request id {request_id}). Please try again later.",
            )

        RAG_REQUESTS_TOTAL.labels(status="success").inc()
        RAG_REQUEST_DURATION.observe(time.perf_counter() - start)
        logfire.info("✅ RAG pipeline completed", request_id=request_id)

        # Step 3: send back the answer, the steps taken and the sources used.
        return {
            "question": data.q,
            "answer": result.get("final_answer"),
            "thought_process": result.get("plan"),
            "status": result.get("status"),
            "sources": result.get("documents", []),
        }


@router.get("/graph")
def get_graph_image(request: Request, api_key: str = Depends(verify_api_key)):
    """Returns a PNG picture of the agent's steps (planner, retriever, responder)."""
    try:
        png_bytes = request.app.state.rag_agent.get_graph().draw_mermaid_png()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not generate graph image: {e}")
    return Response(content=png_bytes, media_type="image/png")
