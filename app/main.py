"""
The FastAPI app: the entry point of the project.

Start it with:  uvicorn app.main:app --port 8000
Then open http://127.0.0.1:8000/docs to try the APIs.
"""

# Logfire must be set up before the other imports, so it can record logs from every file.
import logfire

from app.config import settings

# Logfire is optional: logs are sent only when LOGFIRE_TOKEN is pasted in .env.
# EU Logfire tokens start with "pylf_v2_eu_" and must send logs to the EU server.
logfire_base_url = settings.LOGFIRE_BASE_URL
if not logfire_base_url and settings.LOGFIRE_TOKEN and settings.LOGFIRE_TOKEN.startswith("pylf_v2_eu_"):
    logfire_base_url = "https://logfire-eu.pydantic.dev"

logfire.configure(
    token=settings.LOGFIRE_TOKEN or None,
    send_to_logfire="if-token-present",
    advanced=logfire.AdvancedOptions(base_url=logfire_base_url)
    if settings.LOGFIRE_TOKEN and logfire_base_url
    else None,
)

from fastapi import FastAPI  # noqa: E402
from prometheus_fastapi_instrumentator import Instrumentator  # noqa: E402

from app.agents.graph import build_graph  # noqa: E402
from app.dependencies import connect_redis  # noqa: E402
from app.guardrails import initialize_rails  # noqa: E402
from app.routers import health, query  # noqa: E402
from app.services.health.connection_checker import check_all_connections, log_connection_summary  # noqa: E402

app = FastAPI(title="Enterprise Agentic RAG API")

app.include_router(query.router)
app.include_router(health.router)

# /metrics page for Prometheus: request counts and response times.
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


@app.on_event("startup")
def startup_event():
    """
    Runs once when the app starts:
    1. Load the guardrail rules.
    2. Build the agent graph (with Postgres memory).
    3. Connect to Redis for rate limiting.
    4. Check that every outside service can be reached.
    """
    initialize_rails()
    app.state.rag_agent = build_graph()
    connect_redis()

    results = check_all_connections()
    all_healthy = log_connection_summary(results)
    if settings.STRICT_STARTUP and not all_healthy:
        failed = [name for name, result in results.items() if not result.healthy]
        raise RuntimeError(f"STRICT_STARTUP enabled; failing services: {', '.join(failed)}")

    if not settings.API_KEY:
        logfire.warning("🔓 RAG_API_KEY is not set — /query is open to anyone. Set it in production.")


@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}
