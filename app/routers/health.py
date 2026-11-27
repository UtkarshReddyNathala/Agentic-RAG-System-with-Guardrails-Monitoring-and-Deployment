"""
Health APIs, used by AWS to check the app.

- /health : is the app running?
- /ready  : can the app reach every service it needs (Postgres, Redis, Qdrant, Gemini, Jina)?
"""

import logfire
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.services.health.connection_checker import check_all_connections

router = APIRouter(tags=["Health"])


@router.get("/health")
def health():
    """Returns 200 while the app is running."""
    return {"status": "ok"}


@router.get("/ready")
def ready():
    """Returns 200 only if every service is reachable; otherwise 503 with the result of each check."""
    results = check_all_connections()
    checks = {name: result.to_dict()["status"] for name, result in results.items()}
    healthy = all(result.healthy for result in results.values())

    if not healthy:
        logfire.warning("Readiness check failed", checks=checks)

    return JSONResponse(
        status_code=200 if healthy else 503,
        content={"status": "ready" if healthy else "not_ready", "checks": checks},
    )
