"""
Checks that run before the /query API, using Depends().

1. verify_api_key  - is the caller allowed to use the API?
2. check_rate_limit - has this user sent too many requests this minute?
"""

import time

import logfire
import redis
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

bearer_scheme = HTTPBearer(auto_error=False)

# Upstash Redis keeps the request counts. It is connected when the app starts (see connect_redis).
redis_client = None

# Used only when Redis can't be reached: {"rate_limit:<ip>": (minute_start_time, count)}
memory_counts = {}


def connect_redis():
    """
    Connects to Upstash Redis when the app starts.
    If Redis doesn't reply, request counts are kept in this app's memory instead.
    """
    global redis_client
    try:
        client = redis.Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=3)
        client.ping()
        redis_client = client
        logfire.info("🚦 Rate limiting uses Upstash Redis.")
    except Exception as e:
        redis_client = None
        logfire.warning(f"⚠️ Redis unavailable ({e}); using in-memory rate limiting.")


def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)):
    """
    Checks the API key sent in the header "Authorization: Bearer <key>".

    If RAG_API_KEY is empty in .env (local development), every request is allowed.
    """
    if not settings.API_KEY:
        return None

    if not credentials or credentials.credentials != settings.API_KEY:
        logfire.warning("🔒 Unauthorized /query request: invalid or missing API key.")
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


def count_in_memory(key: str) -> int:
    """Counts a request in memory. The count goes back to zero after 60 seconds."""
    now = time.time()
    start, count = memory_counts.get(key, (now, 0))
    if now - start >= 60:
        start, count = now, 0
    memory_counts[key] = (start, count + 1)
    return count + 1


def check_rate_limit(request: Request):
    """
    Allows each user a fixed number of requests per minute (RATE_LIMIT_PER_MINUTE in .env).

    The user is identified by their IP address. The count is kept in Upstash Redis, so every
    running copy of the API shares the same count. If Redis is down, the count is kept in memory.
    """
    user_ip = request.client.host if request.client else "unknown"
    key = f"rate_limit:{user_ip}"

    if redis_client is not None:
        try:
            count = redis_client.incr(key)
            if count == 1:
                redis_client.expire(key, 60)  # start a new 60-second window
        except Exception as e:
            logfire.warning(f"⚠️ Redis rate limit failed ({e}); counting in memory.")
            count = count_in_memory(key)
    else:
        count = count_in_memory(key)

    if count > settings.RATE_LIMIT_PER_MINUTE:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a minute and try again.",
        )
