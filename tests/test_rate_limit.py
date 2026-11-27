"""Tests for rate limiting."""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app import dependencies
from app.config import settings
from app.main import app


def test_rate_limit_blocks_excessive_requests():
    """With a limit of 1 per minute, the second request in the same minute gets 429."""
    original_rate = settings.RATE_LIMIT_PER_MINUTE
    try:
        settings.RATE_LIMIT_PER_MINUTE = 1
        dependencies.memory_counts.clear()

        client = TestClient(app)
        with patch("app.dependencies.redis_client", None), patch("app.routers.query.guard") as mock_guard:
            mock_guard.return_value = (True, "blocked")
            response1 = client.post("/query", json={"q": "hi"})
            response2 = client.post("/query", json={"q": "hi again"})

        assert response1.status_code == 200
        assert response2.status_code == 429
    finally:
        settings.RATE_LIMIT_PER_MINUTE = original_rate
        dependencies.memory_counts.clear()


def test_rate_limit_counts_in_redis():
    """When Redis is connected, the count is kept in Redis and the key expires after 60 seconds."""
    fake_redis = MagicMock()
    fake_redis.incr.return_value = 1
    client = TestClient(app)
    with patch("app.dependencies.redis_client", fake_redis), patch("app.routers.query.guard") as mock_guard:
        mock_guard.return_value = (True, "blocked")
        response = client.post("/query", json={"q": "hi"})

    assert response.status_code == 200
    fake_redis.incr.assert_called_once_with("rate_limit:testclient")
    fake_redis.expire.assert_called_once_with("rate_limit:testclient", 60)
