"""
Keeps the id of the request being handled, so all logs from one request can be found together.
"""

from contextvars import ContextVar

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def set_request_id(request_id: str | None) -> None:
    """Saves the id of the current request."""
    _request_id.set(request_id)


def get_request_id() -> str | None:
    """Returns the id of the current request, or None."""
    return _request_id.get()
