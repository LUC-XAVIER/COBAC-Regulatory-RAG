import math
import threading
import time
from collections import deque
from typing import Protocol, runtime_checkable

from fastapi import Request


@runtime_checkable
class RateLimiterBackend(Protocol):
    """Redis-ready interface for sliding-window rate limiters."""

    limit: int
    window: int

    def allow(self, key: str, now: float | None = None) -> bool: ...

    def retry_after(self, key: str, now: float | None = None) -> int: ...

    def reset(self) -> None: ...


class InMemoryRateLimiter:
    """Sliding-window limiter kept in memory. Fine for one server process; with several
    processes or servers swap in a Redis-backed RateLimiterBackend implementation."""

    def __init__(self, limit: int, window_seconds: int):
        self.limit = limit
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            if len(self._hits) > 10_000:  # forget keys that have gone quiet
                for k in [k for k, v in self._hits.items() if not v or v[-1] <= now - self.window]:
                    del self._hits[k]
            return True

    def retry_after(self, key: str, now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits.get(key)
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if not hits or len(hits) < self.limit:
                return 1
            remaining = hits[0] + self.window - now
            return max(1, math.ceil(remaining))

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


# Backwards-compatible alias for existing callers
RateLimiter = InMemoryRateLimiter


def build_rate_limiter(
    limit: int,
    window_seconds: int,
    backend: str = "memory",
) -> RateLimiterBackend:
    """Factory that returns a RateLimiterBackend. Swap backend='redis' when scaling horizontally."""
    if backend == "memory":
        return InMemoryRateLimiter(limit=limit, window_seconds=window_seconds)
    raise ValueError(f"Unsupported rate limiter backend: {backend!r}")


def rate_limit_key(request: Request | None, *, user=None) -> str:
    """Derive a stable per-user quota key when authenticated, or per-IP key otherwise."""
    if user is not None:
        return f"user:{user.id}"
    ip = request.client.host if request is not None and request.client else "unknown"
    return f"ip:{ip}"
