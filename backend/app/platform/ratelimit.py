"""Token-bucket rate limiting (FR-PLT-05, NFR-SEC-05).

`InMemoryRateLimiter` is the dev/single-process implementation. Production runs several API
replicas, so the limiter must be shared: `RedisRateLimiter` is the interface-compatible PENDING
implementation (needs the managed Redis from docs/ops/production.md; not called anywhere yet).
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    retry_after_s: float = 0.0
    remaining: float = 0.0
    limit: int = 0


class RateLimiter(Protocol):
    def hit(self, key: str, *, rate_per_s: float, burst: int, cost: float = 1.0) -> RateDecision: ...


class InMemoryRateLimiter:
    """Thread-safe token buckets keyed by caller (API key, user or client IP). LRU-bounded."""

    def __init__(self, max_keys: int = 100_000, clock: Callable[[], float] = time.monotonic) -> None:
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()  # key -> (tokens, last_ts)
        self._lock = threading.Lock()
        self._max_keys = max_keys
        self._clock = clock

    def hit(self, key: str, *, rate_per_s: float, burst: int, cost: float = 1.0) -> RateDecision:
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.pop(key, (float(burst), now))
            tokens = min(float(burst), tokens + (now - last) * rate_per_s)
            if tokens >= cost:
                tokens -= cost
                allowed, retry = True, 0.0
            else:
                allowed, retry = False, (cost - tokens) / rate_per_s
            self._buckets[key] = (tokens, now)
            while len(self._buckets) > self._max_keys:
                self._buckets.popitem(last=False)
        return RateDecision(allowed, math.ceil(retry * 10) / 10, tokens, burst)


class RedisRateLimiter:
    """PENDING (needs managed Redis): same token bucket as an atomic Lua script (GCRA-style) keyed by
    `rl:{key}` with TTL = burst / rate. Kept as a stub so configuration errors are explicit."""

    def __init__(self, url: str) -> None:
        self.url = url

    def hit(self, key: str, *, rate_per_s: float, burst: int, cost: float = 1.0) -> RateDecision:
        raise NotImplementedError(
            "RedisRateLimiter is PENDING (no managed Redis yet). Set DE_RATE_LIMIT_BACKEND=memory."
        )


def make_rate_limiter(backend: str, redis_url: str | None = None) -> RateLimiter:
    if backend == "redis":
        if not redis_url:
            raise ValueError("DE_RATE_LIMIT_BACKEND=redis needs DE_REDIS_URL (PENDING).")
        return RedisRateLimiter(redis_url)
    return InMemoryRateLimiter()
