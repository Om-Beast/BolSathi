"""In-memory per-IP limits: concurrent sessions, turns per minute/day, API calls per minute.

Single-replica by design (the demo runs one container). With several replicas this moves to Redis
with the same interface. Memory is bounded: idle keys are pruned.
"""

import time
from collections import defaultdict, deque


class SlidingWindow:
    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = limit
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._last_prune = time.monotonic()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        q = self._hits[key]
        while q and now - q[0] >= self.window_s:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        self._maybe_prune(now)
        return True

    def retry_after(self, key: str, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        q = self._hits.get(key)
        return max(0.0, self.window_s - (now - q[0])) if q else 0.0

    def _maybe_prune(self, now: float) -> None:
        if now - self._last_prune < 60:
            return
        self._last_prune = now
        for k in [k for k, q in self._hits.items() if not q or now - q[-1] >= self.window_s]:
            del self._hits[k]


class Limits:
    def __init__(self, settings) -> None:
        self.turns_minute = SlidingWindow(settings.turns_per_ip_per_minute, 60)
        self.turns_day = SlidingWindow(settings.turns_per_ip_per_day, 86_400)
        self.api_minute = SlidingWindow(settings.api_requests_per_ip_per_minute, 60)
        self.max_sessions_per_ip = settings.max_sessions_per_ip
        self.sessions: dict[str, int] = defaultdict(int)

    def allow_turn(self, ip: str) -> tuple[bool, str]:
        if not self.turns_minute.allow(ip):
            return False, "minute"
        if not self.turns_day.allow(ip):
            return False, "day"
        return True, ""

    def open_session(self, ip: str) -> bool:
        if self.sessions[ip] >= self.max_sessions_per_ip:
            return False
        self.sessions[ip] += 1
        return True

    def close_session(self, ip: str) -> None:
        self.sessions[ip] = max(0, self.sessions[ip] - 1)
        if not self.sessions[ip]:
            del self.sessions[ip]
