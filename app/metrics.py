"""In-process latency histograms and counters, exposed at GET /metrics.

Kept tiny on purpose: per-stage p50/p95/p99 is what you need to reason about a voice pipeline.
Swap for Prometheus/OpenTelemetry in production; the call sites stay the same.
"""

import threading
from collections import defaultdict, deque


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round(pct / 100 * len(ordered) + 0.5)) - 1))
    return ordered[k]


class Metrics:
    def __init__(self, window: int = 5000) -> None:
        self._window = window
        self._lat: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=self._window))
        self._counters: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def observe(self, name: str, ms: float) -> None:
        with self._lock:
            self._lat[name].append(ms)

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counters[name] += n

    def summary(self) -> dict:
        with self._lock:
            lat = {k: list(v) for k, v in self._lat.items()}
            counters = dict(self._counters)
        return {
            "latency_ms": {
                name: {
                    "count": len(vals),
                    "p50": round(percentile(vals, 50), 1),
                    "p95": round(percentile(vals, 95), 1),
                    "p99": round(percentile(vals, 99), 1),
                    "mean": round(sum(vals) / len(vals), 1) if vals else 0.0,
                }
                for name, vals in sorted(lat.items())
            },
            "counters": dict(sorted(counters.items())),
        }

    def reset(self) -> None:
        with self._lock:
            self._lat.clear()
            self._counters.clear()
