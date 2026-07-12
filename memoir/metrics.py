"""지연 계측 (Phase 3). 논문 Table 2와 같은 p50/p95 지표를 자체 측정한다.

kind: "search" (메모리 검색), "total" (검색+응답 생성), "write" (추출+갱신)
"""

from __future__ import annotations

import math
import sqlite3
import time
from contextlib import contextmanager

from memoir.models import now_iso

_SCHEMA = """
CREATE TABLE IF NOT EXISTS latencies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    seconds REAL NOT NULL,
    ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_latencies_kind ON latencies(kind);
"""


def percentile(values: list[float], q: float) -> float:
    """q ∈ (0,1]. 예: 0.5 → p50, 0.95 → p95."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = max(0, math.ceil(q * len(s)) - 1)
    return s[idx]


class Metrics:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def record(self, kind: str, seconds: float) -> None:
        self.conn.execute(
            "INSERT INTO latencies (kind, seconds, ts) VALUES (?,?,?)",
            (kind, seconds, now_iso()),
        )
        self.conn.commit()

    @contextmanager
    def measure(self, kind: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(kind, time.perf_counter() - t0)

    def stats(self, kind: str) -> dict:
        rows = self.conn.execute(
            "SELECT seconds FROM latencies WHERE kind=?", (kind,)
        ).fetchall()
        values = [r[0] for r in rows]
        return {
            "count": len(values),
            "p50": percentile(values, 0.50),
            "p95": percentile(values, 0.95),
        }

    def report(self) -> dict[str, dict]:
        kinds = [
            r[0]
            for r in self.conn.execute("SELECT DISTINCT kind FROM latencies").fetchall()
        ]
        return {k: self.stats(k) for k in sorted(kinds)}
