"""SQLite 기반 히스토리 스토어.

세 가지를 담당한다:
- messages: 대화 원문 (추출 시 최근 m개 참조용)
- events: 메모리 연산 감사 로그 (ADD/UPDATE/DELETE/NOOP, 변경 전후 텍스트)
- summaries: 대화별 요약 S (비동기 갱신)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from memoir.models import MemoryEvent, Op, now_iso

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conv_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conv_id, id);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    op TEXT NOT NULL,
    prev_text TEXT,
    new_text TEXT,
    ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_memory ON events(memory_id, id);

CREATE TABLE IF NOT EXISTS summaries (
    conv_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    last_msg_id INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class HistoryStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # ------------------------------------------------------------- messages

    def add_message(self, conv_id: str, user_id: str, role: str, content: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO messages (conv_id, user_id, role, content, ts) VALUES (?,?,?,?,?)",
            (conv_id, user_id, role, content, now_iso()),
        )
        self.conn.commit()
        return cur.lastrowid

    def recent_messages(
        self, conv_id: str, n: int, before_id: int | None = None
    ) -> list[tuple[str, str]]:
        """최근 n개 (role, content). before_id 이전 것만 — 새 메시지 쌍 제외용."""
        q = "SELECT role, content FROM messages WHERE conv_id=?"
        args: list = [conv_id]
        if before_id is not None:
            q += " AND id<?"
            args.append(before_id)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(n)
        rows = self.conn.execute(q, args).fetchall()
        return list(reversed(rows))

    def messages_since(self, conv_id: str, after_id: int) -> list[tuple[int, str, str]]:
        return self.conn.execute(
            "SELECT id, role, content FROM messages WHERE conv_id=? AND id>? ORDER BY id",
            (conv_id, after_id),
        ).fetchall()

    def turn_count(self, conv_id: str) -> int:
        (n,) = self.conn.execute(
            "SELECT COUNT(*) FROM messages WHERE conv_id=? AND role='user'", (conv_id,)
        ).fetchone()
        return n

    # ------------------------------------------------------------- events

    def add_event(self, user_id: str, event: MemoryEvent) -> None:
        self.conn.execute(
            "INSERT INTO events (memory_id, user_id, op, prev_text, new_text, ts) VALUES (?,?,?,?,?,?)",
            (event.memory_id, user_id, event.op.value, event.prev_text, event.text, event.ts),
        )
        self.conn.commit()

    def events_for(self, memory_id: str) -> list[MemoryEvent]:
        rows = self.conn.execute(
            "SELECT op, prev_text, new_text, ts FROM events WHERE memory_id=? ORDER BY id",
            (memory_id,),
        ).fetchall()
        return [
            MemoryEvent(op=Op(op), memory_id=memory_id, text=new, prev_text=prev, ts=ts)
            for op, prev, new, ts in rows
        ]

    # ------------------------------------------------------------- summaries

    def get_summary(self, conv_id: str) -> tuple[str, int]:
        row = self.conn.execute(
            "SELECT summary, last_msg_id FROM summaries WHERE conv_id=?", (conv_id,)
        ).fetchone()
        return (row[0], row[1]) if row else ("(아직 요약 없음)", 0)

    def save_summary(self, conv_id: str, summary: str, last_msg_id: int) -> None:
        self.conn.execute(
            "INSERT INTO summaries (conv_id, summary, last_msg_id, updated_at) VALUES (?,?,?,?) "
            "ON CONFLICT(conv_id) DO UPDATE SET summary=excluded.summary, "
            "last_msg_id=excluded.last_msg_id, updated_at=excluded.updated_at",
            (conv_id, summary, last_msg_id, now_iso()),
        )
        self.conn.commit()
