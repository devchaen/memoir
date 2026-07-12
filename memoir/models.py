"""데이터 모델."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class Op(str, Enum):
    """논문 Algorithm 1의 4가지 메모리 연산."""

    ADD = "ADD"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    NOOP = "NOOP"


@dataclass
class Memory:
    """벡터 스토어에 저장되는 메모리 레코드.

    text 예: "[2026-07-12] 사용자는 채식주의자이고 유제품을 피한다"
    source_ts: 원본 발화 시각 — temporal reasoning의 핵심.
    deleted: soft delete 플래그 (논문의 물리 삭제 대신 무효 표시).
    """

    text: str
    user_id: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source_ts: str = field(default_factory=now_iso)
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    deleted: bool = False

    def payload(self) -> dict:
        return {
            "text": self.text,
            "user_id": self.user_id,
            "source_ts": self.source_ts,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "deleted": self.deleted,
        }

    @classmethod
    def from_payload(cls, id: str, p: dict) -> "Memory":
        return cls(
            id=id,
            text=p["text"],
            user_id=p["user_id"],
            source_ts=p.get("source_ts", ""),
            created_at=p.get("created_at", ""),
            updated_at=p.get("updated_at", ""),
            deleted=p.get("deleted", False),
        )


@dataclass
class MemoryEvent:
    """한 번의 갱신 판단 결과 — CLI 로그 뷰어와 감사 로그의 단위."""

    op: Op
    memory_id: str
    text: str                     # 연산 후 텍스트 (NOOP/DELETE면 대상/후보 텍스트)
    prev_text: str | None = None  # UPDATE/DELETE 시 이전 텍스트
    ts: str = field(default_factory=now_iso)


@dataclass
class ScoredMemory:
    memory: Memory
    score: float
