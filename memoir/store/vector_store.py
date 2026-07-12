"""Qdrant 벡터 스토어 (로컬 임베디드 모드 — 별도 서버/도커 불필요).

보안 불변식: 모든 조회는 user_id 필터를 강제한다.
필터 누락 = 다른 사용자 메모리 유출이므로, user_id 없는 검색 경로를 제공하지 않는다.
DELETE는 물리 삭제 대신 deleted=true 플래그 (soft delete) — LLM 오판으로부터 복구 가능.
"""

from __future__ import annotations

from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from memoir.models import Memory, ScoredMemory, now_iso

COLLECTION = "memories"


class VectorStore:
    def __init__(self, path: str | Path | None = None, dim: int = 1024):
        # path=None이면 인메모리 (테스트용)
        self.client = (
            QdrantClient(location=":memory:")
            if path is None
            else QdrantClient(path=str(path))
        )
        self.dim = dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )

    # ------------------------------------------------------------------ 쓰기

    def upsert(self, mem: Memory, vector: list[float]) -> None:
        self.client.upsert(
            collection_name=COLLECTION,
            points=[PointStruct(id=mem.id, vector=vector, payload=mem.payload())],
        )

    def update_text(self, memory_id: str, new_text: str, vector: list[float]) -> None:
        mem = self.get(memory_id)
        if mem is None:
            raise KeyError(memory_id)
        mem.text = new_text
        mem.updated_at = now_iso()
        self.upsert(mem, vector)

    def soft_delete(self, memory_id: str) -> None:
        self.client.set_payload(
            collection_name=COLLECTION,
            payload={"deleted": True, "updated_at": now_iso()},
            points=[memory_id],
        )

    # ------------------------------------------------------------------ 읽기

    def get(self, memory_id: str) -> Memory | None:
        pts = self.client.retrieve(collection_name=COLLECTION, ids=[memory_id])
        if not pts:
            return None
        return Memory.from_payload(str(pts[0].id), pts[0].payload)

    def search(
        self, vector: list[float], user_id: str, limit: int = 10
    ) -> list[ScoredMemory]:
        """user_id 필터 강제 + deleted 제외."""
        res = self.client.query_points(
            collection_name=COLLECTION,
            query=vector,
            limit=limit,
            query_filter=self._user_filter(user_id),
        )
        return [
            ScoredMemory(Memory.from_payload(str(p.id), p.payload), p.score)
            for p in res.points
        ]

    def get_all(self, user_id: str, include_deleted: bool = False) -> list[Memory]:
        flt = (
            self._user_filter(user_id)
            if not include_deleted
            else Filter(
                must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
            )
        )
        points, _ = self.client.scroll(
            collection_name=COLLECTION, scroll_filter=flt, limit=1000
        )
        mems = [Memory.from_payload(str(p.id), p.payload) for p in points]
        return sorted(mems, key=lambda m: m.source_ts)

    @staticmethod
    def _user_filter(user_id: str) -> Filter:
        return Filter(
            must=[
                FieldCondition(key="user_id", match=MatchValue(value=user_id)),
                FieldCondition(key="deleted", match=MatchValue(value=False)),
            ]
        )
