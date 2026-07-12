"""그래프 메모리 데이터 모델 (논문 Section 2.2의 G=(V,E,L))."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field


@dataclass
class Node:
    """엔티티 노드: 이름 + 타입(L) + 임베딩."""

    name: str            # 예: "사용자", "디카페인", "연남동 파스타집"
    type: str            # Person | Location | Event | Object | Concept
    embedding: list[float]
    user_id: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class Edge:
    """관계 엣지 (vs, r, vd). 모순 시 물리 삭제 대신 valid=False (temporal reasoning 보존)."""

    source_id: str
    target_id: str
    source: str          # 노드 이름 (표시·프롬프트용)
    target: str
    relation: str        # prefers, dislikes, visited, lives_in, works_at ...
    embedding: list[float]  # "source relation target" 텍스트 임베딩 (의미적 트리플릿 검색용)
    user_id: str
    created_at: str = ""
    valid: bool = True
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def text(self) -> str:
        return f"({self.source})-[{self.relation}]->({self.target})"


@dataclass
class GraphEvent:
    """그래프 연산 로그 (CLI 뷰어용)."""

    kind: str            # "add" | "invalidate"
    edge_text: str
