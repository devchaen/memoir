"""그래프 스토어 추상 인터페이스 — 백엔드(NetworkX/Neo4j) 교체 가능.

스토어는 저장 프리미티브만 담당하고, 노드 해소·충돌 감지·이중 검색 같은
파이프라인 로직은 backend-agnostic한 GraphMemory(pipeline.py)에 둔다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from memoir.graph.models import Edge, Node


class BaseGraphStore(ABC):
    @abstractmethod
    def add_node(self, node: Node) -> None: ...

    @abstractmethod
    def nodes(self, user_id: str) -> list[Node]: ...

    @abstractmethod
    def add_edge(self, edge: Edge) -> None: ...

    @abstractmethod
    def edges(self, user_id: str, valid_only: bool = True) -> list[Edge]: ...

    @abstractmethod
    def edges_from(self, node_id: str, user_id: str) -> list[Edge]:
        """해당 노드에서 나가는 유효한 엣지."""
        ...

    @abstractmethod
    def edges_touching(self, node_id: str, user_id: str) -> list[Edge]:
        """해당 노드로 들어오거나 나가는 유효한 엣지 (entity-centric 검색용)."""
        ...

    @abstractmethod
    def invalidate_edge(self, edge_id: str) -> None: ...
