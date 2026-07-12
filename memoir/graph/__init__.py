"""Mem0^g (논문 Section 2.2) — 그래프 메모리 확장 (Phase 4).

- 메모리를 방향성 라벨 그래프 G=(V,E,L)로 저장
- 기본 백엔드: NetworkX (인프로세스, JSON 영속화)
- 옵셔널 백엔드: Neo4j (논문 설정, docker compose + pip install ".[graph]")
- 취향 큐레이터 컨셉: (사용자)-[prefers]->(매운맛), (사용자)-[visited]->(연남동 파스타집)

논문상 기대 효과: temporal J +2.6, open-domain J +2.8 / 비용: 토큰 ~2배, 지연 증가.
"""

from memoir.graph.base import BaseGraphStore
from memoir.graph.models import Edge, GraphEvent, Node
from memoir.graph.networkx_store import NetworkXGraphStore
from memoir.graph.pipeline import GraphMemory

__all__ = [
    "BaseGraphStore",
    "Edge",
    "GraphEvent",
    "GraphMemory",
    "NetworkXGraphStore",
    "Node",
]
