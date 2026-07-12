"""NetworkX 기반 그래프 스토어 (기본 백엔드) — 설치·도커 불필요.

MultiDiGraph에 노드/엣지를 담고 JSON 파일로 영속화한다.
개인 회고 규모(수백~수천 노드)에는 충분하며, 인터페이스가 같으므로
규모가 커지면 Neo4jGraphStore로 교체하면 된다.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from memoir.graph.base import BaseGraphStore
from memoir.graph.models import Edge, Node


class NetworkXGraphStore(BaseGraphStore):
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.g = nx.MultiDiGraph()
        self._load()

    # ------------------------------------------------------------- 노드

    def add_node(self, node: Node) -> None:
        self.g.add_node(
            node.id,
            name=node.name,
            type=node.type,
            embedding=node.embedding,
            user_id=node.user_id,
        )
        self._save()

    def nodes(self, user_id: str) -> list[Node]:
        return [
            Node(id=nid, **{k: d[k] for k in ("name", "type", "embedding", "user_id")})
            for nid, d in self.g.nodes(data=True)
            if d.get("user_id") == user_id
        ]

    # ------------------------------------------------------------- 엣지

    def add_edge(self, edge: Edge) -> None:
        self.g.add_edge(
            edge.source_id,
            edge.target_id,
            key=edge.id,
            source=edge.source,
            target=edge.target,
            relation=edge.relation,
            embedding=edge.embedding,
            user_id=edge.user_id,
            created_at=edge.created_at,
            valid=edge.valid,
        )
        self._save()

    def _to_edge(self, u: str, v: str, key: str, d: dict) -> Edge:
        return Edge(
            id=key,
            source_id=u,
            target_id=v,
            source=d["source"],
            target=d["target"],
            relation=d["relation"],
            embedding=d["embedding"],
            user_id=d["user_id"],
            created_at=d.get("created_at", ""),
            valid=d.get("valid", True),
        )

    def edges(self, user_id: str, valid_only: bool = True) -> list[Edge]:
        out = []
        for u, v, key, d in self.g.edges(keys=True, data=True):
            if d.get("user_id") != user_id:
                continue
            if valid_only and not d.get("valid", True):
                continue
            out.append(self._to_edge(u, v, key, d))
        return sorted(out, key=lambda e: e.created_at)

    def edges_from(self, node_id: str, user_id: str) -> list[Edge]:
        return [
            self._to_edge(u, v, k, d)
            for u, v, k, d in self.g.out_edges(node_id, keys=True, data=True)
            if d.get("user_id") == user_id and d.get("valid", True)
        ]

    def edges_touching(self, node_id: str, user_id: str) -> list[Edge]:
        if node_id not in self.g:
            return []
        seen: dict[str, Edge] = {}
        for u, v, k, d in list(self.g.out_edges(node_id, keys=True, data=True)) + list(
            self.g.in_edges(node_id, keys=True, data=True)
        ):
            if d.get("user_id") == user_id and d.get("valid", True):
                seen[k] = self._to_edge(u, v, k, d)
        return list(seen.values())

    def invalidate_edge(self, edge_id: str) -> None:
        for u, v, k, d in self.g.edges(keys=True, data=True):
            if k == edge_id:
                d["valid"] = False
                break
        self._save()

    # ------------------------------------------------------------- 영속화

    def _save(self) -> None:
        if self.path is None:  # 테스트: 인메모리
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = nx.node_link_data(self.g, edges="links")
        self.path.write_text(json.dumps(data, ensure_ascii=False))

    def _load(self) -> None:
        if self.path and self.path.exists():
            data = json.loads(self.path.read_text())
            self.g = nx.node_link_graph(
                data, directed=True, multigraph=True, edges="links"
            )
