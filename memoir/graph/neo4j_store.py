"""Neo4j 그래프 스토어 (옵셔널 어댑터, 논문 설정) — pip install ".[graph]" + docker compose up.

동일한 BaseGraphStore 인터페이스를 구현하므로 config에서 backend만 바꾸면 된다.
브라우저 시각화: http://localhost:7474 (전체 그래프: MATCH (n)-[r]->(m) RETURN n,r,m)

참고: 노드 해소(유사도 비교)는 파이프라인이 nodes()를 받아 수행하므로,
대규모에서는 Neo4j 벡터 인덱스로 옮기는 것이 다음 최적화 지점이다.
"""

from __future__ import annotations

from memoir.graph.base import BaseGraphStore
from memoir.graph.models import Edge, Node


class Neo4jGraphStore(BaseGraphStore):
    def __init__(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase  # lazy — optional dependency

        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    def _run(self, query: str, **params):
        with self.driver.session() as session:
            return list(session.run(query, **params))

    # ------------------------------------------------------------- 노드

    def add_node(self, node: Node) -> None:
        self._run(
            "MERGE (n:Entity {id: $id}) "
            "SET n.name=$name, n.type=$type, n.embedding=$embedding, n.user_id=$user_id",
            id=node.id, name=node.name, type=node.type,
            embedding=node.embedding, user_id=node.user_id,
        )

    def nodes(self, user_id: str) -> list[Node]:
        rows = self._run(
            "MATCH (n:Entity {user_id: $uid}) "
            "RETURN n.id AS id, n.name AS name, n.type AS type, n.embedding AS embedding",
            uid=user_id,
        )
        return [
            Node(id=r["id"], name=r["name"], type=r["type"],
                 embedding=r["embedding"], user_id=user_id)
            for r in rows
        ]

    # ------------------------------------------------------------- 엣지

    def add_edge(self, edge: Edge) -> None:
        self._run(
            "MATCH (s:Entity {id: $sid}), (t:Entity {id: $tid}) "
            "CREATE (s)-[:REL {id: $id, relation: $rel, source: $src, target: $dst, "
            "embedding: $emb, user_id: $uid, created_at: $ts, valid: true}]->(t)",
            sid=edge.source_id, tid=edge.target_id, id=edge.id, rel=edge.relation,
            src=edge.source, dst=edge.target, emb=edge.embedding,
            uid=edge.user_id, ts=edge.created_at,
        )

    _EDGE_RETURN = (
        "RETURN r.id AS id, s.id AS source_id, t.id AS target_id, r.source AS source, "
        "r.target AS target, r.relation AS relation, r.embedding AS embedding, "
        "r.user_id AS user_id, r.created_at AS created_at, r.valid AS valid"
    )

    @staticmethod
    def _to_edge(r) -> Edge:
        return Edge(
            id=r["id"], source_id=r["source_id"], target_id=r["target_id"],
            source=r["source"], target=r["target"], relation=r["relation"],
            embedding=r["embedding"], user_id=r["user_id"],
            created_at=r["created_at"], valid=r["valid"],
        )

    def edges(self, user_id: str, valid_only: bool = True) -> list[Edge]:
        cond = "AND r.valid = true" if valid_only else ""
        rows = self._run(
            f"MATCH (s:Entity)-[r:REL]->(t:Entity) WHERE r.user_id=$uid {cond} "
            f"{self._EDGE_RETURN} ORDER BY r.created_at",
            uid=user_id,
        )
        return [self._to_edge(r) for r in rows]

    def edges_from(self, node_id: str, user_id: str) -> list[Edge]:
        rows = self._run(
            "MATCH (s:Entity {id: $nid})-[r:REL]->(t:Entity) "
            f"WHERE r.user_id=$uid AND r.valid=true {self._EDGE_RETURN}",
            nid=node_id, uid=user_id,
        )
        return [self._to_edge(r) for r in rows]

    def edges_touching(self, node_id: str, user_id: str) -> list[Edge]:
        rows = self._run(
            "MATCH (s:Entity)-[r:REL]->(t:Entity) "
            "WHERE (s.id=$nid OR t.id=$nid) AND r.user_id=$uid AND r.valid=true "
            f"{self._EDGE_RETURN}",
            nid=node_id, uid=user_id,
        )
        return [self._to_edge(r) for r in rows]

    def invalidate_edge(self, edge_id: str) -> None:
        self._run(
            "MATCH ()-[r:REL {id: $id}]->() SET r.valid=false", id=edge_id
        )
