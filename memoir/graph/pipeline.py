"""GraphMemory — 그래프 파이프라인 (논문 Section 2.2, backend-agnostic).

- 추출: ① 엔티티 추출 → ② 관계 트리플릿 생성 (2단계 LLM)
- 갱신: 노드 해소(임베딩 유사도 ≥ t면 기존 노드 재사용) + LLM 충돌 감지
  → 모순 관계는 valid=false 무효화 (물리 삭제 금지, temporal reasoning 보존)
- 검색: 엔티티 중심(앵커 노드의 인접 엣지) + 의미적 트리플릿(쿼리 vs 엣지 임베딩) 이중 전략
"""

from __future__ import annotations

import json

from memoir.embeddings import Embedder
from memoir.graph.base import BaseGraphStore
from memoir.graph.models import Edge, GraphEvent, Node
from memoir.graph.prompts import (
    CONFLICT_SYSTEM,
    CONFLICT_USER,
    ENTITY_SYSTEM,
    ENTITY_USER,
    QUERY_ENTITY_SYSTEM,
    RELATION_SYSTEM,
    RELATION_USER,
)
from memoir.llm import LLMProtocol


def dot(a: list[float], b: list[float]) -> float:
    """코사인 유사도 (임베딩이 정규화되어 있으므로 내적과 동일)."""
    return sum(x * y for x, y in zip(a, b))


class GraphMemory:
    def __init__(
        self,
        store: BaseGraphStore,
        llm: LLMProtocol,
        embedder: Embedder,
        node_threshold: float = 0.85,     # 논문의 t: 노드 해소 유사도 임계값
        triplet_threshold: float = 0.45,  # 의미적 트리플릿 검색 임계값
    ):
        self.store = store
        self.llm = llm
        self.embedder = embedder
        self.node_threshold = node_threshold
        self.triplet_threshold = triplet_threshold

    # ------------------------------------------------------------------ 갱신

    async def process_facts(
        self, facts: list[str], user_id: str, source_ts: str
    ) -> list[GraphEvent]:
        """추출된 사실들에서 트리플릿을 뽑아 그래프에 반영한다."""
        if not facts:
            return []
        facts_text = "\n".join(f"- {f}" for f in facts)

        # ① 엔티티 추출
        ent_result = await self.llm.json(ENTITY_SYSTEM, ENTITY_USER.format(facts=facts_text))
        entities = [
            e for e in ent_result.get("entities", [])
            if isinstance(e, dict) and e.get("name")
        ]
        if not entities:
            return []

        # ② 관계 트리플릿 생성
        rel_result = await self.llm.json(
            RELATION_SYSTEM,
            RELATION_USER.format(
                facts=facts_text,
                entities=json.dumps(entities, ensure_ascii=False),
            ),
        )
        events: list[GraphEvent] = []
        for t in rel_result.get("triplets", []):
            if not all(t.get(k) for k in ("source", "relation", "target")):
                continue
            events.extend(await self._upsert_triplet(t, user_id, source_ts))
        return events

    async def _resolve_node(self, name: str, type_: str, user_id: str) -> Node:
        """노드 해소: 유사도 ≥ threshold면 기존 노드 재사용, 아니면 생성."""
        vec = await self.embedder.embed(name)
        best, best_score = None, 0.0
        for node in self.store.nodes(user_id):
            score = dot(vec, node.embedding)
            if score > best_score:
                best, best_score = node, score
        if best is not None and best_score >= self.node_threshold:
            return best
        node = Node(name=name, type=type_ or "Concept", embedding=vec, user_id=user_id)
        self.store.add_node(node)
        return node

    async def _upsert_triplet(
        self, t: dict, user_id: str, source_ts: str
    ) -> list[GraphEvent]:
        src = await self._resolve_node(t["source"], t.get("source_type", ""), user_id)
        dst = await self._resolve_node(t["target"], t.get("target_type", ""), user_id)

        edge = Edge(
            source_id=src.id,
            target_id=dst.id,
            source=src.name,
            target=dst.name,
            relation=t["relation"],
            embedding=await self.embedder.embed(f"{src.name} {t['relation']} {dst.name}"),
            user_id=user_id,
            created_at=source_ts,
        )

        events: list[GraphEvent] = []

        # 충돌 감지: 같은 출발 노드의 기존 관계와 모순 여부를 LLM이 판정
        existing = self.store.edges_from(src.id, user_id)
        if existing:
            result = await self.llm.json(
                CONFLICT_SYSTEM,
                CONFLICT_USER.format(
                    new_edge=edge.text(),
                    existing_edges="\n".join(f"- id={e.id} | {e.text()}" for e in existing),
                ),
            )
            existing_ids = {e.id: e for e in existing}
            for eid in result.get("invalidate", []):
                if eid in existing_ids:  # LLM 환각 id 무시
                    self.store.invalidate_edge(eid)
                    events.append(GraphEvent("invalidate", existing_ids[eid].text()))

        # 동일 트리플릿이 이미 있으면 중복 추가 방지
        if any(
            e.source_id == edge.source_id
            and e.target_id == edge.target_id
            and e.relation == edge.relation
            for e in self.store.edges_from(src.id, user_id)
        ):
            return events

        self.store.add_edge(edge)
        events.append(GraphEvent("add", edge.text()))
        return events

    # ------------------------------------------------------------------ 검색 (이중 전략)

    async def search(self, query: str, user_id: str, limit: int = 10) -> list[Edge]:
        results: dict[str, Edge] = {}

        # ① 엔티티 중심: 쿼리 엔티티 → 앵커 노드 → 인접 유효 엣지
        ent_result = await self.llm.json(QUERY_ENTITY_SYSTEM, query)
        names = [n for n in ent_result.get("entities", []) if isinstance(n, str)]
        all_nodes = self.store.nodes(user_id)
        for name in names:
            vec = await self.embedder.embed(name)
            for node in all_nodes:
                if dot(vec, node.embedding) >= self.node_threshold:
                    for e in self.store.edges_touching(node.id, user_id):
                        results[e.id] = e

        # ② 의미적 트리플릿: 쿼리 임베딩 vs 엣지 임베딩
        qvec = await self.embedder.embed(query)
        scored = [
            (dot(qvec, e.embedding), e)
            for e in self.store.edges(user_id, valid_only=True)
        ]
        for score, e in sorted(scored, key=lambda x: -x[0]):
            if score >= self.triplet_threshold and len(results) < limit:
                results.setdefault(e.id, e)

        return list(results.values())[:limit]

    def get_all(self, user_id: str, valid_only: bool = True) -> list[Edge]:
        return self.store.edges(user_id, valid_only=valid_only)
