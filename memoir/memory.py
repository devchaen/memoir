"""MemoryClient — 파사드. 추출·갱신·검색·이력·그래프·지연계측을 하나의 인터페이스로 묶는다.

읽기(search)는 동기적으로 빠르게, 쓰기(add)는 호출부가 백그라운드 태스크/큐로
돌릴 수 있게 설계했다 (논문의 읽기/쓰기 경로 분리 원칙).
사용자 단위 asyncio 락으로 갱신 경쟁 조건을 방지한다.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict

from memoir.config import Settings, settings as default_settings
from memoir.embeddings import Embedder
from memoir.graph.models import GraphEvent
from memoir.graph.pipeline import GraphMemory
from memoir.llm import LLMProtocol
from memoir.metrics import Metrics
from memoir.models import Memory, MemoryEvent, now_iso
from memoir.pipeline import apply_fact, extract_facts, refresh_summary
from memoir.store import HistoryStore, VectorStore


class MemoryClient:
    def __init__(
        self,
        llm: LLMProtocol,
        embedder: Embedder,
        vectors: VectorStore,
        history: HistoryStore,
        config: Settings | None = None,
        graph: GraphMemory | None = None,
    ):
        self.llm = llm
        self.embedder = embedder
        self.vectors = vectors
        self.history = history
        self.config = config or default_settings
        self.graph = graph
        self.metrics = Metrics(history.conn)
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    @classmethod
    def from_settings(cls, config: Settings | None = None) -> "MemoryClient":
        """실제 백엔드(OpenAI + bge-m3 + Qdrant 로컬 + SQLite [+ 그래프])로 조립."""
        from memoir.embeddings import BgeM3Embedder
        from memoir.llm import OpenAILLM

        cfg = config or default_settings
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        llm = OpenAILLM(cfg.llm_model)
        embedder = BgeM3Embedder(cfg.embed_model, cfg.embed_dim)

        graph = None
        if cfg.graph_enabled:
            if cfg.graph_backend == "neo4j":
                from memoir.graph.neo4j_store import Neo4jGraphStore

                store = Neo4jGraphStore(cfg.neo4j_uri, cfg.neo4j_user, cfg.neo4j_password)
            else:
                from memoir.graph.networkx_store import NetworkXGraphStore

                store = NetworkXGraphStore(cfg.data_dir / "graph.json")
            graph = GraphMemory(
                store, llm, embedder,
                node_threshold=cfg.node_threshold,
                triplet_threshold=cfg.triplet_threshold,
            )

        return cls(
            llm=llm,
            embedder=embedder,
            vectors=VectorStore(cfg.data_dir / "qdrant", dim=cfg.embed_dim),
            history=HistoryStore(cfg.data_dir / "memoir.db"),
            config=cfg,
            graph=graph,
        )

    # ------------------------------------------------------------------ 쓰기

    async def add(
        self,
        user_msg: str,
        assistant_msg: str,
        user_id: str,
        conv_id: str,
        ts: str | None = None,
    ) -> tuple[list[MemoryEvent], list[GraphEvent]]:
        """메시지 쌍 하나를 처리: 저장 → 추출 → 갱신 [→ 그래프 갱신].

        ts: 발화 시각 재정의 (평가 하네스에서 과거 세션 재현용). 기본은 현재 시각.
        """
        with self.metrics.measure("write"):
            first_new_id = self.history.add_message(conv_id, user_id, "user", user_msg)
            self.history.add_message(conv_id, user_id, "assistant", assistant_msg)

            summary, _ = self.history.get_summary(conv_id)
            recent = self.history.recent_messages(
                conv_id, self.config.recent_window, before_id=first_new_id
            )
            ts = ts or now_iso()

            facts = await extract_facts(
                self.llm, user_msg, assistant_msg, summary, recent, ts
            )

            events: list[MemoryEvent] = []
            graph_events: list[GraphEvent] = []
            async with self._locks[user_id]:  # 동일 사용자 동시 갱신 방지
                for fact in facts:
                    events.append(
                        await apply_fact(
                            fact,
                            user_id,
                            ts,
                            llm=self.llm,
                            embedder=self.embedder,
                            vectors=self.vectors,
                            history=self.history,
                            top_similar=self.config.top_similar,
                        )
                    )
                if self.graph is not None and facts:
                    graph_events = await self.graph.process_facts(facts, user_id, ts)

        # 요약은 N턴마다 비동기 갱신 (메인 경로 비블로킹)
        if self.history.turn_count(conv_id) % self.config.summary_refresh_every == 0:
            asyncio.create_task(refresh_summary(self.llm, self.history, conv_id))

        return events, graph_events

    # ------------------------------------------------------------------ 읽기

    async def search(self, query: str, user_id: str, limit: int | None = None):
        with self.metrics.measure("search"):
            vec = await self.embedder.embed(query)
            return self.vectors.search(
                vec, user_id=user_id, limit=limit or self.config.search_limit
            )

    async def search_graph(self, query: str, user_id: str, limit: int = 10):
        """그래프 이중 검색 (entity-centric + semantic triplet). 그래프 비활성 시 []."""
        if self.graph is None:
            return []
        with self.metrics.measure("graph_search"):
            return await self.graph.search(query, user_id, limit=limit)

    def get_all(self, user_id: str) -> list[Memory]:
        return self.vectors.get_all(user_id)

    def get_history(self, memory_id: str) -> list[MemoryEvent]:
        return self.history.events_for(memory_id)

    def forget(self, memory_id: str) -> None:
        """사용자 명시 삭제 (GDPR 삭제권 대응). soft delete."""
        self.vectors.soft_delete(memory_id)
