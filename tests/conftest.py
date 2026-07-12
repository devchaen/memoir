import pytest

from memoir.config import Settings
from memoir.memory import MemoryClient
from memoir.store import HistoryStore, VectorStore
from tests.fakes import FakeEmbedder, ScriptedLLM


@pytest.fixture
def make_client():
    """가짜 LLM/임베더 + 인메모리 스토어로 MemoryClient 조립."""

    def _make(llm: ScriptedLLM, embedder: FakeEmbedder | None = None) -> MemoryClient:
        emb = embedder or FakeEmbedder()
        return MemoryClient(
            llm=llm,
            embedder=emb,
            vectors=VectorStore(path=None, dim=emb.dim),
            history=HistoryStore(":memory:"),
            config=Settings(summary_refresh_every=10_000),  # 테스트 중 요약 태스크 방지
        )

    return _make
