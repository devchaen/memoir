"""임베딩. 기본 구현은 bge-m3 로컬 추론(sentence-transformers).

테스트에서는 Embedder 프로토콜을 만족하는 가짜 구현으로 대체한다.
sentence-transformers(torch)는 무겁기 때문에 지연 임포트한다.
"""

from __future__ import annotations

import asyncio
from typing import Protocol


class Embedder(Protocol):
    dim: int

    async def embed(self, text: str) -> list[float]: ...

    async def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class BgeM3Embedder:
    """BAAI/bge-m3 로컬 임베딩 (dense, dim=1024).

    최초 호출 시 모델을 다운로드/로드한다 (~2GB). CPU에서도 동작.
    동기 추론을 asyncio.to_thread로 감싸 이벤트 루프를 막지 않는다.
    """

    def __init__(self, model_name: str = "BAAI/bge-m3", dim: int = 1024):
        self.model_name = model_name
        self.dim = dim
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # lazy

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vecs = model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vecs]

    async def embed(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._encode, [text]))[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._encode, texts)
