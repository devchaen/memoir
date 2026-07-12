"""테스트용 가짜 구현 — 네트워크·torch 없이 파이프라인 로직을 검증한다."""

from __future__ import annotations

import hashlib
import math


class FakeEmbedder:
    """텍스트 해시 기반 결정적 임베딩. 같은 텍스트 = 같은 벡터.

    similar_groups로 특정 텍스트들을 같은 벡터로 묶어 '의미적 유사'를 흉내낼 수 있다.
    """

    dim = 8

    def __init__(self, similar_groups: list[set[str]] | None = None):
        self.groups = similar_groups or []

    def _key(self, text: str) -> str:
        for g in self.groups:
            if text in g:
                return sorted(g)[0]
        return text

    async def embed(self, text: str) -> list[float]:
        h = hashlib.sha256(self._key(text).encode()).digest()
        vec = [b / 255.0 for b in h[: self.dim]]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(t) for t in texts]


class ScriptedLLM:
    """호출 순서대로 미리 정해둔 응답을 반환하는 LLM."""

    def __init__(self, json_responses=None, tool_responses=None, text_responses=None):
        self.json_responses = list(json_responses or [])
        self.tool_responses = list(tool_responses or [])
        self.text_responses = list(text_responses or [])
        self.tool_prompts: list[str] = []  # 검증용: 갱신 프롬프트에 뭐가 들어갔나

    async def json(self, system: str, user: str) -> dict:
        return self.json_responses.pop(0)

    async def text(self, system: str, user: str) -> str:
        return self.text_responses.pop(0) if self.text_responses else "요약"

    async def tool_call(self, system: str, user: str, tools: list[dict]):
        self.tool_prompts.append(user)
        return self.tool_responses.pop(0)
