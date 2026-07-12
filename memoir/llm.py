"""LLM 래퍼. OpenAI SDK 기반 (모델: gpt-4o-mini, 논문 설정).

세 가지 호출 패턴만 노출한다:
- json(): JSON 모드 응답 (추출·충돌 감지 등)
- text(): 일반 텍스트 응답 (요약·답변 생성)
- tool_call(): function calling 1회 강제 (갱신 연산 선택)

테스트에서는 동일 시그니처의 가짜 구현으로 대체한다.
"""

from __future__ import annotations

import json
from typing import Any, Protocol


class LLMProtocol(Protocol):
    async def json(self, system: str, user: str) -> dict: ...

    async def text(self, system: str, user: str) -> str: ...

    async def tool_call(
        self, system: str, user: str, tools: list[dict]
    ) -> tuple[str, dict]: ...


class OpenAILLM:
    def __init__(self, model: str = "gpt-4o-mini"):
        from openai import AsyncOpenAI  # lazy — 테스트 환경에서 불필요한 의존 방지

        self.model = model
        self.client = AsyncOpenAI()  # OPENAI_API_KEY 환경변수 사용

    async def _chat(self, system: str, user: str, **kwargs: Any):
        return await self.client.chat.completions.create(
            model=self.model,
            temperature=0,  # 재현성 (논문 설정)
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **kwargs,
        )

    async def json(self, system: str, user: str) -> dict:
        resp = await self._chat(system, user, response_format={"type": "json_object"})
        return json.loads(resp.choices[0].message.content or "{}")

    async def text(self, system: str, user: str) -> str:
        resp = await self._chat(system, user)
        return resp.choices[0].message.content or ""

    async def tool_call(
        self, system: str, user: str, tools: list[dict]
    ) -> tuple[str, dict]:
        """정확히 하나의 tool call을 강제하고 (이름, 인자)를 반환한다."""
        resp = await self._chat(system, user, tools=tools, tool_choice="required")
        call = resp.choices[0].message.tool_calls[0]
        return call.function.name, json.loads(call.function.arguments or "{}")
