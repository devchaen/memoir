"""추출 단계 (논문 Section 2.1 Extraction).

프롬프트 P = (요약 S, 최근 메시지 {m_{t-m}..m_{t-2}}, 새 메시지 쌍 (m_{t-1}, m_t))
→ LLM이 핵심 사실 후보 Ω = {ω₁..ωₙ}을 추출.
"""

from __future__ import annotations

from memoir.llm import LLMProtocol
from memoir.prompts import EXTRACTION_SYSTEM, EXTRACTION_USER
from memoir.timeutil import format_ts_ko


def _format_messages(messages: list[tuple[str, str]]) -> str:
    if not messages:
        return "(없음)"
    role_ko = {"user": "사용자", "assistant": "어시스턴트"}
    return "\n".join(f"{role_ko.get(r, r)}: {c}" for r, c in messages)


async def extract_facts(
    llm: LLMProtocol,
    user_msg: str,
    assistant_msg: str,
    summary: str,
    recent: list[tuple[str, str]],
    timestamp: str,
) -> list[str]:
    """새 메시지 쌍에서 기억할 사실 목록을 추출한다. 없으면 빈 리스트."""
    user_prompt = EXTRACTION_USER.format(
        timestamp=format_ts_ko(timestamp),  # 요일 포함 — 요일 기반 상대 시간 계산용
        summary=summary,
        recent_messages=_format_messages(recent),
        user_msg=user_msg,
        assistant_msg=assistant_msg,
    )
    result = await llm.json(EXTRACTION_SYSTEM, user_prompt)
    facts = result.get("facts", [])
    return [f.strip() for f in facts if isinstance(f, str) and f.strip()]
