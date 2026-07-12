"""대화 요약 비동기 갱신 (논문 Section 2.1의 asynchronous summary generation module).

메인 파이프라인과 독립적으로 주기적으로 실행되어, 추출 단계가 항상
최신 전역 컨텍스트(요약 S)를 사용할 수 있게 한다. 지연을 유발하지 않도록
호출부에서 asyncio.create_task로 실행하는 것을 권장.
"""

from __future__ import annotations

from memoir.llm import LLMProtocol
from memoir.prompts import SUMMARY_SYSTEM, SUMMARY_USER
from memoir.store.history import HistoryStore


async def refresh_summary(
    llm: LLMProtocol, history: HistoryStore, conv_id: str
) -> str | None:
    """마지막 요약 이후의 새 메시지를 반영해 요약을 갱신한다."""
    old_summary, last_id = history.get_summary(conv_id)
    new_msgs = history.messages_since(conv_id, last_id)
    if not new_msgs:
        return None

    role_ko = {"user": "사용자", "assistant": "어시스턴트"}
    formatted = "\n".join(f"{role_ko.get(r, r)}: {c}" for _, r, c in new_msgs)
    updated = await llm.text(
        SUMMARY_SYSTEM,
        SUMMARY_USER.format(old_summary=old_summary, new_messages=formatted),
    )
    history.save_summary(conv_id, updated.strip(), new_msgs[-1][0])
    return updated.strip()
