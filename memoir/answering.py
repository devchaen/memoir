"""응답 생성 — CLI·웹·평가 러너가 공유하는 읽기 경로.

벡터 메모리 + 그래프 관계를 검색해 컨텍스트를 구성하고 응답을 생성한다.
"""

from __future__ import annotations

from memoir.memory import MemoryClient
from memoir.models import now_iso
from memoir.prompts import ANSWER_SYSTEM
from memoir.timeutil import format_ts_ko


async def generate_reply(
    client: MemoryClient, user_msg: str, user_id: str, now: str | None = None
) -> str:
    scored = await client.search(user_msg, user_id)
    memories = (
        "\n".join(f"- [{sm.memory.source_ts[:10]}] {sm.memory.text}" for sm in scored)
        or "(아직 저장된 메모리 없음)"
    )
    edges = await client.search_graph(user_msg, user_id)
    relations = (
        "\n".join(f"- [{e.created_at[:10]}] {e.text()}" for e in edges) or "(없음)"
    )
    with client.metrics.measure("total"):
        return await client.llm.text(
            ANSWER_SYSTEM.format(
                now=format_ts_ko(now or now_iso()),
                memories=memories,
                relations=relations,
            ),
            user_msg,
        )
