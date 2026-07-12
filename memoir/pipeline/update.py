"""갱신 단계 (논문 Section 2.1 Update + Algorithm 1).

각 후보 사실에 대해:
1. 유사 메모리 top-s 검색 (벡터 임베딩)
2. LLM tool call로 ADD/UPDATE/DELETE/NOOP 중 하나 선택 (별도 분류기 없음)
3. 연산 실행 + 감사 로그 기록

논문과의 의도적 차이:
- DELETE는 물리 삭제 대신 soft delete (LLM 오판 복구 가능, Mem0^g의 invalid 표시 방식 차용)
- UPDATE는 LLM이 병합문(new_text)을 직접 생성 (논문의 "정보량 비교"를 프롬프트 조건으로 흡수)
"""

from __future__ import annotations

from memoir.embeddings import Embedder
from memoir.llm import LLMProtocol
from memoir.models import Memory, MemoryEvent, Op
from memoir.prompts import UPDATE_SYSTEM, UPDATE_TOOLS, UPDATE_USER
from memoir.store.history import HistoryStore
from memoir.store.vector_store import VectorStore


def _format_candidates(candidates) -> str:
    if not candidates:
        return "(기존 메모리 없음)"
    return "\n".join(
        f"- id={sm.memory.id} | {sm.memory.text} (유사도 {sm.score:.2f})"
        for sm in candidates
    )


async def apply_fact(
    fact: str,
    user_id: str,
    source_ts: str,
    *,
    llm: LLMProtocol,
    embedder: Embedder,
    vectors: VectorStore,
    history: HistoryStore,
    top_similar: int = 10,
    system_prompt: str | None = None,  # LOCOMO 등 도메인별 갱신 프롬프트 재정의용
) -> MemoryEvent:
    """후보 사실 하나를 메모리 저장소에 반영하고 발생한 이벤트를 반환한다."""
    fact_vec = await embedder.embed(fact)
    candidates = vectors.search(fact_vec, user_id=user_id, limit=top_similar)

    name, args = await llm.tool_call(
        system_prompt or UPDATE_SYSTEM,
        UPDATE_USER.format(fact=fact, candidates=_format_candidates(candidates)),
        UPDATE_TOOLS,
    )
    candidate_ids = {sm.memory.id for sm in candidates}

    if name == "add_memory":
        text = args.get("text") or fact
        mem = Memory(text=text, user_id=user_id, source_ts=source_ts)
        vectors.upsert(mem, await embedder.embed(text))
        event = MemoryEvent(op=Op.ADD, memory_id=mem.id, text=text)

    elif name == "update_memory" and args.get("memory_id") in candidate_ids:
        target = vectors.get(args["memory_id"])
        new_text = args.get("new_text") or fact
        vectors.update_text(target.id, new_text, await embedder.embed(new_text))
        event = MemoryEvent(
            op=Op.UPDATE, memory_id=target.id, text=new_text, prev_text=target.text
        )

    elif name == "delete_memory" and args.get("memory_id") in candidate_ids:
        target = vectors.get(args["memory_id"])
        vectors.soft_delete(target.id)
        event = MemoryEvent(
            op=Op.DELETE, memory_id=target.id, text=fact, prev_text=target.text
        )

    else:
        # noop — 또는 LLM이 후보에 없는 id를 지목한 경우(환각)도 안전하게 NOOP 처리
        event = MemoryEvent(op=Op.NOOP, memory_id="-", text=fact)

    history.add_event(user_id, event)
    return event
