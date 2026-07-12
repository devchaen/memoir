"""추출 모듈 파싱·컨텍스트 구성 테스트."""

from memoir.pipeline.extraction import extract_facts
from tests.fakes import ScriptedLLM


async def test_extract_parses_facts():
    llm = ScriptedLLM(json_responses=[{"facts": ["  사실1  ", "", "사실2", 123]}])
    facts = await extract_facts(llm, "u", "a", "(요약)", [], "2026-07-12")
    assert facts == ["사실1", "사실2"]  # 공백 정리, 빈 문자열·비문자열 제거


async def test_extract_empty(make_client):
    llm = ScriptedLLM(json_responses=[{"facts": []}])
    facts = await extract_facts(llm, "u", "a", "(요약)", [], "2026-07-12")
    assert facts == []


async def test_recent_window_excludes_new_pair(make_client):
    """최근 m개 메시지에 '이번에 처리 중인 새 메시지 쌍'이 포함되면 안 된다."""
    llm = ScriptedLLM(
        json_responses=[{"facts": []}, {"facts": []}],
    )
    client = make_client(llm)
    await client.add("첫 번째 메시지", "첫 번째 응답", "u1", "c1")
    await client.add("두 번째 메시지", "두 번째 응답", "u1", "c1")

    recent = client.history.recent_messages("c1", 10, before_id=3)  # 3=두 번째 user 메시지 id
    contents = [c for _, c in recent]
    assert contents == ["첫 번째 메시지", "첫 번째 응답"]
