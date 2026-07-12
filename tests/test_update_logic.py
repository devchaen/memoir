"""갱신 파이프라인(ADD/UPDATE/DELETE/NOOP) 로직 테스트 — 구현 가이드 검증 체크리스트 대응."""

from memoir.models import Op
from tests.fakes import ScriptedLLM


async def test_add_creates_memory(make_client):
    llm = ScriptedLLM(
        json_responses=[{"facts": ["사용자는 채식주의자다"]}],
        tool_responses=[("add_memory", {"text": "사용자는 채식주의자다"})],
    )
    client = make_client(llm)
    events, _ = await client.add("나 채식주의자야", "기억할게요!", "u1", "c1")

    assert [e.op for e in events] == [Op.ADD]
    mems = client.get_all("u1")
    assert len(mems) == 1 and mems[0].text == "사용자는 채식주의자다"


async def test_duplicate_fact_noop(make_client):
    """같은 사실 반복 입력 시 NOOP (중복 방지)."""
    llm = ScriptedLLM(
        json_responses=[
            {"facts": ["사용자는 채식주의자다"]},
            {"facts": ["사용자는 채식주의자다"]},
        ],
        tool_responses=[
            ("add_memory", {"text": "사용자는 채식주의자다"}),
            ("noop", {}),
        ],
    )
    client = make_client(llm)
    await client.add("나 채식주의자야", "네", "u1", "c1")
    events, _ = await client.add("참, 나 채식해", "알고 있어요", "u1", "c1")

    assert [e.op for e in events] == [Op.NOOP]
    assert len(client.get_all("u1")) == 1
    # 두 번째 갱신 판단 시 기존 메모리가 후보로 제시되었는지 확인
    assert "사용자는 채식주의자다" in llm.tool_prompts[1]


async def test_update_replaces_and_keeps_history(make_client):
    llm = ScriptedLLM(
        json_responses=[
            {"facts": ["사용자는 커피를 좋아한다"]},
            {"facts": ["사용자는 커피 중에서도 디카페인만 마신다"]},
        ],
        tool_responses=[("add_memory", {"text": "사용자는 커피를 좋아한다"})],
    )
    client = make_client(llm)
    await client.add("커피 좋아해", "네", "u1", "c1")
    mem_id = client.get_all("u1")[0].id

    llm.tool_responses.append(
        ("update_memory", {"memory_id": mem_id, "new_text": "사용자는 커피를 좋아하며 디카페인만 마신다"})
    )
    events, _ = await client.add("요즘은 디카페인만 마셔", "네", "u1", "c1")

    assert events[0].op == Op.UPDATE
    assert events[0].prev_text == "사용자는 커피를 좋아한다"
    mems = client.get_all("u1")
    assert len(mems) == 1 and "디카페인" in mems[0].text
    # 감사 로그에 ADD → UPDATE 이력이 남아야 함
    ops = [e.op for e in client.get_history(mem_id)]
    assert ops == [Op.ADD, Op.UPDATE]


async def test_delete_is_soft_and_excluded_from_search(make_client):
    """모순 정보 도착 시 soft delete → 검색에서 제외되지만 데이터는 보존."""
    llm = ScriptedLLM(
        json_responses=[
            {"facts": ["사용자는 서울에 산다"]},
            {"facts": ["사용자는 2026-07-01에 부산으로 이사했다"]},
        ],
        tool_responses=[("add_memory", {"text": "사용자는 서울에 산다"})],
    )
    client = make_client(llm)
    await client.add("나 서울 살아", "네", "u1", "c1")
    mem_id = client.get_all("u1")[0].id

    llm.tool_responses.append(("delete_memory", {"memory_id": mem_id, "reason": "이사"}))
    events, _ = await client.add("이번 달에 부산으로 이사했어", "축하해요", "u1", "c1")

    assert events[0].op == Op.DELETE
    assert client.get_all("u1") == []                              # 검색/조회에서 제외
    assert len(client.vectors.get_all("u1", include_deleted=True)) == 1  # 데이터는 보존
    assert client.vectors.get(mem_id).deleted is True


async def test_hallucinated_memory_id_falls_back_to_noop(make_client):
    """LLM이 후보에 없는 id를 지목하면(환각) 안전하게 NOOP."""
    llm = ScriptedLLM(
        json_responses=[{"facts": ["사용자는 등산을 좋아한다"]}],
        tool_responses=[("delete_memory", {"memory_id": "없는-아이디"})],
    )
    client = make_client(llm)
    events, _ = await client.add("등산 좋아해", "네", "u1", "c1")
    assert events[0].op == Op.NOOP


async def test_no_facts_no_ops(make_client):
    """스몰토크 → 추출 결과 없음 → 갱신 파이프라인 미실행."""
    llm = ScriptedLLM(json_responses=[{"facts": []}])
    client = make_client(llm)
    events, _ = await client.add("ㅋㅋㅋ 안녕", "안녕하세요!", "u1", "c1")
    assert events == []
    assert client.get_all("u1") == []
