"""user_id 격리 테스트 — 보안 요구사항. A의 질의에 B의 메모리가 절대 섞이면 안 된다."""

from tests.fakes import FakeEmbedder, ScriptedLLM


async def test_user_memories_are_isolated(make_client):
    # 두 사용자가 '동일한 임베딩'을 갖는 사실을 저장해도 서로 검색되지 않아야 한다
    embedder = FakeEmbedder(
        similar_groups=[{"사용자는 채식주의자다", "채식 관련 질문"}]
    )
    llm = ScriptedLLM(
        json_responses=[
            {"facts": ["사용자는 채식주의자다"]},
            {"facts": ["사용자는 채식주의자다"]},
        ],
        tool_responses=[
            ("add_memory", {"text": "사용자는 채식주의자다"}),
            ("add_memory", {"text": "사용자는 채식주의자다"}),
        ],
    )
    client = make_client(llm, embedder)
    await client.add("나 채식해", "네", "alice", "c-alice")
    await client.add("나 채식해", "네", "bob", "c-bob")

    alice_results = await client.search("채식 관련 질문", "alice")
    assert all(sm.memory.user_id == "alice" for sm in alice_results)
    assert len(alice_results) == 1

    assert all(m.user_id == "bob" for m in client.get_all("bob"))
    assert len(client.get_all("bob")) == 1


async def test_update_candidates_scoped_to_user(make_client):
    """갱신 판단 시 다른 사용자 메모리가 후보로 제시되면 안 된다."""
    embedder = FakeEmbedder(similar_groups=[{"사용자는 서울에 산다", "사용자는 부산에 산다"}])
    llm = ScriptedLLM(
        json_responses=[
            {"facts": ["사용자는 서울에 산다"]},
            {"facts": ["사용자는 부산에 산다"]},
        ],
        tool_responses=[
            ("add_memory", {"text": "사용자는 서울에 산다"}),
            ("add_memory", {"text": "사용자는 부산에 산다"}),
        ],
    )
    client = make_client(llm, embedder)
    await client.add("서울 살아", "네", "alice", "c1")
    await client.add("부산 살아", "네", "bob", "c2")

    # bob의 갱신 판단 프롬프트에 alice의 메모리가 후보로 나타나지 않아야 함
    assert "서울" not in llm.tool_prompts[1]
