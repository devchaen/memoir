"""웹 API 테스트 — fake 클라이언트 주입으로 LLM·임베딩 없이 엔드포인트 검증."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from memoir.web.app import create_app  # noqa: E402
from tests.fakes import ScriptedLLM  # noqa: E402


@pytest.fixture
def web(make_client):
    llm = ScriptedLLM(
        text_responses=["기억할게요!"],
        json_responses=[{"facts": ["사용자는 채식주의자다"]}],
        tool_responses=[("add_memory", {"text": "사용자는 채식주의자다"})],
    )
    client = make_client(llm)
    return TestClient(create_app(client=client, user_id="u1", conv_id="c1"))


def test_index_serves_html(web):
    r = web.get("/")
    assert r.status_code == 200 and "memoir" in r.text


def test_chat_returns_reply_and_events(web):
    r = web.post("/api/chat", json={"message": "나 채식해"})
    assert r.status_code == 200
    data = r.json()
    assert data["reply"] == "기억할게요!"
    assert data["events"][0]["op"] == "ADD"
    assert data["events"][0]["text"] == "사용자는 채식주의자다"

    mems = web.get("/api/memories").json()
    assert len(mems) == 1 and mems[0]["text"] == "사용자는 채식주의자다"


def test_forget_removes_memory(web):
    web.post("/api/chat", json={"message": "나 채식해"})
    mem_id = web.get("/api/memories").json()[0]["id"]
    web.post(f"/api/forget/{mem_id}")
    assert web.get("/api/memories").json() == []


def test_graph_empty_when_disabled(web):
    assert web.get("/api/graph").json() == {"nodes": [], "edges": []}


def test_empty_message_rejected(web):
    assert web.post("/api/chat", json={"message": "  "}).status_code == 400


def test_stats_endpoint(web):
    web.post("/api/chat", json={"message": "나 채식해"})
    stats = web.get("/api/stats").json()
    assert "search" in stats and "write" in stats and "total" in stats
