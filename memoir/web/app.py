"""memoir 웹 UI — FastAPI 서버 (Phase: 로드맵 '웹 UI' 항목).

실행: memoir-web  (pip install ".[web]" 필요)  →  http://127.0.0.1:8787

주의: Qdrant 로컬 모드는 단일 프로세스 전용이므로, 웹 UI 실행 중에는
같은 data/ 디렉토리로 CLI를 동시에 띄울 수 없다 (동시 필요 시 Qdrant 서버 모드 사용).
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from memoir.answering import generate_reply
from memoir.memory import MemoryClient

INDEX_HTML = Path(__file__).parent / "index.html"


class ChatIn(BaseModel):
    message: str


def create_app(
    client: MemoryClient | None = None,
    user_id: str | None = None,
    conv_id: str | None = None,
) -> FastAPI:
    app = FastAPI(title="memoir")
    uid = user_id or os.environ.get("MEMOIR_USER", "me")
    cid = conv_id or os.environ.get("MEMOIR_CONV", "daily")
    state: dict = {"client": client}

    def c() -> MemoryClient:
        if state["client"] is None:  # 지연 초기화 — 테스트에서는 주입된 클라이언트 사용
            state["client"] = MemoryClient.from_settings()
        return state["client"]

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return INDEX_HTML.read_text(encoding="utf-8")

    @app.post("/api/chat")
    async def chat(body: ChatIn):
        msg = body.message.strip()
        if not msg:
            raise HTTPException(400, "빈 메시지")
        reply = await generate_reply(c(), msg, uid)
        events, graph_events = await c().add(msg, reply, uid, cid)
        return {
            "reply": reply,
            "events": [
                {"op": e.op.value, "text": e.text, "prev_text": e.prev_text}
                for e in events
            ],
            "graph_events": [
                {"kind": g.kind, "edge_text": g.edge_text} for g in graph_events
            ],
        }

    @app.get("/api/memories")
    async def memories():
        return [
            {"id": m.id, "text": m.text, "source_ts": m.source_ts[:10]}
            for m in c().get_all(uid)
        ]

    @app.post("/api/forget/{memory_id}")
    async def forget(memory_id: str):
        c().forget(memory_id)
        return {"ok": True}

    @app.get("/api/graph")
    async def graph():
        client = c()
        if client.graph is None:
            return {"nodes": [], "edges": []}
        edges = client.graph.get_all(uid, valid_only=False)
        node_ids = {e.source_id for e in edges} | {e.target_id for e in edges}
        nodes = [
            {"id": n.id, "label": n.name, "type": n.type}
            for n in client.graph.store.nodes(uid)
            if n.id in node_ids
        ]
        return {
            "nodes": nodes,
            "edges": [
                {"from": e.source_id, "to": e.target_id, "label": e.relation,
                 "valid": e.valid, "date": e.created_at[:10]}
                for e in edges
            ],
        }

    @app.get("/api/stats")
    async def stats():
        return c().metrics.report()

    return app


def main() -> None:
    import uvicorn
    from dotenv import load_dotenv

    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY가 없습니다. .env 파일을 확인하세요.")
    print("memoir 웹 UI: http://127.0.0.1:8787  (최초 실행 시 bge-m3 로드로 첫 응답이 느립니다)")
    uvicorn.run(create_app(), host="127.0.0.1", port=8787, log_level="warning")


if __name__ == "__main__":
    main()
