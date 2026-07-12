"""memoir CLI — 회고 컴패니언 챗 + 메모리/그래프 연산 로그 뷰어.

실행: memoir  (또는 python -m memoir.cli)

턴마다 흐름:
  1. [읽기] 벡터 메모리 + 그래프 관계 검색 → 컨텍스트로 응답 생성
  2. [쓰기] 추출 → 갱신 파이프라인 → ADD/UPDATE/DELETE + 그래프 연산 로그 표시
     (MEMOIR_ASYNC_WRITE=1이면 백그라운드 큐로 처리 — Phase 3)

명령어:
  /memories          저장된 메모리 전체 보기
  /graph             관계 그래프(트리플릿) 보기
  /stats             p50/p95 지연 통계 (논문 Table 2 대응)
  /history <id앞8자> 특정 메모리의 변경 이력
  /forget <id앞8자>  메모리 삭제 (soft delete)
  /exit              종료
"""

from __future__ import annotations

import asyncio
import os
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from memoir.graph.models import GraphEvent
from memoir.memory import MemoryClient
from memoir.models import MemoryEvent, Op, now_iso
from memoir.prompts import ANSWER_SYSTEM
from memoir.timeutil import format_ts_ko
from memoir.writer import BackgroundWriter, WriteJob

console = Console()

OP_STYLE = {
    Op.ADD: ("green", "＋ ADD"),
    Op.UPDATE: ("yellow", "↻ UPDATE"),
    Op.DELETE: ("red", "－ DELETE"),
    Op.NOOP: ("dim", "· NOOP"),
}


def render_events(events: list[MemoryEvent], graph_events: list[GraphEvent]) -> None:
    if not events and not graph_events:
        return
    table = Table(show_header=False, box=None, padding=(0, 1))
    for e in events:
        color, label = OP_STYLE[e.op]
        detail = e.text
        if e.op == Op.UPDATE and e.prev_text:
            detail = f"[strike dim]{e.prev_text}[/]\n→ {e.text}"
        elif e.op == Op.DELETE and e.prev_text:
            detail = f"[strike]{e.prev_text}[/] (모순: {e.text})"
        table.add_row(f"[{color}]{label}[/]", detail)
    for g in graph_events:
        if g.kind == "add":
            table.add_row("[green]🕸 +REL[/]", g.edge_text)
        else:
            table.add_row("[red]🕸 ✕REL[/]", f"[strike]{g.edge_text}[/] (무효화)")
    console.print(Panel(table, title="🧠 메모리 연산", border_style="cyan", expand=False))


def render_memories(client: MemoryClient, user_id: str) -> None:
    mems = client.get_all(user_id)
    if not mems:
        console.print("[dim]저장된 메모리가 없습니다.[/]")
        return
    table = Table(title=f"메모리 {len(mems)}건", show_lines=False)
    table.add_column("id", style="dim", width=8)
    table.add_column("시점", style="cyan", width=12)
    table.add_column("내용")
    for m in mems:
        table.add_row(m.id[:8], m.source_ts[:10], m.text)
    console.print(table)


def render_graph(client: MemoryClient, user_id: str) -> None:
    if client.graph is None:
        console.print("[dim]그래프 메모리가 비활성화되어 있습니다 (MEMOIR_GRAPH_ENABLED=1).[/]")
        return
    edges = client.graph.get_all(user_id)
    if not edges:
        console.print("[dim]그래프가 비어 있습니다.[/]")
        return
    table = Table(title=f"관계 그래프 {len(edges)}건", show_lines=False)
    table.add_column("시점", style="cyan", width=12)
    table.add_column("관계")
    for e in edges:
        table.add_row(e.created_at[:10], e.text())
    console.print(table)


def render_stats(client: MemoryClient) -> None:
    report = client.metrics.report()
    if not report:
        console.print("[dim]아직 측정된 지연이 없습니다.[/]")
        return
    table = Table(title="지연 통계 (초) — 논문 Table 2 대응")
    table.add_column("구간")
    table.add_column("p50", justify="right")
    table.add_column("p95", justify="right")
    table.add_column("n", justify="right", style="dim")
    for kind, s in report.items():
        table.add_row(kind, f"{s['p50']:.3f}", f"{s['p95']:.3f}", str(s["count"]))
    console.print(table)
    console.print(
        "[dim]참고 — 논문 Mem0: search p50 0.148 / p95 0.200, total p50 0.708 / p95 1.440[/]"
    )


async def answer(client: MemoryClient, user_msg: str, user_id: str) -> str:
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
                now=format_ts_ko(now_iso()), memories=memories, relations=relations
            ),
            user_msg,
        )


async def chat_loop(user_id: str, conv_id: str) -> None:
    console.print(
        Panel(
            "[bold]memoir[/] — 나를 기억하는 회고 컴패니언\n"
            "오늘 하루는 어땠는지 편하게 이야기해 주세요.\n"
            "[dim]/memories /graph /stats /history <id> /forget <id> /exit[/]",
            border_style="magenta",
        )
    )
    console.print("[dim]bge-m3 임베딩 모델 로드 중... (최초 실행 시 다운로드)[/]")
    client = MemoryClient.from_settings()
    await client.embedder.embed("warmup")  # 모델 선로드
    async_write = client.config.async_write
    writer: BackgroundWriter | None = None
    if async_write:
        writer = BackgroundWriter(
            client, on_events=lambda job, ev, gev: render_events(ev, gev)
        )
        writer.start()
        console.print("[dim]준비 완료 (비동기 쓰기 모드).[/]\n")
    else:
        console.print("[dim]준비 완료.[/]\n")

    while True:
        try:
            user_msg = console.input("[bold cyan]나[/] › ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_msg:
            continue

        # ---- 명령어
        if user_msg == "/exit":
            break
        if user_msg == "/memories":
            render_memories(client, user_id)
            continue
        if user_msg == "/graph":
            render_graph(client, user_id)
            continue
        if user_msg == "/stats":
            render_stats(client)
            continue
        if user_msg.startswith("/history"):
            prefix = user_msg.split(maxsplit=1)[-1]
            for m in client.get_all(user_id):
                if m.id.startswith(prefix):
                    events = client.get_history(m.id)
                    render_events(events, [])
            continue
        if user_msg.startswith("/forget"):
            prefix = user_msg.split(maxsplit=1)[-1]
            for m in client.get_all(user_id):
                if m.id.startswith(prefix):
                    client.forget(m.id)
                    console.print(f"[red]삭제됨:[/] {m.text}")
            continue

        # ---- 1. 읽기: 메모리+그래프 기반 응답
        with console.status("[dim]기억을 더듬는 중...[/]"):
            reply = await answer(client, user_msg, user_id)
        console.print(f"[bold magenta]memoir[/] › {reply}\n")

        # ---- 2. 쓰기: 추출·갱신
        if writer is not None:  # Phase 3: 백그라운드 큐 (응답 지연에 미포함)
            writer.enqueue(WriteJob(user_msg, reply, user_id, conv_id))
        else:  # 데모 기본: 대기 후 연산 로그 표시
            with console.status("[dim]기억을 정리하는 중...[/]"):
                events, graph_events = await client.add(user_msg, reply, user_id, conv_id)
            render_events(events, graph_events)

    if writer is not None:
        console.print("[dim]남은 기억을 정리하는 중...[/]")
        await writer.close()
    console.print("\n[dim]오늘도 수고했어요. 다음에 또 이야기해요.[/]")


def main() -> None:
    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        console.print("[red]OPENAI_API_KEY가 없습니다. .env 파일을 확인하세요.[/]")
        sys.exit(1)
    user_id = os.environ.get("MEMOIR_USER", "me")
    conv_id = os.environ.get("MEMOIR_CONV", "daily")
    asyncio.run(chat_loop(user_id, conv_id))


if __name__ == "__main__":
    main()
