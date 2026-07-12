"""백그라운드 쓰기 큐 (Phase 3) — 읽기/쓰기 경로 분리.

응답은 즉시 반환하고, 추출·갱신은 큐에서 순차 처리한다.
논문의 원칙: 읽기 지연이 UX를 좌우하므로 쓰기는 메인 경로에서 뺀다.
처리 완료 시 on_events 콜백으로 결과(메모리/그래프 이벤트)를 전달한다.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable

from memoir.memory import MemoryClient


@dataclass
class WriteJob:
    user_msg: str
    assistant_msg: str
    user_id: str
    conv_id: str
    ts: str | None = None


class BackgroundWriter:
    def __init__(
        self,
        client: MemoryClient,
        on_events: Callable[[WriteJob, list, list], Awaitable[None] | None] | None = None,
    ):
        self.client = client
        self.on_events = on_events
        self.queue: asyncio.Queue[WriteJob | None] = asyncio.Queue()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._worker())

    def enqueue(self, job: WriteJob) -> None:
        self.queue.put_nowait(job)

    async def _worker(self) -> None:
        while True:
            job = await self.queue.get()
            if job is None:  # 종료 신호
                self.queue.task_done()
                break
            try:
                events, graph_events = await self.client.add(
                    job.user_msg, job.assistant_msg, job.user_id, job.conv_id, ts=job.ts
                )
                if self.on_events:
                    result = self.on_events(job, events, graph_events)
                    if asyncio.iscoroutine(result):
                        await result
            except Exception as e:  # 한 잡의 실패가 워커를 죽이지 않게
                print(f"[writer] 쓰기 실패: {e}")
            finally:
                self.queue.task_done()

    async def close(self) -> None:
        """남은 잡을 모두 처리(드레인)하고 종료한다."""
        if self._task is None:
            return
        self.queue.put_nowait(None)
        await self._task
        self._task = None
