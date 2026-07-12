"""Phase 3 테스트 — 백그라운드 쓰기 큐, 지연 계측."""

from memoir.metrics import percentile
from memoir.models import Op
from memoir.writer import BackgroundWriter, WriteJob
from tests.fakes import ScriptedLLM


async def test_background_writer_processes_jobs(make_client):
    llm = ScriptedLLM(
        json_responses=[{"facts": ["사용자는 채식주의자다"]}],
        tool_responses=[("add_memory", {"text": "사용자는 채식주의자다"})],
    )
    client = make_client(llm)

    received = []
    writer = BackgroundWriter(
        client, on_events=lambda job, ev, gev: received.append((ev, gev))
    )
    writer.start()
    writer.enqueue(WriteJob("나 채식해", "네", "u1", "c1"))
    await writer.close()  # 드레인 후 종료

    assert len(received) == 1
    events, _ = received[0]
    assert [e.op for e in events] == [Op.ADD]
    assert len(client.get_all("u1")) == 1


async def test_writer_survives_job_failure(make_client):
    """한 잡이 실패해도 워커가 죽지 않고 다음 잡을 처리한다."""

    class FlakyLLM:
        """첫 호출만 실패하는 LLM."""

        def __init__(self):
            self.calls = 0

        async def json(self, system, user):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("일시적 실패")
            return {"facts": []}

        async def text(self, s, u):
            return "요약"

        async def tool_call(self, s, u, t):
            return "noop", {}

    client = make_client(FlakyLLM())
    done = []
    writer = BackgroundWriter(client, on_events=lambda j, e, g: done.append(j))
    writer.start()
    writer.enqueue(WriteJob("첫 잡(실패)", "네", "u1", "c1"))
    writer.enqueue(WriteJob("둘째 잡", "네", "u1", "c1"))
    await writer.close()

    assert len(done) == 1  # 실패 잡은 콜백 미호출, 둘째 잡은 정상 처리


async def test_metrics_recorded_on_search_and_write(make_client):
    llm = ScriptedLLM(json_responses=[{"facts": []}])
    client = make_client(llm)
    await client.add("안녕", "안녕하세요", "u1", "c1")
    await client.search("아무거나", "u1")

    report = client.metrics.report()
    assert report["write"]["count"] == 1
    assert report["search"]["count"] == 1
    assert report["search"]["p95"] >= 0


def test_percentile():
    values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    assert percentile(values, 0.5) == 0.5
    assert percentile(values, 0.95) == 1.0
    assert percentile([], 0.5) == 0.0


async def test_ts_override_for_eval(make_client):
    """평가 하네스용 ts 재정의 — 과거 세션 재현 시 source_ts가 세션 시각이어야 한다."""
    llm = ScriptedLLM(
        json_responses=[{"facts": ["사용자는 2026-05-01에 러닝을 시작했다"]}],
        tool_responses=[("add_memory", {"text": "사용자는 2026-05-01에 러닝을 시작했다"})],
    )
    client = make_client(llm)
    await client.add("러닝 시작!", "네", "u1", "c1", ts="2026-05-01T09:00:00+09:00")

    mems = client.get_all("u1")
    assert mems[0].source_ts == "2026-05-01T09:00:00+09:00"
