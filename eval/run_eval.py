"""엔드투엔드 평가 러너 (Phase 5).

시나리오(멀티세션 대화)를 파이프라인에 주입 → 질문에 답변 생성 →
LLM-as-a-Judge로 채점 → 유형별/시나리오별 J 점수 + 95% 신뢰구간 + 지연 리포트.

평가셋: eval/scenarios/*.json — 페르소나 5개 × 20문항 = 100문항 (유형당 25개).
시나리오마다 별도 user_id로 주입되어 서로 오염되지 않는다 (실제 격리 로직 검증 겸용).

사용법:
    python -m eval.run_eval                          # 전체 시나리오, judge 1회
    python -m eval.run_eval --runs 3                 # judge 반복 (논문은 10회)
    python -m eval.run_eval --no-graph               # Mem0 기본형 (Mem0^g와 비교)
    python -m eval.run_eval --scenario eval/scenarios/01_developer.json   # 단일 시나리오

주의: 실제 OpenAI API + bge-m3를 사용한다. 평가 데이터는 임시 디렉토리에
격리되므로 개인 메모리(data/)를 오염시키지 않는다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

from memoir.config import Settings
from memoir.memory import MemoryClient
from memoir.models import now_iso
from memoir.prompts import ANSWER_SYSTEM
from memoir.timeutil import format_ts_ko

from eval.judge import judge_case

SCENARIOS_DIR = Path(__file__).parent / "scenarios"


def ci95(p: float, n: int) -> float:
    """이항 비율의 95% 신뢰구간 반폭 (%p). p는 0~1."""
    if n == 0:
        return 0.0
    return 1.96 * math.sqrt(p * (1 - p) / n) * 100


async def ingest(client: MemoryClient, sessions: list[dict], user_id: str, conv_id: str) -> None:
    for i, session in enumerate(sessions, 1):
        print(f"    세션 {i}/{len(sessions)} ({session['date'][:10]}) 주입 중...")
        for user_msg, assistant_msg in session["messages"]:
            await client.add(user_msg, assistant_msg, user_id, conv_id, ts=session["date"])


async def generate_answer(
    client: MemoryClient, question: str, user_id: str, as_of: str
) -> str:
    scored = await client.search(question, user_id)
    memories = (
        "\n".join(f"- [{sm.memory.source_ts[:10]}] {sm.memory.text}" for sm in scored)
        or "(없음)"
    )
    edges = await client.search_graph(question, user_id)
    relations = (
        "\n".join(f"- [{e.created_at[:10]}] {e.text()}" for e in edges) or "(없음)"
    )
    with client.metrics.measure("total"):
        return await client.llm.text(
            ANSWER_SYSTEM.format(
                now=format_ts_ko(as_of), memories=memories, relations=relations
            ),
            question,
        )


async def run(scenario_paths: list[Path], runs: int, graph: bool) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Settings(data_dir=Path(tmp), graph_enabled=graph, summary_refresh_every=3)
        client = MemoryClient.from_settings(cfg)
        label = "Mem0^g (graph)" if graph else "Mem0 (vector only)"
        print(f"\n=== {label} — 시나리오 {len(scenario_paths)}개 ===")

        cases = []
        for path in scenario_paths:
            scenario = json.loads(path.read_text())
            user_id = f"eval-{path.stem}"  # 시나리오별 격리
            as_of = scenario.get("as_of", now_iso())
            print(f"\n[{path.stem}] {scenario.get('persona', '')[:50]}")
            await ingest(client, scenario["sessions"], user_id, path.stem)

            print(f"    답변 생성 ({len(scenario['questions'])}문항)...")
            for q in scenario["questions"]:
                generated = await generate_answer(client, q["question"], user_id, as_of)
                cases.append(
                    {"scenario": path.stem, "type": q["type"],
                     "question": q["question"], "gold": q["gold"], "generated": generated}
                )

        n = len(cases)
        print(f"\nLLM-as-a-Judge 채점 — {n}문항 × {runs}회")
        overall_scores = []
        last_results: list[bool] = []
        for r in range(runs):
            results = await asyncio.gather(*(judge_case(client.llm, c) for c in cases))
            last_results = list(results)
            overall = sum(results) / n * 100
            overall_scores.append(overall)
            print(f"  run {r + 1}: J = {overall:.1f}%")

        # ---- 리포트 (마지막 run 기준 분해)
        by_type: dict[str, list[bool]] = defaultdict(list)
        by_scenario: dict[str, list[bool]] = defaultdict(list)
        wrong: list[dict] = []
        for c, ok in zip(cases, last_results):
            by_type[c["type"]].append(ok)
            by_scenario[c["scenario"]].append(ok)
            if not ok:
                wrong.append(c)

        print("\n--- 유형별 J ---")
        for t, oks in sorted(by_type.items()):
            p = sum(oks) / len(oks)
            print(f"  {t:<12} {sum(oks)}/{len(oks)} ({p * 100:.0f}% ± {ci95(p, len(oks)):.0f}%p)")

        print("\n--- 시나리오별 J ---")
        for s, oks in sorted(by_scenario.items()):
            print(f"  {s:<16} {sum(oks)}/{len(oks)} ({sum(oks) / len(oks) * 100:.0f}%)")

        p_overall = statistics.mean(overall_scores) / 100
        if runs > 1:
            print(
                f"\nOverall J = {statistics.mean(overall_scores):.1f}%"
                f" ± {statistics.stdev(overall_scores):.1f} (judge 분산)"
                f" | ± {ci95(p_overall, n):.1f}%p (표본 95% CI, n={n})"
            )
        else:
            print(f"\nOverall J = {overall_scores[0]:.1f}% ± {ci95(p_overall, n):.1f}%p (표본 95% CI, n={n})")

        if wrong:
            print(f"\n--- 오답 {len(wrong)}건 (마지막 run) ---")
            for c in wrong:
                print(f"  [{c['scenario']}/{c['type']}] {c['question']}")
                print(f"    gold: {c['gold']}\n    생성: {c['generated']}")

        print("\n--- 지연 통계 (초) ---")
        for kind, s in client.metrics.report().items():
            print(f"  {kind:<13} p50 {s['p50']:.3f} / p95 {s['p95']:.3f} (n={s['count']})")
        print("  참고 — 논문 Mem0: search p50 0.148/p95 0.200, total p50 0.708/p95 1.440")


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument(
        "--scenario", type=Path, default=None,
        help="단일 시나리오 파일 (기본: eval/scenarios/*.json 전체)",
    )
    p.add_argument("--runs", type=int, default=1, help="judge 반복 횟수 (논문은 10)")
    p.add_argument("--no-graph", action="store_true", help="그래프 비활성 (Mem0 기본형)")
    args = p.parse_args()

    paths = [args.scenario] if args.scenario else sorted(SCENARIOS_DIR.glob("*.json"))
    if not paths:
        raise SystemExit(f"시나리오가 없습니다: {SCENARIOS_DIR}")
    asyncio.run(run(paths, args.runs, graph=not args.no_graph))


if __name__ == "__main__":
    main()
