"""LLM-as-a-Judge 평가 하네스 (논문 부록 A 프롬프트 기반, Phase 5).

사용법:
    python -m eval.judge cases.jsonl
    # cases.jsonl 각 줄: {"question": ..., "gold": ..., "generated": ...}

논문 방식대로 10회 실행 평균을 내려면 --runs 10.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

# 논문 부록 A의 Judge 프롬프트 번안 (관대한 채점: 같은 주제/같은 날짜면 CORRECT)
JUDGE_SYSTEM = """\
당신은 답변 채점자입니다. 질문, 정답(gold), 생성된 답변을 보고 CORRECT 또는 WRONG으로 라벨링하세요.

- 생성된 답변이 정답보다 길어도, 같은 주제를 담고 있으면 CORRECT로 관대하게 채점하세요.
- 시간 관련 질문은 표현 형식이 달라도(예: '5월 7일' vs '2026-05-07') 같은 시점을 가리키면 CORRECT.
- 한 문장으로 근거를 쓴 뒤, JSON으로만 응답: {"label": "CORRECT"} 또는 {"label": "WRONG"}"""

JUDGE_USER = """질문: {question}
정답: {gold}
생성된 답변: {generated}"""


async def judge_case(llm, case: dict) -> bool:
    result = await llm.json(JUDGE_SYSTEM, JUDGE_USER.format(**case))
    return result.get("label") == "CORRECT"


async def run(path: Path, runs: int) -> None:
    from memoir.llm import OpenAILLM

    llm = OpenAILLM()
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not cases:
        sys.exit("빈 케이스 파일")

    scores = []
    for r in range(runs):
        results = await asyncio.gather(*(judge_case(llm, c) for c in cases))
        score = sum(results) / len(results) * 100
        scores.append(score)
        print(f"run {r + 1}/{runs}: J = {score:.2f}% ({sum(results)}/{len(results)})")

    if runs > 1:
        print(f"\nJ = {statistics.mean(scores):.2f} ± {statistics.stdev(scores):.2f}%")


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("cases", type=Path, help="JSONL: question/gold/generated")
    p.add_argument("--runs", type=int, default=1, help="반복 횟수 (논문은 10)")
    args = p.parse_args()
    asyncio.run(run(args.cases, args.runs))


if __name__ == "__main__":
    main()
