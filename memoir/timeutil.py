"""시간 표현 유틸.

100문항 평가에서 "다음 주 토요일"을 목요일 날짜로 계산하는 오답이 나왔다.
원인: 프롬프트에 요일 정보가 없어서 LLM이 요일 기반 상대 표현을 계산할 수 없었음.
발화 시각을 요일 포함 형태로 포맷해 추출·응답 프롬프트에 제공한다.
"""

from __future__ import annotations

from datetime import datetime

_WEEKDAYS_KO = ["월", "화", "수", "목", "금", "토", "일"]


def format_ts_ko(iso_ts: str) -> str:
    """ISO 타임스탬프 → '2026-07-09 (목) 22:00' 형태.

    파싱 실패 시 원본을 그대로 반환한다 (프롬프트가 깨지는 것보다 낫다).
    """
    try:
        dt = datetime.fromisoformat(iso_ts)
        return f"{dt.strftime('%Y-%m-%d')} ({_WEEKDAYS_KO[dt.weekday()]}) {dt.strftime('%H:%M')}"
    except (ValueError, TypeError):
        return iso_ts
