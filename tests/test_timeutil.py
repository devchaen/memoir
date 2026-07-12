"""요일 포함 시각 포맷 테스트 — 100문항 평가의 '다음 주 토요일' 계산 오답 재발 방지."""

from memoir.timeutil import format_ts_ko


def test_format_includes_weekday():
    # 2026-07-09는 목요일
    assert format_ts_ko("2026-07-09T22:00:00+09:00") == "2026-07-09 (목) 22:00"
    # 2026-07-18은 토요일 ("다음 주 토요일" 정답 날짜)
    assert format_ts_ko("2026-07-18T10:00:00+09:00").startswith("2026-07-18 (토)")


def test_format_invalid_input_passthrough():
    assert format_ts_ko("이상한 값") == "이상한 값"
    assert format_ts_ko("") == ""
