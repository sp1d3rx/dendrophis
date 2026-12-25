"""Regression tests for StreamTimer TPS measurement guards.

Guards against the 2026-12-23 bug: fast providers / buffered tool-call
chunks delivered the 8-token sample boundary within the same event-loop tick
as the segment's first token, so current_tps divided by a microsecond window
and produced absurd readings that polluted SpeedPanel's session average.
"""

import time

import pytest

from dendrophis.session.chat_stats import MIN_TPS_WINDOW_SECONDS, SessionStats, StreamTimer

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_session,
]


class _FakeMonotonic:
    """Deterministic monotonic clock so tests don't sleep."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_current_tps_suppressed_within_minimum_window(monkeypatch):
    """Same-tick sample boundary crossing must not yield an absurd TPS."""
    fake_clock = _FakeMonotonic()
    monkeypatch.setattr("dendrophis.session.chat_stats.time.monotonic", fake_clock)

    timer = StreamTimer()
    timer.start_turn()
    # Buffered chunk delivers 30 tokens in one tick, crossing the 8-token
    # boundary at the same instant the first token arrived.
    sampled = timer.on_token(30).tps_sampled
    assert sampled is True
    assert timer.current_tps == 0.0


def test_current_tps_reports_once_window_elapses(monkeypatch):
    """After a plausible window, the TPS reading is trusted again."""
    fake_clock = _FakeMonotonic()
    monkeypatch.setattr("dendrophis.session.chat_stats.time.monotonic", fake_clock)

    timer = StreamTimer()
    timer.start_turn()
    timer.on_token(4)  # start the segment, no boundary yet

    fake_clock.advance(MIN_TPS_WINDOW_SECONDS + 0.05)
    timer.on_token(20)  # crosses boundary after a real window

    assert timer.current_tps > 0.0
    # 24 tokens over >= 0.1s window cannot exceed a few hundred tok/s here.
    assert timer.current_tps < 1000.0


def test_session_stats_record_token_does_not_pollute_tps(monkeypatch):
    """SessionStats.record_token keeps tokens_per_sec at 0 for same-tick bursts."""
    fake_clock = _FakeMonotonic()
    monkeypatch.setattr("dendrophis.session.chat_stats.time.monotonic", fake_clock)

    stats = SessionStats()
    stats.start_turn()
    # 40-char delta ≈ many tokens in a single tick.
    sampled = stats.record_token("word " * 40)
    assert sampled is True
    assert stats.tokens_per_sec == 0.0

    fake_clock.advance(0.5)
    stats.record_token("word " * 40)
    assert 0.0 < stats.tokens_per_sec < 5000.0


def test_usage_token_rollup_does_not_inflate_tps(monkeypatch):
    """close_segment must roll only delta-observed tokens, never usage counts.

    Tool-call argument tokens arrive via UsageEvent completion counts without
    StreamTimer ever measuring their duration; folding them in inflated TPS by
    hundreds of tokens with no matching wall-clock time (observed live at
    739 tok/s on oMLX with a tool-heavy model).
    """
    fake_clock = _FakeMonotonic()
    monkeypatch.setattr("dendrophis.session.chat_stats.time.monotonic", fake_clock)

    stats = SessionStats()
    stats.start_turn()
    # Deltas of <= 6 chars count as exactly 1 token each: 20 observed tokens.
    for _ in range(20):
        stats.record_token("word ")
    fake_clock.advance(1.0)
    stats.record_segment()  # segment closes; usage would say 500 completion tokens

    tps = stats.current_tps
    assert 19.0 < tps <= 21.0, f"TPS should stay near the observed 20 tok/s, got {tps}"


def test_real_clock_first_sample_is_bounded():
    """Smoke test with the real clock: no sleeping, no absurd readings."""
    stats = SessionStats()
    stats.start_turn()
    arrival = None
    for _ in range(20):
        if stats.record_token("hello world, this is a chunk " * 4):
            arrival = stats.tokens_per_sec
    # Whichever branch ran, the value must be a plausible rate or suppressed.
    assert arrival is None or arrival < 10_000.0
    # Active duration can't be negative.
    assert stats.timer.active_duration >= 0.0
    # Sanity: monotonic is actually wired to the real clock here.
    assert time.monotonic() > 0.0
