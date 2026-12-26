"""Per-turn and cumulative session statistics for the chat orchestrator.

``StreamTimer`` owns transient per-turn streaming timing (TPS sampling,
time-to-first-token, segment-based duration accounting); ``SessionStats``
layers cumulative token/cost totals on top and persists across turns.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum

from dendrophis.context.tokenizer import count_tokens

# Sample TPS every N tokens to bound event traffic during streaming.
TPS_SAMPLE_INTERVAL = 8

# Minimum wall-clock window before a TPS reading is trusted. Fast providers
# (400+ tok/s) or buffered tool-call chunks can deliver the tokens that cross
# a sample boundary within the same event-loop tick as the segment's first
# token; dividing by that microsecond window produced absurd readings
# (>10^5 tok/s) which SpeedPanel then folded into the session average for the
# rest of the session. Below this window the reading is simply suppressed.
MIN_TPS_WINDOW_SECONDS = 0.05


@dataclass(frozen=True, slots=True)
class TokenArrival:
    """Outcome of recording one completion token's arrival."""

    # Set only on the turn's first token; None otherwise.
    time_to_first_token: float | None
    # True when this token crossed a TPS sample-interval boundary.
    tps_sampled: bool


class _TimerPhase(StrEnum):
    UNSTARTED = "unstarted"
    AWAITING_FIRST_TOKEN = "awaiting_first_token"
    SEGMENT_OPEN = "segment_open"
    BETWEEN_SEGMENTS = "between_segments"


@dataclass
class StreamTimer:
    """Transient per-turn streaming timing; reset each turn via start_turn().

    TPS duration counts from the first token, deliberately excluding time-to-first-token:
    generation speed should not be diluted by provider latency before the first token.
    """

    _phase: _TimerPhase = field(default=_TimerPhase.UNSTARTED, repr=False)
    _stream_start: float = field(default=0.0, repr=False)
    _first_token_at: float = field(default=0.0, repr=False)
    _segment_first_token_at: float = field(default=0.0, repr=False)
    _turn_completion: int = field(default=0, repr=False)
    _total_streaming_duration: float = field(default=0.0, repr=False)
    _total_streaming_tokens: int = field(default=0, repr=False)
    _segment_completion_tokens: int = field(default=0, repr=False)

    def start_turn(self) -> None:
        """Reset per-turn timing counters at the start of a new message."""
        self.reset()
        self._stream_start = time.monotonic()
        self._phase = _TimerPhase.AWAITING_FIRST_TOKEN

    def reset(self) -> None:
        """Zero all timing state."""
        self._phase = _TimerPhase.UNSTARTED
        self._stream_start = 0.0
        self._first_token_at = 0.0
        self._segment_first_token_at = 0.0
        self._turn_completion = 0
        self._total_streaming_duration = 0.0
        self._total_streaming_tokens = 0
        self._segment_completion_tokens = 0

    def on_token(self, delta_tokens: int) -> TokenArrival:
        """Record the arrival of one completion token's worth of text."""
        now = time.monotonic()
        time_to_first_token: float | None = None
        if self._phase is _TimerPhase.UNSTARTED:
            self._stream_start = now
        if self._phase in (_TimerPhase.UNSTARTED, _TimerPhase.AWAITING_FIRST_TOKEN):
            self._first_token_at = now
            self._segment_first_token_at = now
            self._phase = _TimerPhase.SEGMENT_OPEN
            time_to_first_token = max(0.0, now - self._stream_start)
        elif self._phase is _TimerPhase.BETWEEN_SEGMENTS:
            self._segment_first_token_at = now
            self._phase = _TimerPhase.SEGMENT_OPEN

        self._segment_completion_tokens += delta_tokens
        previous_turn_completion = self._turn_completion
        self._turn_completion = self._total_streaming_tokens + self._segment_completion_tokens

        # Sample TPS when crossing a multiple of TPS_SAMPLE_INTERVAL
        tps_sampled = (self._turn_completion // TPS_SAMPLE_INTERVAL) > (previous_turn_completion // TPS_SAMPLE_INTERVAL)
        return TokenArrival(time_to_first_token=time_to_first_token, tps_sampled=tps_sampled)

    def close_segment(self) -> None:
        """Close the active streaming segment and roll its tokens into the turn total.

        Only delta-observed tokens count toward TPS. Provider usage counts are
        deliberately NOT folded in: they include tool-call argument tokens that
        StreamTimer never measured duration for (tool-call deltas bypass
        on_token), so adding them inflated tokens-per-second by hundreds of
        tokens with no matching wall-clock time. Usage numbers are tracked
        separately for billing in SessionStats.update().
        """
        if self._phase is _TimerPhase.SEGMENT_OPEN and self._segment_first_token_at > 0.0:
            self._total_streaming_duration += max(0.0, time.monotonic() - self._segment_first_token_at)
            self._segment_first_token_at = 0.0
            self._phase = _TimerPhase.BETWEEN_SEGMENTS

        self._total_streaming_tokens += self._segment_completion_tokens
        self._segment_completion_tokens = 0
        self._turn_completion = self._total_streaming_tokens

    @property
    def turn_completion_tokens(self) -> int:
        """Completion tokens counted so far this turn."""
        return self._turn_completion

    @property
    def active_duration(self) -> float:
        """Streaming seconds so far: closed segments plus the open segment, from first token."""
        current_segment_duration = 0.0
        if self._phase is _TimerPhase.SEGMENT_OPEN and self._segment_first_token_at > 0.0:
            current_segment_duration = max(0.0, time.monotonic() - self._segment_first_token_at)
        return self._total_streaming_duration + current_segment_duration

    @property
    def current_tps(self) -> float:
        """Tokens per second over active streaming time.

        Returns 0.0 until the measurement window reaches
        MIN_TPS_WINDOW_SECONDS, so same-tick token arrivals (buffered chunks)
        never divide by a microsecond-scale duration.
        """
        total_duration = self.active_duration
        if self._turn_completion == 0 or total_duration < MIN_TPS_WINDOW_SECONDS:
            return 0.0
        return self._turn_completion / total_duration


@dataclass
class SessionStats:
    """Cumulative and per-turn token/speed statistics for a session.

    Cumulative fields persist across turns; transient stream timing lives in
    StreamTimer and is reset each turn.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    visual_tokens_saved: int = 0
    total_cost_usd: float = 0.0
    tokens_per_sec: float = 0.0
    time_to_first_token: float = 0.0
    timer: StreamTimer = field(default_factory=StreamTimer, repr=False)

    def start_turn(self) -> None:
        """Reset per-turn timing counters at the start of a new message."""
        self.tokens_per_sec = 0.0
        self.time_to_first_token = 0.0
        self.timer.start_turn()

    def record_token(self, text_delta: str) -> bool:
        """Record arrival of one completion token; samples TPS every 8 tokens.

        Returns:
            True if TPS was sampled/updated, False otherwise.
        """
        delta_tokens = 1 if len(text_delta) <= 6 else count_tokens(text_delta)
        token_arrival = self.timer.on_token(delta_tokens)
        if token_arrival.time_to_first_token is not None:
            self.time_to_first_token = token_arrival.time_to_first_token
        if token_arrival.tps_sampled:
            self.tokens_per_sec = self.timer.current_tps
        return token_arrival.tps_sampled

    def record_segment(self) -> None:
        """Record the end of a completed streaming segment and roll up its tokens."""
        self.timer.close_segment()

    @property
    def current_tps(self) -> float:
        """Dynamically calculate tokens per second based on active streaming time."""
        return self.timer.current_tps

    def finish_turn(self) -> None:
        """Finalise TPS for the completed turn."""
        self.timer.close_segment()
        if self.timer.turn_completion_tokens > 0 and self.timer.active_duration > 0.0:
            self.tokens_per_sec = self.timer.current_tps

    def update(
        self,
        prompt: int,
        completion: int,
        cost_per_1k: float = 0.0,
        cached: int = 0,
        *,
        input_cost_per_token: float | None = None,
        output_cost_per_token: float | None = None,
        cache_read_cost_per_token: float | None = None,
    ) -> None:
        """Accumulate token counts and estimated cost.

        When per-token rates are provided, cost is computed precisely:
        uncached input tokens at the input rate, cached tokens at the cache-read
        rate, and completion tokens at the output rate. Otherwise it falls back
        to the legacy blended cost_per_1k applied to all tokens.
        """
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.cached_tokens += cached

        if input_cost_per_token is not None or output_cost_per_token is not None:
            in_rate = input_cost_per_token or 0.0
            out_rate = output_cost_per_token or 0.0
            # Cached tokens are billed at the (cheaper) cache-read rate, not full input price.
            cache_rate = cache_read_cost_per_token if cache_read_cost_per_token is not None else in_rate
            uncached_prompt = max(prompt - cached, 0)
            self.total_cost_usd += uncached_prompt * in_rate + cached * cache_rate + completion * out_rate
        else:
            self.total_cost_usd += (prompt + completion) / 1000 * cost_per_1k

    def reset(self) -> None:
        """Reset all cumulative statistics."""
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.visual_tokens_saved = 0
        self.total_cost_usd = 0.0
        self.tokens_per_sec = 0.0
        self.time_to_first_token = 0.0
        self.timer.reset()
