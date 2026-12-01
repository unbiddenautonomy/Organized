"""The entry condition, its output, and the reason it did or did not trigger.

This is the panel the new dashboard shows in place of the established page's
sixteen model-output values: one condition, one boolean, one machine-readable
reason. Everything here is pure — no feed, no book, no model — so each reason
string is directly testable.

The condition is the model cards' own rule: for the selected near-ATM strike,
vega-weighted call/put implied volatility in decimal units must exceed the
180-minute realized-volatility forecast by a fixed gap (0.02 by default).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time
import math
from typing import Any

#: Why no entry was taken. One of these, or ``entered`` on success.
REASONS = (
    "no_model_today",                              # session 11+ : established pipeline
    "feed_fault_active",                           # the service flagged the feed; nothing may enter
    "outside_entry_window",                        # before earliest_time or after latest_time
    "spot_window_incomplete",                      # fewer than 31 consecutive spot minutes
    "forecast_unavailable",                        # the model could not score this minute
    "iv_unavailable",                              # vega-weighted ATM IV was not finite
    "quality_entry_not_ok",                        # the stream's own quality flags failed
    "condition_failed_iv_below_forecast_plus_gap",  # the condition itself said no
    "stale_or_missing_option_quote",               # no fresh two-sided quote to fill on
    "stop_loss_cooldown_active",                   # within stop_loss_cooldown_minutes
    "entry_gap_below_minimum",                     # within minimum_entry_gap_minutes
    "all_slots_full",                              # every slot is occupied
    "entered",
)

#: The decision the dashboard shows.
DECISIONS = ("ENTERED", "DEMO_ONLY", "BLOCKED", "NO_MODEL_TODAY")


@dataclass(frozen=True, slots=True)
class ConditionResult:
    """One minute's evaluation of the entry condition."""

    minute: int
    week: int | None
    session_number: int | None
    forecast: float | None
    implied_volatility: float | None
    required_gap: float
    #: ``implied_volatility - forecast``, or None when either side is missing.
    measured_gap: float | None
    #: The condition's own output, independent of capacity or cooldown.
    condition_passed: bool
    decision: str
    reason: str
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def threshold(self) -> float | None:
        """The value IV had to beat: ``forecast + required_gap``."""
        if self.forecast is None:
            return None
        return self.forecast + self.required_gap

    def as_dict(self) -> dict[str, Any]:
        return {
            "minute": self.minute,
            "week": self.week,
            "session_number": self.session_number,
            "forecast": self.forecast,
            "implied_volatility": self.implied_volatility,
            "required_gap": self.required_gap,
            "measured_gap": self.measured_gap,
            "threshold": self.threshold,
            "condition": "iv > forecast + gap",
            "condition_passed": self.condition_passed,
            "decision": self.decision,
            "reason": self.reason,
            **self.details,
        }


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_time(text: str) -> time:
    """``"09:46"`` or ``"15:15:00"`` to a ``time``."""
    parts = [int(part) for part in str(text).strip().split(":")]
    while len(parts) < 3:
        parts.append(0)
    return time(parts[0], parts[1], parts[2])


def evaluate_entry(
    *,
    minute: int,
    signal_time: time,
    week: int | None,
    session_number: int | None,
    forecast: Any,
    implied_volatility: Any,
    required_gap: float,
    earliest_time: time,
    latest_time: time,
    spot_window_complete: bool,
    quality_entry_ok: bool = True,
    require_quality_entry_ok: bool = True,
    quotes_fresh: bool = True,
    slots_available: int = 1,
    minutes_since_last_entry: int | None = None,
    minimum_entry_gap_minutes: int = 5,
    cooldown_minutes_remaining: int = 0,
    feed_fault: str | None = None,
) -> ConditionResult:
    """Evaluate one minute and say what happens and why.

    The order matters: everything that decides whether the *condition* can even
    be computed comes first, then the condition itself, then the book's capacity
    gates. That way ``condition_passed`` always reports the model's own verdict,
    and the book's constraints only change ``decision`` and ``reason`` — which is
    what makes the demo ledger comparable to the book.
    """
    gap = float(required_gap)
    forecast_value = _finite(forecast)
    iv_value = _finite(implied_volatility)
    measured = None if (forecast_value is None or iv_value is None) else iv_value - forecast_value

    def result(decision: str, reason: str, passed: bool = False, **details: Any) -> ConditionResult:
        return ConditionResult(
            minute=minute, week=week, session_number=session_number,
            forecast=forecast_value, implied_volatility=iv_value, required_gap=gap,
            measured_gap=measured, condition_passed=passed, decision=decision,
            reason=reason, details=details,
        )

    if week is None:
        return result("NO_MODEL_TODAY", "no_model_today")
    # After a gap or on replayed data neither the spot window nor the quotes can be
    # trusted, so neither the book nor the demo ledger may enter.
    if feed_fault:
        return result("BLOCKED", "feed_fault_active", feed_fault=str(feed_fault))
    if not (earliest_time <= signal_time <= latest_time):
        return result("BLOCKED", "outside_entry_window",
                      earliest_time=earliest_time.isoformat(), latest_time=latest_time.isoformat())
    if not spot_window_complete:
        return result("BLOCKED", "spot_window_incomplete")
    if forecast_value is None:
        return result("BLOCKED", "forecast_unavailable")
    if iv_value is None:
        return result("BLOCKED", "iv_unavailable")
    if require_quality_entry_ok and not quality_entry_ok:
        return result("BLOCKED", "quality_entry_not_ok")

    # The condition itself. Strictly greater, as the model cards specify.
    passed = iv_value > forecast_value + gap
    if not passed:
        return result("BLOCKED", "condition_failed_iv_below_forecast_plus_gap", passed=False)

    # From here the condition has passed, so the demo ledger always takes it and
    # only the book's own gates can still refuse.
    if cooldown_minutes_remaining > 0:
        return result("DEMO_ONLY", "stop_loss_cooldown_active", passed=True,
                      cooldown_minutes_remaining=int(cooldown_minutes_remaining))
    if (minutes_since_last_entry is not None
            and minutes_since_last_entry < int(minimum_entry_gap_minutes)):
        return result("DEMO_ONLY", "entry_gap_below_minimum", passed=True,
                      minutes_since_last_entry=int(minutes_since_last_entry),
                      minimum_entry_gap_minutes=int(minimum_entry_gap_minutes))
    if slots_available <= 0:
        return result("DEMO_ONLY", "all_slots_full", passed=True)
    if not quotes_fresh:
        return result("DEMO_ONLY", "stale_or_missing_option_quote", passed=True)
    return result("ENTERED", "entered", passed=True)
