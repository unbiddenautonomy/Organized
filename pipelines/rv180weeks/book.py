"""The week1/week2 paper book: 3 slots, 5 lots each, net target and stop.

Written for this pipeline rather than reusing the established book, which models
exactly one lot per position, gross-of-cost P&L, and a confidence-replacement
rule none of these rules need. Here:

- at most ``slots`` positions are open at once, each ``lots_per_slot`` lots;
- a new entry needs ``minimum_entry_gap_minutes`` since the last one;
- any ``stop_loss`` exit blocks new entries for ``stop_loss_cooldown_minutes``,
  book-wide;
- each position's 180-minute horizon runs from its own entry, so one opened
  after a cooldown gets a full fresh horizon;
- the target and stop are tested against P&L **after** modelled costs by
  default (``pnl_includes_costs``).

Exit priority is square-off, then target, then stop, then horizon. All state is
crash-safe: the JSON state file is replaced atomically on every entry and exit,
at most once a second on marks, and restored on construction. A position left open
by an earlier session is closed unpriced (``session_lost``) and not counted.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from voltr.core.clock import NSE_EPOCH
from voltr.core.io import json_clean, read_json

from .costs import Rates, gross_pnl, net_pnl, round_trip_costs
from .storage import Journal, StateFile
from .strategy import parse_time

#: Exit reasons, in the order they are tested.
EXIT_REASONS = ("session_square_off", "profit_target", "stop_loss", "horizon")
#: A position an earlier session left open: its real exit price is unknown.
LOST_REASON = "session_lost"


class PaperBook:
    """Short-straddle paper positions for the two week models."""

    def __init__(
        self,
        settings: dict[str, Any],
        rates: Rates,
        lot_size: int,
        *,
        state_path: Path,
        events_path: Path,
    ) -> None:
        book = dict(settings.get("book", {}))
        self.slots = int(book.get("slots", 3))
        self.lots_per_slot = int(book.get("lots_per_slot", 5))
        self.horizon_minutes = int(book.get("horizon_minutes", 180))
        self.square_off_time = parse_time(book.get("square_off_time", "15:15:00"))
        self.target = float(book.get("profit_target_inr", 10000.0))
        self.stop = float(book.get("stop_loss_inr", -10000.0))
        self.pnl_includes_costs = bool(book.get("pnl_includes_costs", True))
        self.minimum_entry_gap_minutes = int(book.get("minimum_entry_gap_minutes", 5))
        self.stop_loss_cooldown_minutes = int(book.get("stop_loss_cooldown_minutes", 120))
        if self.slots <= 0:
            raise ValueError("book.slots must be positive")
        if self.lots_per_slot <= 0:
            raise ValueError("book.lots_per_slot must be positive")
        if self.target <= 0:
            raise ValueError("book.profit_target_inr must be positive")
        if self.stop >= 0:
            raise ValueError("book.stop_loss_inr must be negative")

        self.rates = rates
        self.lot_size = int(lot_size)
        self.quantity = self.lots_per_slot * self.lot_size
        self.state_path = Path(state_path)
        self.events_path = Path(events_path)

        self.positions: dict[str, dict[str, Any]] = {}
        self.closed: list[dict[str, Any]] = []
        self.last_entry_minute: int | None = None
        self.cooldown_until_minute: int | None = None
        self.last_event: dict[str, Any] | None = None
        self._state = StateFile(self.state_path, lambda: json_clean(self.snapshot()))
        self._events = Journal(self.events_path, json_clean)
        self._restore()

    # ---------------------------------------------------------------- state

    def _restore(self) -> None:
        saved = read_json(self.state_path, None)
        if not isinstance(saved, dict):
            return
        positions = saved.get("open_positions")
        if isinstance(positions, list):
            self.positions = {
                str(row["position_id"]): dict(row)
                for row in positions
                if isinstance(row, dict) and row.get("position_id")
            }
        closed = saved.get("closed_positions")
        if isinstance(closed, list):
            self.closed = [dict(row) for row in closed if isinstance(row, dict)]
        for name in ("last_entry_minute", "cooldown_until_minute"):
            value = saved.get(name)
            setattr(self, name, int(value) if isinstance(value, (int, float)) else None)
        event = saved.get("last_event")
        self.last_event = dict(event) if isinstance(event, dict) else None

    def _record(self, event: dict[str, Any]) -> None:
        """An entry or exit: journalled and saved at once."""
        self.last_event = event
        self._events.append(event)
        self._state.save()

    def flush(self) -> None:
        """Write what a busy tick or a locked file left pending."""
        self._events.flush()
        self._state.flush()

    def expire_previous_sessions(self, session_date: date) -> list[dict[str, Any]]:
        """Close positions an earlier session left open, without inventing a price.

        Its square-off was missed (crash, power loss), so the next morning's quote
        is not its exit. The last mark that session saved is kept for reference,
        and the row is excluded from realized P&L and the win/loss counts.
        """
        lost: list[dict[str, Any]] = []
        for position_id, position in list(self.positions.items()):
            if str(position.get("entry_datetime", ""))[:10] >= session_date.isoformat():
                continue
            row = self.positions.pop(position_id)
            row.update(status="CLOSED", exit_reason=LOST_REASON, pnl_reliable=False,
                       last_marked_pnl_inr=row.get("pnl_inr"), realized_pnl_inr=0.0,
                       exit_datetime=row.get("last_mark_datetime") or row.get("entry_datetime"))
            self.closed.append(row)
            lost.append(row)
            self._record({"event_type": "paper_trade_exit", "paper_only": True, **row})
        return lost

    # ------------------------------------------------------------- helpers

    @staticmethod
    def _stamp(exchange_second: int) -> datetime:
        return NSE_EPOCH + timedelta(seconds=int(exchange_second))

    def _pnl(self, entry_premium: float, exit_premium: float) -> float:
        if self.pnl_includes_costs:
            return net_pnl(entry_premium, exit_premium, self.quantity, self.rates)
        return gross_pnl(entry_premium, exit_premium, self.quantity)

    @property
    def slots_available(self) -> int:
        return max(self.slots - len(self.positions), 0)

    def cooldown_minutes_remaining(self, minute: int) -> int:
        """Minutes of post-stop cooldown still blocking new entries."""
        if self.cooldown_until_minute is None:
            return 0
        return max(int(self.cooldown_until_minute) - int(minute), 0)

    def minutes_since_last_entry(self, minute: int) -> int | None:
        if self.last_entry_minute is None:
            return None
        return int(minute) - int(self.last_entry_minute)

    # --------------------------------------------------------------- entry

    def try_enter(
        self,
        *,
        minute: int,
        exchange_second: int,
        week: int,
        session_number: int,
        expiry: date,
        strike: float,
        call_token: int,
        put_token: int,
        call_price: float,
        put_price: float,
        forecast: float,
        implied_volatility: float,
        reason: str = "entered",
    ) -> dict[str, Any] | None:
        """Open one slot, or return None when a gate refuses.

        The caller is expected to have evaluated ``strategy.evaluate_entry``
        first; the gates are re-tested here so the book is correct on its own.
        """
        stamp = self._stamp(exchange_second)
        if stamp.time() >= self.square_off_time:
            return None
        if self.cooldown_minutes_remaining(minute) > 0:
            return None
        gap = self.minutes_since_last_entry(minute)
        if gap is not None and gap < self.minimum_entry_gap_minutes:
            return None
        if self.slots_available <= 0:
            return None

        signal_stamp = NSE_EPOCH + timedelta(minutes=int(minute))
        position_id = f"{signal_stamp.isoformat(sep=' ')}|{expiry.isoformat()}|{float(strike):g}"
        if position_id in self.positions:
            return None

        premium = float(call_price) + float(put_price)
        slot = next(
            index for index in range(1, self.slots + 1)
            if index not in {row["slot"] for row in self.positions.values()}
        )
        position = {
            "position_id": position_id,
            "status": "OPEN",
            "side": "SHORT_STRADDLE",
            "slot": slot,
            "slots": self.slots,
            "week": int(week),
            "session_number": int(session_number),
            "lots": self.lots_per_slot,
            "lot_size": self.lot_size,
            "quantity": self.quantity,
            "expiry": expiry.isoformat(),
            "strike": float(strike),
            "call_token": int(call_token),
            "put_token": int(put_token),
            "signal_minute": int(minute),
            "signal_datetime": signal_stamp.isoformat(sep=" "),
            "entry_datetime": stamp.isoformat(sep=" "),
            "entry_exchange_second": int(exchange_second),
            "entry_call_price": float(call_price),
            "entry_put_price": float(put_price),
            "entry_straddle_price": premium,
            "last_call_price": float(call_price),
            "last_put_price": float(put_price),
            "last_straddle_price": premium,
            "entry_forecast": float(forecast),
            "entry_implied_volatility": float(implied_volatility),
            "entry_reason": reason,
            "pnl_inr": self._pnl(premium, premium),
            "peak_pnl_inr": 0.0,
            "max_drawdown_inr": 0.0,
            "target_inr": self.target,
            "stop_loss_inr": self.stop,
            "pnl_includes_costs": self.pnl_includes_costs,
            "horizon_minutes": self.horizon_minutes,
            "horizon_datetime": (stamp + timedelta(minutes=self.horizon_minutes)).isoformat(sep=" "),
            "square_off_time": self.square_off_time.isoformat(),
            "holding_seconds": 0,
        }
        self.positions[position_id] = position
        self.last_entry_minute = int(minute)
        self._record({"event_type": "paper_trade_entry", "paper_only": True, **position})
        return position

    # ---------------------------------------------------------------- mark

    def mark(
        self,
        position_id: str,
        exchange_second: int,
        call_price: float,
        put_price: float,
    ) -> dict[str, Any] | None:
        """Update one position and close it when an exit condition is met."""
        position = self.positions.get(position_id)
        if position is None:
            return None
        if int(exchange_second) < int(position["entry_exchange_second"]):
            return None

        stamp = self._stamp(exchange_second)
        premium = float(call_price) + float(put_price)
        pnl = self._pnl(float(position["entry_straddle_price"]), premium)
        elapsed = int(exchange_second) - int(position["entry_exchange_second"])
        position.update(
            last_mark_datetime=stamp.isoformat(sep=" "),
            last_call_price=float(call_price),
            last_put_price=float(put_price),
            last_straddle_price=premium,
            pnl_inr=pnl,
            peak_pnl_inr=max(float(position["peak_pnl_inr"]), pnl),
            holding_seconds=elapsed,
        )
        position["max_drawdown_inr"] = min(
            float(position["max_drawdown_inr"]), pnl - float(position["peak_pnl_inr"])
        )

        reason: str | None = None
        if stamp.time() >= self.square_off_time:
            reason = "session_square_off"
        elif pnl >= self.target:
            reason = "profit_target"
        elif pnl <= self.stop:
            reason = "stop_loss"
        elif elapsed >= self.horizon_minutes * 60:
            reason = "horizon"
        if reason is None:
            self._state.mark()
            return None

        closed = self.positions.pop(position_id)
        closed.update(
            status="CLOSED",
            exit_reason=reason,
            exit_datetime=stamp.isoformat(sep=" "),
            exit_exchange_second=int(exchange_second),
            exit_call_price=float(call_price),
            exit_put_price=float(put_price),
            exit_straddle_price=premium,
            realized_pnl_inr=pnl,
            holding_minutes=round(elapsed / 60.0, 2),
            costs=round_trip_costs(
                float(closed["entry_straddle_price"]), premium, self.quantity, self.rates
            ),
        )
        self.closed.append(closed)
        if reason == "stop_loss":
            # Book-wide: no new entry for the cooldown, whichever slot stopped.
            signal_minute = int((int(exchange_second) // 60))
            self.cooldown_until_minute = signal_minute + self.stop_loss_cooldown_minutes
            closed["cooldown_until_minute"] = self.cooldown_until_minute
        self._record({"event_type": "paper_trade_exit", "paper_only": True, **closed})
        return closed

    def mark_all(
        self,
        exchange_second: int,
        quotes: dict[int, tuple[float, int]],
        *,
        max_age_seconds: int = 60,
        updated_token: int | None = None,
    ) -> list[dict[str, Any]]:
        """Mark every open position a fresh two-sided quote is available for."""
        exits: list[dict[str, Any]] = []
        for position_id, position in list(self.positions.items()):
            if updated_token is not None and updated_token not in (
                position["call_token"], position["put_token"]
            ):
                continue
            call = quotes.get(int(position["call_token"]))
            put = quotes.get(int(position["put_token"]))
            at_square_off = self._stamp(exchange_second).time() >= self.square_off_time
            if call is None or put is None:
                continue
            if not at_square_off and any(
                int(exchange_second) - int(quote[1]) > max_age_seconds
                or int(quote[1]) > int(exchange_second)
                for quote in (call, put)
            ):
                continue
            closed = self.mark(position_id, exchange_second, call[0], put[0])
            if closed is not None:
                exits.append(closed)
        return exits

    # ------------------------------------------------------------ reporting

    def week_breakdown(self) -> dict[str, dict[str, Any]]:
        """Realized and unrealized P&L and trade counts, per week and combined."""
        buckets: dict[str, dict[str, Any]] = {}
        for label in ("week1", "week2", "combined"):
            buckets[label] = {"trades": 0, "open": 0, "realized_pnl_inr": 0.0,
                              "unrealized_pnl_inr": 0.0, "wins": 0, "losses": 0}

        def targets(row: dict[str, Any]) -> list[str]:
            """The row's own week bucket when it is one we track, plus combined."""
            label = f"week{row.get('week')}"
            return ([label] if label in buckets and label != "combined" else []) + ["combined"]

        for row in self.closed:
            if row.get("exit_reason") == LOST_REASON:
                continue
            realized = float(row.get("realized_pnl_inr", 0.0))
            for label in targets(row):
                bucket = buckets[label]
                bucket["trades"] += 1
                bucket["realized_pnl_inr"] += realized
                bucket["wins" if realized > 0 else "losses"] += 1
        for row in self.positions.values():
            unrealized = float(row.get("pnl_inr", 0.0))
            for label in targets(row):
                buckets[label]["open"] += 1
                buckets[label]["unrealized_pnl_inr"] += unrealized
        return buckets

    def snapshot(self) -> dict[str, Any]:
        positions = [dict(row) for row in self.positions.values()]
        return {
            "mode": "PAPER",
            "side": "SHORT_STRADDLE",
            "status": "OPEN" if positions else "FLAT",
            "slots": self.slots,
            "lots_per_slot": self.lots_per_slot,
            "lot_size": self.lot_size,
            "quantity_per_position": self.quantity,
            "open_position_count": len(positions),
            "available_position_slots": self.slots_available,
            "open_positions": positions,
            "closed_positions": [dict(row) for row in self.closed],
            "closed_position_count": len(self.closed),
            "lost_position_count": sum(row.get("exit_reason") == LOST_REASON for row in self.closed),
            "realized_pnl_inr": sum(float(row.get("realized_pnl_inr", 0.0)) for row in self.closed),
            "unrealized_pnl_inr": sum(float(row.get("pnl_inr", 0.0)) for row in positions),
            "profit_target_inr": self.target,
            "stop_loss_inr": self.stop,
            "pnl_includes_costs": self.pnl_includes_costs,
            "horizon_minutes": self.horizon_minutes,
            "square_off_time": self.square_off_time.isoformat(),
            "minimum_entry_gap_minutes": self.minimum_entry_gap_minutes,
            "stop_loss_cooldown_minutes": self.stop_loss_cooldown_minutes,
            "last_entry_minute": self.last_entry_minute,
            "cooldown_until_minute": self.cooldown_until_minute,
            "week_breakdown": self.week_breakdown(),
            "last_event": dict(self.last_event) if self.last_event else None,
        }

    def close(self) -> None:
        self._events.flush()
        self._state.save()
