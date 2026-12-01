"""The demo ledger: every signal the condition passes, carried to its horizon.

This is the unconstrained view of the entry condition. Every minute the
condition passes is recorded here, **including** the minutes the paper book also
took, and each row runs to its full horizon: a target or stop is recorded as a
flag and never closes a row. The gap between this ledger and the book is the
cost of the book's slots, spacing and cooldown.

It is deliberately self-contained. The established pipeline has a similar
ledger, but `tests/test_layout.py::test_pipelines_never_import_each_other`
enforces that pipelines never import one another, and the two intakes differ
anyway: ivrv's exists to observe only the trades capacity turned away, and
hard-codes a two-hour horizon, while these models forecast 180 minutes.
"""

from __future__ import annotations

import csv
from datetime import date, datetime, time, timedelta
from io import StringIO
import json
from pathlib import Path
import threading
from typing import Any, Callable

from .storage import StateFile

#: The CSV column order, which the dashboard's download reuses.
CSV_FIELDS = (
    "position_id", "side", "week", "session_number", "signal_time", "entry_time", "expiry",
    "strike", "quantity", "paper_entered", "paper_skip_reason", "entry_forecast",
    "entry_implied_volatility", "entry_premium", "last_premium",
    "pnl_inr", "peak_pnl_inr", "max_drawdown_inr", "target_profit_inr", "stop_loss_inr",
    "target_hit", "stop_hit", "horizon_time", "evaluation_time", "horizon_pnl_inr",
    "converged", "status",
)

SIDES = frozenset({"SHORT_STRADDLE", "LONG_STRADDLE"})


class DemoLedger:
    """Observation rows for the week1/week2 condition, one per passing signal."""

    def __init__(
        self,
        state_path: Path,
        quantity: int,
        *,
        horizon_minutes: int = 180,
        cutoff_time: time | None = None,
        pnl: Callable[[float, float], float] | None = None,
    ) -> None:
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        # One position is lots x lot size, so the whole quantity is carried here
        # rather than a lot size; P&L multiplies by it directly.
        self.quantity = int(quantity)
        self.horizon_minutes = int(horizon_minutes)
        self.cutoff_time = cutoff_time or time(15, 15)
        # The book passes its own net-or-gross formula, so a demo row's target, stop
        # and result are measured on the same basis as a book position's.
        self._pnl = pnl or (lambda entry, exit_: (entry - exit_) * self.quantity)
        self._state = StateFile(self.state_path, lambda: {"positions": list(self.positions.values())})
        self.lock = threading.RLock()
        self.positions: dict[str, dict[str, Any]] = {}
        if self.state_path.is_file():
            try:
                saved = json.loads(self.state_path.read_text(encoding="utf-8"))
                self.positions = {
                    row["position_id"]: row for row in saved.get("positions", [])
                    if isinstance(row, dict) and row.get("position_id")
                }
            except (OSError, ValueError, KeyError, TypeError):
                self.positions = {}

    def _save(self, *, now: bool) -> None:
        """``now`` for a new or settled row; otherwise at most once a second."""
        if now:
            self._state.save()
        else:
            self._state.mark()

    def flush(self) -> None:
        """Write what a busy tick or a locked file left pending."""
        with self.lock:
            self._state.flush()

    def expire_previous_sessions(self, session_date: date) -> int:
        """Rows an earlier session left tracking never reached a real horizon quote."""
        with self.lock:
            rows = [row for row in self.positions.values()
                    if row["status"] == "TRACKING"
                    and str(row["entry_time"])[:10] < session_date.isoformat()]
            for row in rows:
                row["status"] = "HORIZON_UNAVAILABLE"
            if rows:
                self._save(now=True)
        return len(rows)

    # --------------------------------------------------------------- intake

    def consider(
        self,
        *,
        signal_time: datetime,
        entry_time: datetime,
        expiry: str,
        strike: float,
        call_token: int,
        put_token: int,
        call_price: float,
        put_price: float,
        target: float,
        stop: float,
        week: int | None = None,
        session_number: int | None = None,
        paper_entered: bool = False,
        paper_skip_reason: str = "",
        forecast: float | None = None,
        implied_volatility: float | None = None,
        side: str = "SHORT_STRADDLE",
    ) -> bool:
        """Record one passing signal. True when it was newly added.

        ``paper_entered`` does not refuse the row, unlike the established
        pipeline's ledger; it is stored so the dashboard can show which demo
        rows the book also took.
        """
        if side not in SIDES:
            raise ValueError("invalid demo straddle side")
        if entry_time.time() >= self.cutoff_time:
            return False
        position_id = f"{side}|{signal_time.isoformat(sep=' ')}|{expiry}|{strike:g}"
        with self.lock:
            if position_id in self.positions:
                return False
            premium = float(call_price) + float(put_price)
            self.positions[position_id] = {
                "position_id": position_id,
                "side": side,
                "week": week,
                "session_number": session_number,
                "signal_time": signal_time.isoformat(sep=" "),
                "entry_time": entry_time.isoformat(sep=" "),
                "expiry": expiry,
                "strike": float(strike),
                "quantity": self.quantity,
                "call_token": int(call_token),
                "put_token": int(put_token),
                "paper_entered": bool(paper_entered),
                "paper_skip_reason": paper_skip_reason,
                "entry_forecast": forecast,
                "entry_implied_volatility": implied_volatility,
                "entry_premium": premium,
                "last_premium": premium,
                "pnl_inr": self._pnl(premium, premium),
                "peak_pnl_inr": 0.0,
                "max_drawdown_inr": 0.0,
                "target_profit_inr": float(target),
                "stop_loss_inr": float(stop),
                "target_hit": False,
                "stop_hit": False,
                "horizon_time": (
                    entry_time + timedelta(minutes=self.horizon_minutes)
                ).isoformat(sep=" "),
                "evaluation_time": None,
                "horizon_pnl_inr": None,
                "converged": None,
                "status": "TRACKING",
            }
            self._save(now=True)
        return True

    # ----------------------------------------------------------- marking

    def mark(
        self,
        now: datetime,
        quotes: dict[int, tuple[float, int]],
        exchange_second: int,
        *,
        updated_token: int | None = None,
        max_age_seconds: int = 60,
    ) -> None:
        """Mark every tracking row a fresh two-sided quote is available for.

        A target or stop sets its flag; nothing here closes a row early. A row
        settles only when ``now`` reaches its own ``horizon_time``.
        """
        changed = settled = False
        with self.lock:
            for row in self.positions.values():
                if row["status"] != "TRACKING":
                    continue
                if updated_token is not None and updated_token not in (
                    row["call_token"], row["put_token"]
                ):
                    continue
                if row.get("last_mark_exchange_second") == exchange_second:
                    continue
                call = quotes.get(int(row["call_token"]))
                put = quotes.get(int(row["put_token"]))
                if call is None or put is None:
                    continue
                if any(
                    int(exchange_second) - int(quote[1]) > max_age_seconds
                    or int(quote[1]) > int(exchange_second)
                    for quote in (call, put)
                ):
                    continue
                premium = float(call[0]) + float(put[0])
                direction = -1 if row.get("side") == "LONG_STRADDLE" else 1
                # A long row is the mirror of the short one; this pipeline writes only short.
                pnl = self._pnl(float(row["entry_premium"]), premium) * direction
                row["last_premium"] = premium
                row["last_mark_exchange_second"] = int(exchange_second)
                row["pnl_inr"] = pnl
                row["peak_pnl_inr"] = max(float(row["peak_pnl_inr"]), pnl)
                row["max_drawdown_inr"] = min(
                    float(row["max_drawdown_inr"]), pnl - float(row["peak_pnl_inr"])
                )
                row["target_hit"] = bool(row["target_hit"]) or pnl >= float(row["target_profit_inr"])
                row["stop_hit"] = bool(row["stop_hit"]) or pnl <= float(row["stop_loss_inr"])
                if now >= datetime.fromisoformat(row["horizon_time"]):
                    row["evaluation_time"] = now.isoformat(sep=" ")
                    row["horizon_pnl_inr"] = pnl
                    row["converged"] = pnl > 0
                    row["status"] = "CONVERGED" if pnl > 0 else "NOT_CONVERGED"
                    settled = True
                changed = True
            if changed:
                self._save(now=settled)

    # --------------------------------------------------------- reporting

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            rows = [dict(row) for row in self.positions.values()]
        return {
            "positions": rows,
            "count": len(rows),
            "tracking": sum(row["status"] == "TRACKING" for row in rows),
            "converged": sum(row["status"] == "CONVERGED" for row in rows),
            "not_converged": sum(row["status"] == "NOT_CONVERGED" for row in rows),
        }

    def week_breakdown(self) -> dict[str, dict[str, Any]]:
        """Settled outcomes per week and combined, for the dashboard."""
        buckets = {
            label: {"tracking": 0, "settled": 0, "converged": 0,
                    "horizon_pnl_inr": 0.0, "also_taken_by_book": 0}
            for label in ("week1", "week2", "combined")
        }
        for row in self.snapshot()["positions"]:
            label = f"week{row.get('week')}"
            names = ([label] if label in buckets and label != "combined" else []) + ["combined"]
            for name in names:
                bucket = buckets[name]
                if row.get("status") == "TRACKING":
                    bucket["tracking"] += 1
                else:
                    bucket["settled"] += 1
                    bucket["converged"] += 1 if row.get("converged") else 0
                    bucket["horizon_pnl_inr"] += float(row.get("horizon_pnl_inr") or 0.0)
                bucket["also_taken_by_book"] += 1 if row.get("paper_entered") else 0
        return buckets

    def close_session(self, now: datetime) -> None:
        """Mark today's unsettled rows: the session ended before their horizon."""
        with self.lock:
            changed = False
            for row in self.positions.values():
                if (row["status"] == "TRACKING"
                        and str(row["entry_time"])[:10] == now.date().isoformat()):
                    row["status"] = "HORIZON_UNAVAILABLE"
                    changed = True
            if changed:
                self._save(now=True)

    def csv_bytes(self) -> bytes:
        return rows_to_csv(self.snapshot()["positions"])

    def save_session_csv(self, session_date: str) -> Path:
        path = self.state_path.with_name(f"{self.state_path.stem}_{session_date}.csv")
        path.write_bytes(self.csv_bytes())
        return path


def rows_to_csv(rows: list[dict[str, Any]]) -> bytes:
    """The ledger's rows as CSV, in ``CSV_FIELDS`` order."""
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")
