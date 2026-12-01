"""The service worker adapter for the week1/week2 180-minute RV models.

One evaluation per completed minute. The feature stream gives the vega-weighted
ATM implied volatility; ``rv180_week_router`` gives the day's model and its
180-minute realized-volatility forecast; ``strategy.evaluate_entry`` turns the
pair into a condition, an output and a reason; the demo ledger takes every pass
and the paper book takes the ones its slots, spacing and cooldown allow.

Deliberately this pipeline calls ``AtmFeatureStream._build_current_row`` but not
``_add_lags_and_spot_features``, so the established pipeline's 61-consecutive-
minute lag warm-up does not apply here. These models need 31 consecutive
one-minute spot points, which is what is enforced instead.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import logging
import math
from pathlib import Path
import threading
from typing import Any

import pandas as pd
import yaml

from voltr.core.clock import MARKET_TIMEZONE, NSE_EPOCH, wall_nse_second
from voltr.core.io import json_clean
from voltr.market.atm_features import AtmFeatureStream

import rv180_week_router as router

from .book import PaperBook
from .costs import Rates, round_trip_costs
from .demo import DemoLedger
from .storage import Journal
from .strategy import ConditionResult, evaluate_entry, parse_time

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("rv180weeks")

#: The models require 31 consecutive one-minute spot points ending at the signal.
REQUIRED_SPOT_MINUTES = 31
#: Session open, in minutes since local midnight; the models' timebin origin.
SESSION_OPEN_MINUTE = 9 * 60 + 15


def load_settings(path: Path | None = None) -> dict[str, Any]:
    """This pipeline's own config.yaml."""
    source = Path(path) if path is not None else ROOT / "config.yaml"
    return yaml.safe_load(source.read_text(encoding="utf-8")) or {}


class Rv180FeatureStream(AtmFeatureStream):
    """Five-strike ATM features, the week model's forecast, and the two ledgers."""

    def __init__(
        self,
        config: dict,
        contracts: dict[int, Any],
        lot_size: int,
        expiry: date,
        future_token: int,
        source: dict[str, Any],
        *,
        settings: dict[str, Any] | None = None,
        forecaster: Any | None = None,
    ) -> None:
        super().__init__(config, contracts, lot_size, expiry, future_token, source)
        self.settings = settings or load_settings()
        entry = dict(self.settings.get("entry", {}))
        self.required_gap = float(entry.get("iv_gap_decimal", 0.02))
        self.earliest_time = parse_time(entry.get("earliest_time", "09:46"))
        self.latest_time = parse_time(entry.get("latest_time", "12:15"))
        self.require_quality = bool(entry.get("require_quality_entry_ok", True))
        self.max_quote_age = int(dict(self.settings.get("quotes", {})).get("max_age_seconds", 60))

        paths = dict(self.settings.get("paths", {}))
        self.rates = Rates.from_config(
            config,
            float(dict(self.settings.get("costs", {})).get("slippage_premium_points", 2.0)),
        )
        self.book = PaperBook(
            self.settings, self.rates, lot_size,
            state_path=ROOT / str(paths.get("state_file", "logs/paper_position_state.json")),
            events_path=ROOT / str(paths.get("events_log", "logs/paper_trade_events.jsonl")),
        )
        demo = dict(self.settings.get("demo", {}))
        self.demo_enabled = bool(demo.get("enabled", True))
        self.demo = DemoLedger(
            ROOT / str(paths.get("demo_state_file", "logs/demo_positions.json")),
            self.book.quantity,
            horizon_minutes=int(demo.get("horizon_minutes", self.book.horizon_minutes)),
            cutoff_time=self.book.square_off_time,
            pnl=self.book._pnl,
        )
        self.session_date = (
            date.fromisoformat(str(config["contract_asof_date"]))
            if config.get("contract_asof_date")
            else datetime.now(MARKET_TIMEZONE).date()
        )
        # One signal journal per session, so the file the dashboard tails stays
        # the size of a single day rather than growing without bound.
        template = str(paths.get("signals_log", "logs/signals_{date}.jsonl"))
        self.signals_path = ROOT / template.format(date=self.session_date.isoformat())
        self._signals = Journal(self.signals_path, json_clean)
        for row in self.book.expire_previous_sessions(self.session_date):
            LOGGER.warning("position %s was left open by an earlier session", row["position_id"])
        self.demo.expire_previous_sessions(self.session_date)
        self.lock = threading.RLock()
        self.latest_event: dict[str, Any] = {"state": "WAITING", "reason": "no_completed_minute_yet"}
        self.recent_events: list[dict[str, Any]] = []
        self.fault_reason: str | None = None
        self.gap_after_minute: int | None = None
        self.error: str | None = None
        self.evaluations = 0

        # Resolve the day's model once. A calendar or model failure must not take
        # the worker down: it blocks entries and shows up on the dashboard.
        self.selection: router.WeekSelection | None = None
        self.forecaster = forecaster
        try:
            self.selection = router.describe(self.session_date)
            if self.forecaster is None and self.selection.week is not None:
                _, self.forecaster = router.load_model(self.session_date)
        except Exception as exc:  # calendar gap, missing artifact, bad pickle
            self.error = f"model_selection_failed: {exc}"
            LOGGER.exception("week model selection failed for %s", self.session_date)

    # ------------------------------------------------------------- helpers

    @property
    def week(self) -> int | None:
        return self.selection.week if self.selection else None

    def _spot_window(self, minute: int) -> pd.Series | None:
        """31 consecutive one-minute spot closes ending at ``minute``, or None."""
        first = minute - REQUIRED_SPOT_MINUTES + 1
        values: list[float] = []
        for cursor in range(first, minute + 1):
            bar = self.spot_bars.get(cursor)
            if bar is None or not math.isfinite(bar.close) or bar.close <= 0:
                return None
            values.append(float(bar.close))
        index = pd.date_range(
            end=pd.Timestamp(NSE_EPOCH + timedelta(minutes=minute), tz=MARKET_TIMEZONE),
            periods=REQUIRED_SPOT_MINUTES,
            freq="min",
        )
        return pd.Series(values, index=index)

    def _forecast(self, minute: int) -> tuple[float | None, str | None]:
        """The active week model's 180-minute RV forecast for ``minute``."""
        if self.forecaster is None or self.selection is None or self.selection.week is None:
            return None, "no_model_today"
        window = self._spot_window(minute)
        if window is None:
            return None, "spot_window_incomplete"
        stamp = pd.Timestamp(NSE_EPOCH + timedelta(minutes=minute), tz=MARKET_TIMEZONE)
        try:
            value = router.week_module(self.selection.week).predict_rv(
                self.forecaster, window, stamp, self.expiry,
                session=self.selection.session_number,
            )
        except Exception as exc:
            LOGGER.warning("forecast failed at minute %s: %s", minute, exc)
            return None, "forecast_unavailable"
        return float(value), None

    def _fresh_quote(self, token: int, exchange_second: int) -> float | None:
        """The freshest last-traded price for ``token``, or None when it is stale."""
        tick = self.latest_option_ticks.get(int(token))
        if tick is None:
            return None
        price, tick_time = float(tick[0]), int(tick[1])
        if tick_time > int(exchange_second):
            return None
        if int(exchange_second) - tick_time > self.max_quote_age:
            return None
        if not math.isfinite(price) or price <= 0:
            return None
        return price

    def _publish(self, event: dict[str, Any]) -> None:
        with self.lock:
            self.latest_event = event
            self.recent_events.append(event)
            del self.recent_events[:-500]
        self._signals.append(event)

    def _set_wait(self, minute: int, reason: str, **details: Any) -> None:
        """Base-class hook: a minute that produced no evaluation."""
        self._publish({
            "state": "WARMUP",
            "reason": reason,
            "exchange_minute": (NSE_EPOCH + timedelta(minutes=minute)).isoformat(sep=" "),
            "minute": minute,
            "available_spot_minutes": len(self.spot_bars),
            "required_spot_minutes": REQUIRED_SPOT_MINUTES,
            **self._context(),
            **details,
        })

    def _context(self) -> dict[str, Any]:
        selection = self.selection
        return {
            "week": selection.week if selection else None,
            "session_number": selection.session_number if selection else None,
            "previous_monthly_expiry": (
                selection.previous_monthly_expiry.isoformat() if selection else None
            ),
            "session_date": self.session_date.isoformat(),
            "model_directory": (
                router.WEEK_MODEL_DIRECTORIES.get(selection.week) if selection and selection.week
                else None
            ),
            "expiry": self.expiry.isoformat(),
        }

    # --------------------------------------------------------- per-minute

    def _finalize_minute(self, minute: int) -> None:
        spot_bar = self.spot_bars.get(minute)
        future_bar = self.future_bars.get(minute)
        if spot_bar is None or future_bar is None:
            self._set_wait(minute, "missing_completed_spot_or_front_future_bar")
            return
        spot = spot_bar.close
        nearest = min(range(len(self.strikes)), key=lambda index: abs(self.strikes[index] - spot))
        if nearest < 2 or nearest + 2 >= len(self.strikes):
            self._set_wait(minute, "five_strike_window_outside_contract_chain", spot=spot)
            return
        selected = self.strikes[nearest - 2 : nearest + 3]
        prices: dict[float, dict[str, float]] = {}
        for strike in selected:
            pair = self.pairs[strike]
            call = self.option_bars.get(pair["CE"], {}).get(minute)
            put = self.option_bars.get(pair["PE"], {}).get(minute)
            if call is None or put is None:
                self._set_wait(minute, "missing_completed_option_bar", spot=spot, strike=strike)
                return
            prices[strike] = {"CE": call.close, "PE": put.close}

        row = self._build_current_row(minute, spot, future_bar.open, selected, prices)
        if row is None:
            self._set_wait(minute, "invalid_iv_or_surface", spot=spot)
            return
        self.rows_by_minute[minute] = row
        self.spot_by_minute[minute] = spot

        forecast, forecast_problem = self._forecast(minute)
        strike = float(row["entry_strike"])
        pair = self.pairs[strike]
        exchange_second = int(self.latest_exchange_second or minute * 60)
        call_price = self._fresh_quote(pair["CE"], exchange_second)
        put_price = self._fresh_quote(pair["PE"], exchange_second)

        selection = self.selection
        condition = evaluate_entry(
            minute=minute,
            signal_time=(NSE_EPOCH + timedelta(minutes=minute)).time(),
            week=selection.week if selection else None,
            session_number=selection.session_number if selection else None,
            forecast=forecast,
            implied_volatility=row.get("entry_atm_iv_vega_weighted"),
            required_gap=self.required_gap,
            earliest_time=self.earliest_time,
            latest_time=self.latest_time,
            spot_window_complete=forecast_problem != "spot_window_incomplete",
            quality_entry_ok=bool(row.get("quality_entry_ok", True)),
            require_quality_entry_ok=self.require_quality,
            quotes_fresh=call_price is not None and put_price is not None,
            slots_available=self.book.slots_available,
            minutes_since_last_entry=self.book.minutes_since_last_entry(minute),
            minimum_entry_gap_minutes=self.book.minimum_entry_gap_minutes,
            cooldown_minutes_remaining=self.book.cooldown_minutes_remaining(minute),
            feed_fault=self.fault_reason,
        )
        self.evaluations += 1
        entered = None
        if condition.condition_passed and call_price is not None and put_price is not None:
            entered = self._take(condition, minute, exchange_second, strike, pair,
                                 call_price, put_price, row)
        self._publish(self._event(minute, row, condition, spot, future_bar.open,
                                  call_price, put_price, entered))

    def _take(
        self, condition: ConditionResult, minute: int, exchange_second: int, strike: float,
        pair: dict[str, int], call_price: float, put_price: float, row: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Give a passing signal to the book when allowed, and always to demo."""
        position = None
        if condition.decision == "ENTERED":
            position = self.book.try_enter(
                minute=minute, exchange_second=exchange_second,
                week=int(condition.week), session_number=int(condition.session_number or 0),
                expiry=self.expiry, strike=strike,
                call_token=pair["CE"], put_token=pair["PE"],
                call_price=call_price, put_price=put_price,
                forecast=float(condition.forecast or 0.0),
                implied_volatility=float(condition.implied_volatility or 0.0),
                reason=condition.reason,
            )
        if self.demo_enabled:
            self.demo.consider(
                signal_time=NSE_EPOCH + timedelta(minutes=minute),
                entry_time=NSE_EPOCH + timedelta(seconds=exchange_second),
                expiry=self.expiry.isoformat(), strike=strike,
                call_token=pair["CE"], put_token=pair["PE"],
                call_price=call_price, put_price=put_price,
                target=self.book.target, stop=self.book.stop,
                week=condition.week, session_number=condition.session_number,
                forecast=condition.forecast, implied_volatility=condition.implied_volatility,
                paper_entered=position is not None,
                paper_skip_reason="" if position is not None else condition.reason,
            )
        return position

    def _event(
        self, minute: int, row: dict[str, Any], condition: ConditionResult, spot: float,
        future_open: float, call_price: float | None, put_price: float | None,
        entered: dict[str, Any] | None,
    ) -> dict[str, Any]:
        premium = (
            (call_price + put_price) if call_price is not None and put_price is not None else None
        )
        return {
            "event_type": "rv180weeks_inference",
            "state": "READY",
            "reason": condition.reason,
            "exchange_minute": (NSE_EPOCH + timedelta(minutes=minute)).isoformat(sep=" "),
            "minute": minute,
            "available_spot_minutes": len(self.spot_bars),
            "required_spot_minutes": REQUIRED_SPOT_MINUTES,
            "evaluation_count": self.evaluations,
            **self._context(),
            "condition": condition.as_dict(),
            "market": {
                "spot": spot,
                "front_future_open": future_open,
                "strike": float(row["entry_strike"]),
                "call_price": call_price,
                "put_price": put_price,
                "straddle_price": premium,
                "atm_iv_vega_weighted": row.get("entry_atm_iv_vega_weighted"),
                "atm_iv_call": row.get("entry_iv_call"),
                "atm_iv_put": row.get("entry_iv_put"),
                "quality_entry_ok": row.get("quality_entry_ok"),
            },
            "cost_estimate": (
                round_trip_costs(premium, premium, self.book.quantity, self.rates)
                if premium is not None else {}
            ),
            "entered_position_id": entered["position_id"] if entered else None,
            "features": {
                name: value for name, value in row.items()
                if not isinstance(value, (dict, list))
            },
        }

    # ------------------------------------------------- marking open positions

    def _mark_paper_position(self, exchange_second: int, **details: Any) -> None:
        """Base-class hook, called on every decoded spot and option tick."""
        token = details.get("updated_token")
        quotes = dict(self.latest_option_ticks)
        self.book.mark_all(
            int(exchange_second), quotes,
            max_age_seconds=self.max_quote_age,
            updated_token=int(token) if token is not None else None,
        )
        if self.demo_enabled:
            self.demo.mark(
                NSE_EPOCH + timedelta(seconds=int(exchange_second)), quotes,
                int(exchange_second),
                updated_token=int(token) if token is not None else None,
                max_age_seconds=self.max_quote_age,
            )

    # ----------------------------------------------------------- reporting

    def note_feed_gap(self) -> None:
        """Remember the minute being assembled when a packet went missing."""
        observed = [m for m in (self.latest_spot_minute, self.latest_future_minute) if m is not None]
        self.gap_after_minute = max(observed, default=wall_nse_second() // 60)

    def feed_gap_recovered(self) -> bool:
        """True once a full spot window has been rebuilt from minutes after the gap."""
        end, boundary = self.last_finalized_minute, self.gap_after_minute
        if end is None or boundary is None or end - boundary < REQUIRED_SPOT_MINUTES:
            return False
        return self._spot_window(end) is not None

    def status(self) -> dict[str, Any]:
        with self.lock:
            latest = dict(self.latest_event)
        latest["paper_trading"] = self.book.snapshot()
        latest["demo_positions"] = {
            **self.demo.snapshot(), "week_breakdown": self.demo.week_breakdown(),
            "enabled": self.demo_enabled, "horizon_minutes": self.demo.horizon_minutes,
        }
        latest["entry_rules"] = {
            "condition": "vega-weighted ATM IV > 180m RV forecast + gap",
            "iv_gap_decimal": self.required_gap,
            "earliest_time": self.earliest_time.isoformat(),
            "latest_time": self.latest_time.isoformat(),
            "slots": self.book.slots,
            "lots_per_slot": self.book.lots_per_slot,
            "quantity_per_position": self.book.quantity,
            "profit_target_inr": self.book.target,
            "stop_loss_inr": self.book.stop,
            "minimum_entry_gap_minutes": self.book.minimum_entry_gap_minutes,
            "stop_loss_cooldown_minutes": self.book.stop_loss_cooldown_minutes,
            "horizon_minutes": self.book.horizon_minutes,
            "square_off_time": self.book.square_off_time.isoformat(),
            "pnl_includes_costs": self.book.pnl_includes_costs,
        }
        latest["runtime"] = {
            **latest.get("runtime", {}),
            "paper_only": True,
            "required_spot_minutes": REQUIRED_SPOT_MINUTES,
            "available_spot_minutes": len(self.spot_bars),
            "latest_spot_minute": self.latest_spot_minute,
            "latest_future_minute": self.latest_future_minute,
            "server_time": datetime.now(MARKET_TIMEZONE).isoformat(sep=" "),
            **self._context(),
        }
        if self.fault_reason:
            latest["fault"] = self.fault_reason
        if self.error:
            latest["error"] = self.error
            latest["state"] = "DEGRADED"
        return latest

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.recent_events)[-int(limit):]

    def flush(self) -> None:
        """Once a second: write anything a busy tick or a locked file left pending."""
        self._signals.flush()
        self.book.flush()
        self.demo.flush()

    def close(self) -> None:
        self._signals.flush()
        self.book.close()
        if self.demo_enabled:
            self.demo.close_session(datetime.now(MARKET_TIMEZONE).replace(tzinfo=None))
            try:
                self.demo.save_session_csv(self.session_date.isoformat())
            except OSError:
                LOGGER.warning("could not write the demo session CSV")


class Rv180WeeksAdapter:
    """The service adapter: see docs/ARCHITECTURE.md ("Adapter contract")."""

    def __init__(
        self,
        config: dict,
        contracts: dict[int, Any],
        lot_size: int,
        expiry: date,
        future_token: int,
        source: dict[str, Any],
    ) -> None:
        self.config = config
        self.decode_spot = source["decode_banknifty_7207"]
        self.stream = Rv180FeatureStream(
            config, contracts, lot_size, expiry, future_token, source
        )

    def index(self, message: bytes) -> None:
        self.stream.on_index_message(message)

    def market(self, update: Any) -> None:
        self.stream.on_market_update(update)

    def oi(self, message: bytes) -> None:
        self.stream.on_oi_message(message)

    def pulse(self) -> None:
        """Time-based exits: the square-off must fire without any further tick."""
        self.stream._mark_paper_position(wall_nse_second(), time_only=True)
        self.stream.flush()

    def fault(self, reason: str | None) -> None:
        self.stream.fault_reason = reason

    def note_feed_gap(self) -> None:
        self.stream.note_feed_gap()

    def feed_gap_recovered(self) -> bool:
        return self.stream.feed_gap_recovered()

    def status(self) -> dict[str, Any]:
        return self.stream.status()

    def recent(self) -> list[dict[str, Any]]:
        return self.stream.recent()

    def close(self) -> None:
        self.stream.close()
