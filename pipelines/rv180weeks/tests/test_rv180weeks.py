"""Condition, paper book, demo ledger, and the promise that ivrv is unchanged."""

from datetime import date, datetime, time, timedelta

import pytest

from voltr.core.clock import NSE_EPOCH

from pipelines.rv180weeks import costs as cost_module
from pipelines.rv180weeks.book import PaperBook
from pipelines.rv180weeks.demo import DemoLedger
from pipelines.rv180weeks.strategy import evaluate_entry, parse_time

SESSION = date(2026, 12, 1)          # session 5 of the cycle, a week1 day
EXPIRY = date(2026, 12, 29)
CALL, PUT = 101, 202
RATE_CONFIG = {
    "stt_sell_premium_rate": 0.0015,
    "nse_options_transaction_rate": 0.0003553,
    "sebi_turnover_rate": 1e-06,
    "stamp_buy_premium_rate": 3e-05,
    "gst_rate": 0.18,
}


def at(hour: int, minute: int, second: int = 0) -> int:
    """Exchange seconds for a local time on the session date."""
    stamp = datetime(SESSION.year, SESSION.month, SESSION.day, hour, minute, second)
    return int((stamp - NSE_EPOCH).total_seconds())


def minute_of(exchange_second: int) -> int:
    return exchange_second // 60


@pytest.fixture
def rates() -> cost_module.Rates:
    return cost_module.Rates.from_config(RATE_CONFIG, slippage_premium_points=2.0)


@pytest.fixture
def settings() -> dict:
    return {
        "book": {
            "slots": 3, "lots_per_slot": 5, "horizon_minutes": 180,
            "square_off_time": "15:15:00", "profit_target_inr": 10000.0,
            "stop_loss_inr": -10000.0, "pnl_includes_costs": True,
            "minimum_entry_gap_minutes": 5, "stop_loss_cooldown_minutes": 120,
        }
    }


@pytest.fixture
def book(tmp_path, settings, rates) -> PaperBook:
    return PaperBook(settings, rates, lot_size=35,
                     state_path=tmp_path / "state.json",
                     events_path=tmp_path / "events.jsonl")


def enter(book: PaperBook, exchange_second: int, strike: float = 50000.0,
          premium: float = 400.0, week: int = 1):
    return book.try_enter(
        minute=minute_of(exchange_second), exchange_second=exchange_second,
        week=week, session_number=5, expiry=EXPIRY, strike=strike,
        call_token=CALL, put_token=PUT,
        call_price=premium / 2, put_price=premium / 2,
        forecast=0.14, implied_volatility=0.18,
    )


# ----------------------------------------------------------------- condition

CONDITION_DEFAULTS = dict(
    minute=1, signal_time=time(10, 0), week=1, session_number=5,
    required_gap=0.02, earliest_time=time(9, 46), latest_time=time(12, 15),
    spot_window_complete=True,
)


def condition(**overrides):
    return evaluate_entry(**{**CONDITION_DEFAULTS, **overrides})


def test_condition_passes_strictly_above_forecast_plus_gap():
    result = condition(forecast=0.14, implied_volatility=0.1601)
    assert result.condition_passed is True
    assert result.decision == "ENTERED"
    assert result.reason == "entered"
    assert result.threshold == pytest.approx(0.16)
    assert result.measured_gap == pytest.approx(0.0201)


@pytest.mark.parametrize("iv", [0.16, 0.1599, 0.10])
def test_condition_fails_at_or_below_the_threshold(iv):
    result = condition(forecast=0.14, implied_volatility=iv)
    assert result.condition_passed is False
    assert result.decision == "BLOCKED"
    assert result.reason == "condition_failed_iv_below_forecast_plus_gap"


def test_no_model_day_short_circuits():
    result = condition(week=None, session_number=11, forecast=0.14, implied_volatility=0.30)
    assert result.decision == "NO_MODEL_TODAY"
    assert result.reason == "no_model_today"
    assert result.condition_passed is False


@pytest.mark.parametrize("signal_time", [time(9, 45), time(12, 16)])
def test_outside_the_entry_window(signal_time):
    result = condition(signal_time=signal_time, forecast=0.14, implied_volatility=0.30)
    assert result.reason == "outside_entry_window"


@pytest.mark.parametrize("overrides,reason", [
    (dict(spot_window_complete=False), "spot_window_incomplete"),
    (dict(forecast=None), "forecast_unavailable"),
    (dict(implied_volatility=float("nan")), "iv_unavailable"),
    (dict(quality_entry_ok=False), "quality_entry_not_ok"),
])
def test_condition_cannot_be_computed(overrides, reason):
    base = dict(forecast=0.14, implied_volatility=0.30)
    assert condition(**{**base, **overrides}).reason == reason


@pytest.mark.parametrize("overrides,reason", [
    (dict(cooldown_minutes_remaining=84), "stop_loss_cooldown_active"),
    (dict(minutes_since_last_entry=4), "entry_gap_below_minimum"),
    (dict(slots_available=0), "all_slots_full"),
    (dict(quotes_fresh=False), "stale_or_missing_option_quote"),
])
def test_a_passing_condition_blocked_only_by_book_gates(overrides, reason):
    result = condition(forecast=0.14, implied_volatility=0.30, **overrides)
    # The condition's own verdict is preserved so demo stays comparable.
    assert result.condition_passed is True
    assert result.decision == "DEMO_ONLY"
    assert result.reason == reason


def test_a_five_minute_gap_is_allowed():
    assert condition(forecast=0.14, implied_volatility=0.30,
                     minutes_since_last_entry=5).decision == "ENTERED"


# ---------------------------------------------------------------- paper book

def test_quantity_is_five_lots(book):
    assert book.lots_per_slot == 5 and book.lot_size == 35
    assert book.quantity == 175
    position = enter(book, at(10, 0))
    assert position["quantity"] == 175 and position["lots"] == 5


def test_three_slots_fill_and_the_fourth_is_refused(book):
    for index, hour_minute in enumerate([(10, 0), (10, 5), (10, 10)], start=1):
        position = enter(book, at(*hour_minute), strike=50000.0 + index)
        assert position is not None and position["slot"] == index
    assert book.slots_available == 0
    assert enter(book, at(10, 20), strike=50099.0) is None


def test_minimum_entry_gap(book):
    assert enter(book, at(10, 0)) is not None
    assert enter(book, at(10, 4), strike=50001.0) is None      # 4 minutes
    assert enter(book, at(10, 5), strike=50002.0) is not None  # 5 minutes


def test_stop_loss_starts_a_book_wide_cooldown_and_blocks_entries(book):
    position = enter(book, at(10, 0), premium=400.0)
    # A premium rise of 60 points on 175 quantity is -10,500 gross, past the stop.
    closed = book.mark(position["position_id"], at(10, 30), 230.0, 230.0)
    assert closed is not None and closed["exit_reason"] == "stop_loss"
    assert closed["realized_pnl_inr"] <= book.stop

    stop_minute = minute_of(at(10, 30))
    assert book.cooldown_until_minute == stop_minute + 120
    assert book.cooldown_minutes_remaining(stop_minute + 119) == 1
    assert enter(book, at(12, 29), strike=50003.0) is None      # 119 minutes later
    assert book.cooldown_minutes_remaining(stop_minute + 120) == 0


def test_a_position_opened_after_the_cooldown_gets_its_own_full_horizon(book):
    first = enter(book, at(10, 0), premium=400.0)
    book.mark(first["position_id"], at(10, 30), 230.0, 230.0)   # stop
    later = enter(book, at(12, 31), strike=50004.0, premium=300.0)
    assert later is not None
    horizon = datetime.fromisoformat(later["horizon_datetime"])
    assert horizon - datetime.fromisoformat(later["entry_datetime"]) == timedelta(minutes=180)


def test_profit_target_exit(book):
    position = enter(book, at(10, 0), premium=400.0)
    closed = book.mark(position["position_id"], at(11, 0), 130.0, 130.0)
    assert closed["exit_reason"] == "profit_target"
    assert closed["realized_pnl_inr"] >= book.target


def test_horizon_exit_at_exactly_180_minutes(book):
    position = enter(book, at(10, 0), premium=400.0)
    assert book.mark(position["position_id"], at(12, 59), 200.0, 200.0) is None
    closed = book.mark(position["position_id"], at(13, 0), 200.0, 200.0)
    assert closed["exit_reason"] == "horizon"


def test_square_off_outranks_the_target(book):
    position = enter(book, at(12, 0), premium=400.0)
    closed = book.mark(position["position_id"], at(15, 15), 130.0, 130.0)
    assert closed["exit_reason"] == "session_square_off"


def test_no_entry_at_or_after_square_off(book):
    assert enter(book, at(15, 15)) is None


def test_net_pnl_is_gross_minus_costs(book, rates):
    position = enter(book, at(10, 0), premium=400.0)
    closed = book.mark(position["position_id"], at(13, 0), 190.0, 190.0)
    gross = (400.0 - 380.0) * 175
    expected = gross - closed["costs"]["estimated_total"]
    assert closed["realized_pnl_inr"] == pytest.approx(expected)
    assert closed["realized_pnl_inr"] < gross          # costs always reduce it
    assert closed["costs"]["slippage"] == pytest.approx(2.0 * 175)


def test_gross_mode_skips_costs(tmp_path, settings, rates):
    settings["book"]["pnl_includes_costs"] = False
    book = PaperBook(settings, rates, 35, state_path=tmp_path / "s.json",
                     events_path=tmp_path / "e.jsonl")
    position = enter(book, at(10, 0), premium=400.0)
    closed = book.mark(position["position_id"], at(13, 0), 190.0, 190.0)
    assert closed["realized_pnl_inr"] == pytest.approx((400.0 - 380.0) * 175)


def test_week_breakdown_splits_by_week(book):
    first = enter(book, at(10, 0), premium=400.0, week=1)
    book.mark(first["position_id"], at(13, 0), 190.0, 190.0)
    enter(book, at(13, 5), strike=50005.0, premium=300.0, week=2)
    breakdown = book.week_breakdown()
    assert breakdown["week1"]["trades"] == 1 and breakdown["week2"]["trades"] == 0
    assert breakdown["week2"]["open"] == 1
    assert breakdown["combined"]["trades"] == 1 and breakdown["combined"]["open"] == 1


def test_state_survives_a_restart(tmp_path, settings, rates):
    state, events = tmp_path / "s.json", tmp_path / "e.jsonl"
    first = PaperBook(settings, rates, 35, state_path=state, events_path=events)
    position = enter(first, at(10, 0))
    first.close()
    second = PaperBook(settings, rates, 35, state_path=state, events_path=events)
    assert position["position_id"] in second.positions
    assert second.last_entry_minute == minute_of(at(10, 0))


def test_rejected_settings(tmp_path, rates):
    for broken in ({"slots": 0}, {"lots_per_slot": 0},
                   {"profit_target_inr": -1.0}, {"stop_loss_inr": 1.0}):
        with pytest.raises(ValueError):
            PaperBook({"book": broken}, rates, 35,
                      state_path=tmp_path / "s.json", events_path=tmp_path / "e.jsonl")


# --------------------------------------------------------------- demo ledger

@pytest.fixture
def ledger(tmp_path) -> DemoLedger:
    return DemoLedger(tmp_path / "demo.json", quantity=175, horizon_minutes=180)


def consider(ledger: DemoLedger, hour: int, minute: int, *, paper_entered: bool = False,
             strike: float = 50000.0, premium: float = 400.0) -> bool:
    stamp = datetime(SESSION.year, SESSION.month, SESSION.day, hour, minute)
    return ledger.consider(
        signal_time=stamp, entry_time=stamp, expiry=EXPIRY.isoformat(), strike=strike,
        call_token=CALL, put_token=PUT, call_price=premium / 2, put_price=premium / 2,
        target=10000.0, stop=-10000.0, week=1, session_number=5,
        paper_entered=paper_entered,
    )


def test_demo_takes_a_signal_the_book_also_took(ledger):
    assert consider(ledger, 10, 0, paper_entered=True) is True
    row = ledger.snapshot()["positions"][0]
    assert row["paper_entered"] is True
    assert row["status"] == "TRACKING"
    assert row["quantity"] == 175


def test_demo_horizon_is_180_minutes_not_two_hours(ledger):
    consider(ledger, 10, 0)
    row = ledger.snapshot()["positions"][0]
    assert datetime.fromisoformat(row["horizon_time"]) == datetime(2026, 12, 1, 13, 0)


def test_demo_flags_the_stop_but_does_not_close(ledger):
    consider(ledger, 10, 0, premium=400.0)
    row_id = ledger.snapshot()["positions"][0]["position_id"]
    now = datetime(2026, 12, 1, 10, 30)
    ledger.mark(now, {CALL: (230.0, at(10, 30)), PUT: (230.0, at(10, 30))}, at(10, 30))
    row = ledger.positions[row_id]
    assert row["stop_hit"] is True
    assert row["status"] == "TRACKING"        # still running
    assert row["horizon_pnl_inr"] is None


def test_demo_settles_at_its_horizon(ledger):
    consider(ledger, 10, 0, premium=400.0)
    row_id = ledger.snapshot()["positions"][0]["position_id"]
    now = datetime(2026, 12, 1, 13, 0)
    ledger.mark(now, {CALL: (150.0, at(13, 0)), PUT: (150.0, at(13, 0))}, at(13, 0))
    row = ledger.positions[row_id]
    assert row["status"] == "CONVERGED"
    assert row["converged"] is True
    assert row["horizon_pnl_inr"] == pytest.approx((400.0 - 300.0) * 175)


def test_demo_refuses_after_the_cutoff(ledger):
    assert consider(ledger, 15, 15) is False


def test_demo_is_idempotent_per_signal(ledger):
    assert consider(ledger, 10, 0) is True
    assert consider(ledger, 10, 0) is False


def test_demo_week_breakdown(ledger):
    consider(ledger, 10, 0, paper_entered=True)
    consider(ledger, 10, 1, strike=50001.0)
    breakdown = ledger.week_breakdown()
    assert breakdown["week1"]["tracking"] == 2
    assert breakdown["combined"]["also_taken_by_book"] == 1


# ---------------------------------------------------------------- settings

def test_shipped_config_matches_the_agreed_rules():
    from pipelines.rv180weeks.pipeline import load_settings

    settings = load_settings()
    book = settings["book"]
    assert book["slots"] == 3
    assert book["lots_per_slot"] == 5
    assert book["profit_target_inr"] == 10000.0
    assert book["stop_loss_inr"] == -10000.0
    assert book["minimum_entry_gap_minutes"] == 5
    assert book["stop_loss_cooldown_minutes"] == 120
    assert book["horizon_minutes"] == 180
    assert settings["entry"]["iv_gap_decimal"] == 0.02
    assert settings["demo"]["horizon_minutes"] == 180
    assert parse_time(book["square_off_time"]) == time(15, 15)


# ------------------------------------ the book's refusals still reach demo

def _take_signal(book, ledger, hour, minute, strike, *, premium=398.0):
    """Drive the real ``_take`` so the wiring between book and demo is tested."""
    from types import SimpleNamespace
    from pipelines.rv180weeks.pipeline import Rv180FeatureStream

    stub = SimpleNamespace(book=book, demo=ledger, demo_enabled=True, expiry=EXPIRY)
    exchange_second = at(hour, minute)
    signal_minute = minute_of(exchange_second)
    result = evaluate_entry(
        minute=signal_minute, signal_time=time(hour, minute), week=1, session_number=5,
        forecast=0.14, implied_volatility=0.19, required_gap=0.02,
        earliest_time=time(9, 46), latest_time=time(12, 15), spot_window_complete=True,
        slots_available=book.slots_available,
        minutes_since_last_entry=book.minutes_since_last_entry(signal_minute),
        minimum_entry_gap_minutes=book.minimum_entry_gap_minutes,
        cooldown_minutes_remaining=book.cooldown_minutes_remaining(signal_minute),
    )
    taken = Rv180FeatureStream._take(
        stub, result, signal_minute, exchange_second, strike,
        {"CE": CALL, "PE": PUT}, premium / 2, premium / 2, {},
    )
    return result, taken


def test_a_signal_refused_for_slot_capacity_is_still_kept_in_demo(book, ledger):
    for index, (hour, minute) in enumerate([(10, 0), (10, 5), (10, 10)]):
        result, taken = _take_signal(book, ledger, hour, minute, 59500.0 + index)
        assert result.decision == "ENTERED" and taken is not None
    assert book.slots_available == 0

    result, taken = _take_signal(book, ledger, 10, 15, 59503.0)
    assert result.condition_passed is True       # the condition still said yes
    assert result.decision == "DEMO_ONLY"
    assert result.reason == "all_slots_full"
    assert taken is None                         # the book refused it

    rows = ledger.snapshot()["positions"]
    assert len(rows) == 4                        # and demo kept it anyway
    blocked = [row for row in rows if row["paper_skip_reason"] == "all_slots_full"]
    assert len(blocked) == 1
    assert blocked[0]["paper_entered"] is False
    assert blocked[0]["status"] == "TRACKING"
    assert blocked[0]["quantity"] == book.quantity


def test_a_signal_refused_for_spacing_is_still_kept_in_demo(book, ledger):
    _take_signal(book, ledger, 10, 0, 59500.0)
    result, taken = _take_signal(book, ledger, 10, 4, 59501.0)   # only 4 minutes later
    assert result.reason == "entry_gap_below_minimum"
    assert taken is None
    rows = ledger.snapshot()["positions"]
    assert len(rows) == 2
    assert rows[1]["paper_entered"] is False
    assert rows[1]["paper_skip_reason"] == "entry_gap_below_minimum"


def test_a_signal_refused_during_the_stop_cooldown_is_still_kept_in_demo(book, ledger):
    _, first = _take_signal(book, ledger, 10, 0, 59500.0, premium=400.0)
    book.mark(first["position_id"], at(10, 30), 230.0, 230.0)     # stop loss
    assert book.cooldown_minutes_remaining(minute_of(at(11, 0))) > 0

    result, taken = _take_signal(book, ledger, 11, 0, 59501.0)
    assert result.condition_passed is True
    assert result.reason == "stop_loss_cooldown_active"
    assert taken is None
    rows = ledger.snapshot()["positions"]
    assert len(rows) == 2
    assert rows[1]["paper_skip_reason"] == "stop_loss_cooldown_active"


def test_every_refused_signal_is_recoverable_from_the_demo_ledger(book, ledger):
    """The ledger must distinguish what the book took from what it turned away."""
    for index, (hour, minute) in enumerate([(10, 0), (10, 5), (10, 10), (10, 15), (10, 20)]):
        _take_signal(book, ledger, hour, minute, 59500.0 + index)
    rows = ledger.snapshot()["positions"]
    assert len(rows) == 5
    assert sum(row["paper_entered"] for row in rows) == 3
    assert [row["paper_skip_reason"] for row in rows[3:]] == ["all_slots_full"] * 2
    breakdown = ledger.week_breakdown()
    assert breakdown["week1"]["tracking"] == 5
    assert breakdown["combined"]["also_taken_by_book"] == 3


# -------------------------------------------------- locked files, sessions, costs

class _Locked:
    """os.replace / open that fail like a file another process holds."""

    def __init__(self, monkeypatch):
        import pipelines.rv180weeks.storage as storage
        self.on = True
        real = storage.os.replace

        def replace(source, target):
            if self.on:
                raise PermissionError(5, "Access is denied", str(target))
            return real(source, target)

        monkeypatch.setattr(storage.os, "replace", replace)
        monkeypatch.setattr(storage, "_QUICK_DELAY", 0)


def test_a_locked_state_file_never_raises_and_is_saved_once_it_is_free(tmp_path, settings, rates, ledger, monkeypatch):
    lock = _Locked(monkeypatch)
    book = PaperBook(settings, rates, 35, state_path=tmp_path / "s.json", events_path=tmp_path / "e.jsonl")
    assert enter(book, at(10, 0)) is not None
    book.mark_all(at(10, 1), {CALL: (200.0, at(10, 1)), PUT: (200.0, at(10, 1))}, updated_token=CALL)
    assert consider(ledger, 10, 0)
    now = datetime(2026, 12, 1, 10, 1)
    ledger.mark(now, {CALL: (200.0, at(10, 1)), PUT: (200.0, at(10, 1))}, at(10, 1))
    assert not (tmp_path / "s.json").exists() and not ledger.state_path.exists()
    lock.on = False
    book._state._next = ledger._state._next = 0
    book.flush()
    ledger.flush()
    assert len(json_load(tmp_path / "s.json")["open_positions"]) == 1
    assert len(json_load(ledger.state_path)["positions"]) == 1


def json_load(path):
    import json
    return json.loads(path.read_text(encoding="utf-8"))


def test_journal_lines_survive_a_locked_file(tmp_path, monkeypatch):
    import pathlib
    from pipelines.rv180weeks.storage import Journal

    journal = Journal(tmp_path / "j.jsonl", lambda v: v)
    real, on = pathlib.Path.open, [True]

    def opener(self, *args, **kwargs):
        if on[0] and self.name == "j.jsonl":
            raise PermissionError(13, "locked")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "open", opener)
    for n in range(3):
        journal.append({"n": n})
    on[0] = False
    assert journal.flush()
    import json
    assert [json.loads(line)["n"] for line in (tmp_path / "j.jsonl").read_text().splitlines()] == [0, 1, 2]


def test_ticks_do_not_rewrite_the_files_every_time(tmp_path, settings, rates, ledger, monkeypatch):
    import pipelines.rv180weeks.storage as storage
    book = PaperBook(settings, rates, 35, state_path=tmp_path / "s.json", events_path=tmp_path / "e.jsonl")
    enter(book, at(10, 0))
    consider(ledger, 10, 0)
    writes = []
    real = storage.os.replace
    monkeypatch.setattr(storage.os, "replace", lambda a, b: (writes.append(b), real(a, b))[1])
    # Hold the throttle open, so a slow machine cannot turn this into a timing test.
    book._state._next = ledger._state._next = float("inf")
    for second in range(300):
        stamp = at(10, 1, second % 60) + 60 * (second // 60)
        quotes = {CALL: (200.0, stamp), PUT: (200.0, stamp)}
        book.mark_all(stamp, quotes, updated_token=CALL)
        ledger.mark(NSE_EPOCH + timedelta(seconds=stamp), quotes, stamp, updated_token=CALL)
    assert writes == []
    assert book._state.dirty and ledger._state.dirty
    book._state.save()
    assert len(writes) == 1


def test_demo_flags_and_result_use_the_books_costs(tmp_path, settings, rates):
    book = PaperBook(settings, rates, 35, state_path=tmp_path / "s.json", events_path=tmp_path / "e.jsonl")
    ledger = DemoLedger(tmp_path / "d.json", book.quantity, horizon_minutes=180, pnl=book._pnl)
    position = enter(book, at(10, 0), premium=400.0)
    consider(ledger, 10, 0, premium=400.0)
    row = next(iter(ledger.positions.values()))
    assert row["pnl_inr"] == pytest.approx(position["pnl_inr"])
    # Gross P&L at exactly the target: the old flag fired here, the book did not.
    exit_premium = 400.0 - 10000.0 / book.quantity
    stamp = at(10, 30)
    quotes = {CALL: (exit_premium / 2, stamp), PUT: (exit_premium / 2, stamp)}
    ledger.mark(NSE_EPOCH + timedelta(seconds=stamp), quotes, stamp)
    assert book.mark(position["position_id"], stamp, exit_premium / 2, exit_premium / 2) is None
    assert row["target_hit"] is False
    assert row["pnl_inr"] == pytest.approx(position["pnl_inr"])
    # A small gross gain is a loss after costs, and is reported as one.
    stamp = at(13, 0)
    quotes = {CALL: (199.5, stamp), PUT: (199.5, stamp)}
    ledger.mark(NSE_EPOCH + timedelta(seconds=stamp), quotes, stamp)
    assert row["status"] == "NOT_CONVERGED" and row["horizon_pnl_inr"] < 0


def test_a_position_left_open_by_an_earlier_session_is_never_priced_next_morning(tmp_path, settings, rates):
    paths = dict(state_path=tmp_path / "s.json", events_path=tmp_path / "e.jsonl")
    crashed = PaperBook(settings, rates, 35, **paths)
    enter(crashed, at(10, 0))
    crashed.mark_all(at(10, 1), {CALL: (190.0, at(10, 1)), PUT: (190.0, at(10, 1))})
    crashed._state.save()

    same_day = PaperBook(settings, rates, 35, **paths)
    assert same_day.expire_previous_sessions(SESSION) == [] and len(same_day.positions) == 1

    book = PaperBook(settings, rates, 35, **paths)
    lost = book.expire_previous_sessions(SESSION + timedelta(days=1))
    assert [row["exit_reason"] for row in lost] == ["session_lost"]
    assert lost[0]["pnl_reliable"] is False and lost[0]["last_marked_pnl_inr"] > 0
    assert book.slots_available == 3 and book.snapshot()["realized_pnl_inr"] == 0.0
    assert book.week_breakdown()["combined"]["trades"] == 0
    assert book.snapshot()["lost_position_count"] == 1
    # And it stays lost after another restart.
    again = PaperBook(settings, rates, 35, **paths)
    assert len(again.closed) == 1 and again.positions == {}


def test_a_demo_row_left_tracking_by_an_earlier_session_is_unavailable(ledger):
    consider(ledger, 10, 0)
    assert ledger.expire_previous_sessions(SESSION) == 0
    assert ledger.expire_previous_sessions(SESSION + timedelta(days=1)) == 1
    assert next(iter(ledger.positions.values()))["status"] == "HORIZON_UNAVAILABLE"


def test_demo_rows_and_the_csv_carry_the_forecast_and_iv_that_decided_them(book, ledger):
    import csv as csv_module
    import io

    _take_signal(book, ledger, 10, 0, 50000.0)
    row = ledger.snapshot()["positions"][0]
    assert (row["entry_forecast"], row["entry_implied_volatility"]) == (0.14, 0.19)
    saved = list(csv_module.DictReader(io.StringIO(ledger.csv_bytes().decode("utf-8-sig"))))[0]
    assert (float(saved["entry_forecast"]), float(saved["entry_implied_volatility"])) == (0.14, 0.19)
