"""Pick the week-1 or week-2 BANKNIFTY 180-minute RV model for one trading session.

Both ``week1_hgb_180m_inference`` and ``week2_hgb_180m_inference`` hold a frozen
model fitted on a single band of trading sessions within a monthly expiry cycle.
This module decides which band a date falls in, loads **only** that model, and
forwards to its own ``predict_rv``.

Cycle definition
----------------
The BANKNIFTY monthly expiry is the **last Tuesday of the calendar month**. When
that Tuesday is not a trading session it rolls **back** to the previous trading
session, so a holiday on the last Tuesday makes the preceding Monday the expiry.

Session 1 is the first trading session **strictly after** the previous monthly
expiry. Sessions 1-5 use the week-1 model, sessions 6-10 the week-2 model. From
session 11 to the expiry day inclusive neither model applies: ``select_week``
returns ``None`` and the caller runs the established pipeline instead.

Trading sessions are Monday to Friday minus the NSE closures listed in
``config/nse_trading_holidays.json``, plus any exchange-declared special session
listed there. A date whose year is absent from that file raises rather than being
assumed open.
"""

from __future__ import annotations

import calendar as _calendar
from dataclasses import dataclass
from datetime import date, timedelta
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parent
HOLIDAY_FILE = ROOT / "config" / "nse_trading_holidays.json"

MONTHLY_EXPIRY_WEEKDAY = _calendar.TUESDAY
WEEK_MODEL_DIRECTORIES = {1: "week1_hgb_180m_inference", 2: "week2_hgb_180m_inference"}
# Session bands are read back from each folder's parameters.json and checked
# against this map, so a repackaged model cannot silently change its band.
WEEK_SESSIONS = {1: range(1, 6), 2: range(6, 11)}
#: Sessions from here on belong to the established pipeline, not to these models.
FIRST_UNMODELLED_SESSION = 11


class CalendarUnavailable(LookupError):
    """The holiday calendar has no entry for the requested year."""


@dataclass(frozen=True, slots=True)
class TradingCalendar:
    """NSE closures and special sessions, by calendar year."""

    holidays: dict[int, frozenset[date]]
    special_sessions: dict[int, frozenset[date]]
    source: str = ""

    def covers(self, year: int) -> bool:
        return year in self.holidays

    def _require(self, year: int) -> None:
        if year not in self.holidays:
            known = ", ".join(str(value) for value in sorted(self.holidays)) or "none"
            raise CalendarUnavailable(
                f"no NSE trading-holiday list for {year} in {HOLIDAY_FILE} (known years: {known}); "
                "add the year from the exchange circular before running"
            )

    def is_trading_session(self, day: date) -> bool:
        """True when the exchange traded on ``day``."""
        self._require(day.year)
        if day in self.special_sessions.get(day.year, frozenset()):
            return True
        if day.weekday() >= _calendar.SATURDAY:
            return False
        return day not in self.holidays[day.year]

    def previous_trading_session(self, day: date) -> date:
        """The latest trading session on or before ``day``."""
        cursor = day
        for _ in range(30):
            if self.is_trading_session(cursor):
                return cursor
            cursor -= timedelta(days=1)
        raise RuntimeError(f"no trading session found in the 30 days ending {day}")


def _parse_dates(section: Any, label: str) -> dict[int, frozenset[date]]:
    parsed: dict[int, frozenset[date]] = {}
    for year, entries in dict(section or {}).items():
        days: set[date] = set()
        for entry in entries:
            text = entry[0] if isinstance(entry, (list, tuple)) else entry
            day = date.fromisoformat(str(text))
            if day.year != int(year):
                raise ValueError(f"{label} entry {day} is filed under year {year}")
            days.add(day)
        parsed[int(year)] = frozenset(days)
    return parsed


def load_calendar(path: Path | str | None = None) -> TradingCalendar:
    """Read the trading calendar from ``config/nse_trading_holidays.json``."""
    source_path = Path(path) if path is not None else HOLIDAY_FILE
    document = json.loads(source_path.read_text(encoding="utf-8"))
    holidays = _parse_dates(document.get("trading_holidays"), "trading_holidays")
    if not holidays:
        raise ValueError(f"{source_path} lists no trading holidays")
    # A special session deliberately reopens a date that is otherwise closed;
    # ``is_trading_session`` checks it before the weekend and holiday rules.
    special = _parse_dates(document.get("special_sessions"), "special_sessions")
    return TradingCalendar(holidays, special, str(document.get("source", "")))


_CALENDAR: TradingCalendar | None = None


def default_calendar() -> TradingCalendar:
    """The process-wide calendar, read once."""
    global _CALENDAR
    if _CALENDAR is None:
        _CALENDAR = load_calendar()
    return _CALENDAR


def monthly_expiry(year: int, month: int, calendar: TradingCalendar | None = None) -> date:
    """The BANKNIFTY monthly expiry: last Tuesday of the month, rolled back over closures."""
    calendar = calendar or default_calendar()
    last_day = _calendar.monthrange(year, month)[1]
    cursor = date(year, month, last_day)
    cursor -= timedelta(days=(cursor.weekday() - MONTHLY_EXPIRY_WEEKDAY) % 7)
    return calendar.previous_trading_session(cursor)


def previous_monthly_expiry(day: date, calendar: TradingCalendar | None = None) -> date:
    """The latest monthly expiry strictly before ``day``.

    On an expiry day itself this returns the *previous* month's expiry, so the
    expiry session is counted as the last session of the cycle it closes.
    """
    calendar = calendar or default_calendar()
    year, month = day.year, day.month
    for _ in range(3):
        expiry = monthly_expiry(year, month, calendar)
        if expiry < day:
            return expiry
        year, month = (year - 1, 12) if month == 1 else (year, month - 1)
    raise RuntimeError(f"could not locate a monthly expiry before {day}")


def session_number(day: date, calendar: TradingCalendar | None = None) -> int:
    """1-based count of trading sessions strictly after the previous monthly expiry."""
    calendar = calendar or default_calendar()
    if not calendar.is_trading_session(day):
        raise ValueError(f"{day} is not an NSE trading session")
    expiry = previous_monthly_expiry(day, calendar)
    count = 0
    cursor = expiry + timedelta(days=1)
    while cursor <= day:
        if calendar.is_trading_session(cursor):
            count += 1
        cursor += timedelta(days=1)
    return count


def week_for_session(session: int) -> int | None:
    """1, 2, or ``None`` for a session the two models were not fitted on."""
    return next((week for week, band in WEEK_SESSIONS.items() if session in band), None)


def select_week(day: date, calendar: TradingCalendar | None = None) -> int | None:
    """1, 2, or ``None`` when ``day`` falls outside the two modelled session bands."""
    return week_for_session(session_number(day, calendar))


@dataclass(frozen=True, slots=True)
class WeekSelection:
    """The model chosen for one session, with the arithmetic that chose it."""

    session_date: date
    previous_monthly_expiry: date
    session_number: int
    week: int | None

    @property
    def uses_established_pipeline(self) -> bool:
        return self.week is None

    def as_dict(self) -> dict[str, Any]:
        return {
            "session_date": self.session_date.isoformat(),
            "previous_monthly_expiry": self.previous_monthly_expiry.isoformat(),
            "session_number": self.session_number,
            "week": self.week,
            "model_directory": WEEK_MODEL_DIRECTORIES.get(self.week or 0),
            "uses_established_pipeline": self.uses_established_pipeline,
        }


def describe(day: date, calendar: TradingCalendar | None = None) -> WeekSelection:
    """Resolve ``day`` to a week model without loading it."""
    calendar = calendar or default_calendar()
    expiry = previous_monthly_expiry(day, calendar)
    session = session_number(day, calendar)
    return WeekSelection(day, expiry, session, week_for_session(session))


_MODULES: dict[int, ModuleType] = {}
_MODELS: dict[int, Any] = {}


def week_module(week: int) -> ModuleType:
    """Import one week folder's ``inference.py`` by path, caching it."""
    if week in _MODULES:
        return _MODULES[week]
    try:
        directory = WEEK_MODEL_DIRECTORIES[week]
    except KeyError:
        raise ValueError(f"no model folder for week {week}") from None
    path = ROOT / directory / "inference.py"
    if not path.is_file():
        raise FileNotFoundError(f"missing week-{week} inference helper: {path}")
    name = f"_rv180_week{week}_inference"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    declared = getattr(module, "TRADING_SESSIONS", None)
    if declared is not None and set(declared) != set(WEEK_SESSIONS[week]):
        raise RuntimeError(
            f"week-{week} parameters.json declares sessions {sorted(declared)}, "
            f"but this router routes {sorted(WEEK_SESSIONS[week])} to it"
        )
    _MODULES[week] = module
    return module


def load_model(day: date | None = None, calendar: TradingCalendar | None = None) -> tuple[WeekSelection, Any]:
    """Load the one model that applies to ``day``.

    Returns the selection and the fitted pipeline. When the session falls outside
    both bands the pipeline is ``None`` and the caller runs its own pipeline; no
    week model is loaded in that case.
    """
    selection = describe(day or date.today(), calendar)
    if selection.week is None:
        return selection, None
    if selection.week not in _MODELS:
        _MODELS[selection.week] = week_module(selection.week).load_model()
    return selection, _MODELS[selection.week]


def predict_rv(spot, t, expiry, calendar: TradingCalendar | None = None) -> tuple[WeekSelection, float | None]:
    """Forecast 180-minute annualized RV with the model that owns ``t``'s session.

    ``spot`` is an Asia/Kolkata minute-indexed series, ``t`` the local signal
    timestamp and ``expiry`` the listed monthly expiry date, exactly as each
    folder's own ``predict_rv`` expects. The forecast is ``None`` when the session
    belongs to the established pipeline.
    """
    selection, pipeline = load_model(t.date(), calendar)
    if pipeline is None:
        return selection, None
    forecast = week_module(selection.week).predict_rv(
        pipeline, spot, t, expiry, session=selection.session_number
    )
    return selection, float(forecast)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, default=date.today(),
                        help="session date to resolve (default: today)")
    parser.add_argument("--holidays", type=Path, default=None, help="override the calendar file")
    arguments = parser.parse_args(argv)
    calendar = load_calendar(arguments.holidays) if arguments.holidays else default_calendar()
    print(json.dumps(describe(arguments.date, calendar).as_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
