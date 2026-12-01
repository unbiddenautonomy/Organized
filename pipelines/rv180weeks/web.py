"""Dashboard routes for the week1/week2 180m RV pipeline, mounted at /rv180weeks.

The service's dashboard runs in the supervisor process while this pipeline's
adapter runs in its own worker process, so nothing here holds a live strategy
object: every value is read from the files the worker writes atomically. That
also means the page still answers when no session is running, which is what the
standby view is.

The day's week is resolved here directly from ``rv180_week_router``, so the page
switches between week 1, week 2 and "no model today" by the calendar even before
a worker has ever run.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from voltr.core.clock import MARKET_TIMEZONE
from voltr.core.io import read_json, read_jsonl

import rv180_week_router as router

from .demo import DemoLedger, rows_to_csv
from .pipeline import REQUIRED_SPOT_MINUTES, load_settings

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "dashboard" / "rv180weeks.html"

#: Set by ``attach`` when a single-process session runs the strategy in-process.
_ENGINE: Any | None = None


def attach(engine: Any) -> None:
    """Used only by an in-process session; the service worker needs no attach."""
    global _ENGINE
    _ENGINE = engine


def _paths() -> dict[str, Path]:
    settings = load_settings()
    paths = dict(settings.get("paths", {}))
    return {
        "state": ROOT / str(paths.get("state_file", "logs/paper_position_state.json")),
        "demo": ROOT / str(paths.get("demo_state_file", "logs/demo_positions.json")),
        "worker": ROOT / "logs" / "worker_status.json",
        "signals_template": ROOT / str(paths.get("signals_log", "logs/signals_{date}.jsonl")),
    }


def _latest_signals_file(template: Path) -> Path | None:
    """The newest per-session signal journal, if any exist."""
    pattern = template.name.replace("{date}", "*")
    candidates = sorted(template.parent.glob(pattern))
    return candidates[-1] if candidates else None


def signals(limit: int = 100) -> list[dict[str, Any]]:
    """The most recent evaluations, newest last."""
    if _ENGINE is not None:
        return _ENGINE.recent(limit)
    newest = _latest_signals_file(_paths()["signals_template"])
    if newest is None:
        return []
    return read_jsonl(newest)[-int(limit):]


def _selection(day: date) -> dict[str, Any]:
    """The day's week, session number and expiry, or why they are unavailable."""
    try:
        chosen = router.describe(day)
    except Exception as exc:
        return {"week": None, "session_number": None, "previous_monthly_expiry": None,
                "model_directory": None, "calendar_error": str(exc)}
    return {
        "week": chosen.week,
        "session_number": chosen.session_number,
        "previous_monthly_expiry": chosen.previous_monthly_expiry.isoformat(),
        "model_directory": router.WEEK_MODEL_DIRECTORIES.get(chosen.week or 0),
        "uses_established_pipeline": chosen.uses_established_pipeline,
    }


def _model_card(week: int | None) -> dict[str, Any]:
    """The frozen model's own identity, straight from its parameters.json."""
    if week is None:
        return {}
    directory = router.WEEK_MODEL_DIRECTORIES.get(week)
    if not directory:
        return {}
    document = read_json(router.ROOT / directory / "parameters.json", {}) or {}
    return {
        "directory": directory,
        "week": document.get("week"),
        "trading_sessions": document.get("trading_sessions"),
        "horizon_minutes": document.get("horizon_minutes"),
        "model_sha256": document.get("model_sha256"),
        "feature_order": document.get("feature_order"),
    }


def status() -> dict[str, Any]:
    """The whole page's payload, live from the worker's files or from standby."""
    if _ENGINE is not None:
        return _ENGINE.status()

    paths = _paths()
    today = datetime.now(MARKET_TIMEZONE).date()
    selection = _selection(today)
    journal = signals(1)
    latest: dict[str, Any] = dict(journal[-1]) if journal else {}
    book = read_json(paths["state"], {}) or {}
    demo = read_json(paths["demo"], {}) or {}
    worker = read_json(paths["worker"], {}) or {}
    settings = load_settings()
    entry = dict(settings.get("entry", {}))
    rules = dict(settings.get("book", {}))

    demo_rows = demo.get("positions") if isinstance(demo.get("positions"), list) else []
    # Read the saved rows back through the ledger so standby reports the same
    # per-week breakdown the live worker publishes, rather than blank cells.
    demo_breakdown = DemoLedger(paths["demo"], quantity=0).week_breakdown()
    payload: dict[str, Any] = {
        **latest,
        "state": latest.get("state") or ("DEGRADED" if worker.get("error") else "WAITING"),
        "reason": latest.get("reason") or "no_saved_evaluation_for_today",
        "mode": "standby_dashboard",
        "session_date": today.isoformat(),
        **selection,
        "model_card": _model_card(selection.get("week")),
        "paper_trading": book or {"status": "FLAT", "open_positions": [], "closed_positions": []},
        "demo_positions": {
            "positions": demo_rows,
            "count": len(demo_rows),
            "tracking": sum(row.get("status") == "TRACKING" for row in demo_rows),
            "converged": sum(row.get("status") == "CONVERGED" for row in demo_rows),
            "week_breakdown": demo_breakdown,
            "enabled": bool(dict(settings.get("demo", {})).get("enabled", True)),
            "horizon_minutes": int(dict(settings.get("demo", {})).get("horizon_minutes", 180)),
        },
        "entry_rules": {
            "condition": "vega-weighted ATM IV > 180m RV forecast + gap",
            "iv_gap_decimal": float(entry.get("iv_gap_decimal", 0.02)),
            "earliest_time": entry.get("earliest_time", "09:46"),
            "latest_time": entry.get("latest_time", "12:15"),
            **rules,
        },
        "worker": worker,
        "runtime": {
            **dict(latest.get("runtime", {})),
            "paper_only": True,
            "required_spot_minutes": REQUIRED_SPOT_MINUTES,
            "server_time": datetime.now(MARKET_TIMEZONE).isoformat(sep=" "),
        },
    }
    if selection.get("calendar_error"):
        payload["error"] = f"calendar_unavailable: {selection['calendar_error']}"
        payload["state"] = "DEGRADED"
    return payload


def demo_csv() -> bytes:
    """The demo ledger as CSV, built from the saved rows."""
    return rows_to_csv(status()["demo_positions"]["positions"])


def handle_get(handler: Any, parsed: Any) -> None:
    """Serve the page and its JSON, using the dashboard handler's own helpers."""
    query = parse_qs(parsed.query)
    if parsed.path in ("/rv180weeks", "/rv180weeks/"):
        handler._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        return
    suffix = parsed.path.removeprefix("/rv180weeks/api/")
    if suffix == "status":
        handler._json(status())
        return
    if suffix == "signals":
        try:
            limit = min(500, max(1, int(query.get("limit", ["200"])[0])))
        except ValueError:
            limit = 200
        handler._json(signals(limit))
        return
    if suffix == "demo-positions.csv":
        filename = f"rv180weeks_demo_{datetime.now(MARKET_TIMEZONE):%Y-%m-%d}.csv"
        handler._send(demo_csv(), "text/csv; charset=utf-8", filename=filename)
        return
    if suffix == "model-card":
        handler._json(_model_card(_selection(datetime.now(MARKET_TIMEZONE).date()).get("week")))
        return
    handler.send_error(404)


def handle_post(handler: Any, parsed: Any) -> None:
    """No writable controls: the page is read-only."""
    handler.send_error(405)
