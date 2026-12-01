"""Own interpreter, feed-fault entry block, and a real worker in the pinned environment."""

from collections import defaultdict
from datetime import date, datetime
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from voltr.core.clock import NSE_EPOCH
from voltr.core.io import atomic_write_json, read_json
from voltr.instruments.testing import contract_gzip
from voltr.service import registry
from voltr.service.fanout import Fanout, FeedChannel

REPO = Path(__file__).resolve().parents[1]
SERVICE = json.loads((REPO / "config" / "service.json").read_text(encoding="utf-8"))
ENTRY = SERVICE["pipelines"]["rv180weeks"]


# ------------------------------------------------------------- own interpreter

def test_only_rv180weeks_names_its_own_interpreter():
    assert [n for n, e in SERVICE["pipelines"].items() if "python" in e] == ["rv180weeks"]
    assert registry.worker_python({"adapter": "x:Y"}) is None


def test_a_missing_interpreter_raises_and_never_falls_back():
    with pytest.raises(FileNotFoundError, match="interpreter not found"):
        registry.worker_python({"python": "runtime/venvs/does_not_exist/python.exe"})


@pytest.mark.skipif(os.name != "nt", reason="Windows venv launcher")
def test_the_base_interpreter_is_started_directly(tmp_path):
    venv, base = tmp_path / "venv", tmp_path / "base"
    for folder in (venv / "Scripts", base):
        folder.mkdir(parents=True)
        (folder / "python.exe").write_bytes(b"")
    (venv / "pyvenv.cfg").write_text(f"home = {base}\nversion = 3.12\n", encoding="utf-8")
    entry = {"python": str(venv / "Scripts" / "python.exe")}
    executable, env = registry.worker_python(entry)
    assert Path(executable) == base / "python.exe"
    assert env == {"__PYVENV_LAUNCHER__": entry["python"]}


# ------------------------------------------------------------------ feed fault

DAY = date(2026, 12, 1)
BASE = int((datetime(2026, 12, 1, 9, 15) - NSE_EPOCH).total_seconds() // 60)


class Forecaster:
    def predict(self, frame):
        return [0.09]


def make_stream(tmp_path, monkeypatch):
    from pipelines.rv180weeks import pipeline as module
    monkeypatch.setattr(
        module.router, "week_module",
        lambda week: SimpleNamespace(predict_rv=lambda *a, **k: 0.09),
    )
    settings = module.load_settings()
    settings["paths"] = {k: str(tmp_path / f"{k}.json")
                         for k in ("state_file", "events_log", "demo_state_file")}
    settings["paths"]["signals_log"] = str(tmp_path / "signals_{date}.jsonl")
    contracts = {}
    for i in range(7):
        for j, side in enumerate(("CE", "PE")):
            token = 1000 + 10 * i + j
            contracts[token] = SimpleNamespace(token=token, strike_price=49700.0 + 100 * i,
                                               option_type=side)
    config = dict(contract_asof_date=DAY.isoformat(), price_divisor=100,
                  stt_sell_premium_rate=0.0015, nse_options_transaction_rate=0.00035,
                  sebi_turnover_rate=1e-6, stamp_buy_premium_rate=3e-5, gst_rate=0.18)
    stream = module.Rv180FeatureStream(
        config, contracts, 30, date(2026, 12, 29), 9,
        defaultdict(lambda: lambda *a, **k: None), settings=settings, forecaster=Forecaster())
    stream._build_current_row = lambda *a: {
        "entry_atm_iv_vega_weighted": 0.30, "entry_strike": 50000.0, "quality_entry_ok": True}
    for minute in range(BASE, BASE + 120):
        stream.spot_bars[minute] = SimpleNamespace(
            close=50000 * math.exp(0.0005 * math.sin(minute)), open=50000.0)
        stream.future_bars[minute] = SimpleNamespace(close=50000.0, open=50000.0)
        for pair in stream.pairs.values():
            for token in pair.values():
                stream.option_bars.setdefault(token, {})[minute] = SimpleNamespace(close=300.0, open=300.0)
    return stream


def finalize(stream, minute):
    stream.latest_exchange_second = minute * 60 + 59
    for pair in stream.pairs.values():
        for token in pair.values():
            stream.latest_option_ticks[token] = (300.0, minute * 60 + 58)
    stream._finalize_minute(minute)
    return stream.latest_event


@pytest.mark.parametrize("fault", [
    "FEED_GAP_NEW_ENTRIES_DISABLED", "REPLAYING_FEED_NEW_ENTRIES_DISABLED",
    "RESTART_AFTER_FEED_INTERRUPTION", "PIPELINE_ERROR:ValueError"])
def test_no_book_or_demo_entry_during_a_fault_and_entries_resume_after(tmp_path, monkeypatch, fault):
    stream = make_stream(tmp_path, monkeypatch)
    stream.fault_reason = fault
    event = finalize(stream, BASE + 45)
    assert event["condition"]["reason"] == "feed_fault_active"
    assert event["condition"]["feed_fault"] == fault
    # The inputs are still reported, so the dashboard shows what was missed.
    assert event["condition"]["measured_gap"] > 0.02
    assert stream.book.slots_available == stream.book.slots
    assert stream.demo.snapshot()["positions"] == []

    stream.fault_reason = None
    event = finalize(stream, BASE + 46)
    assert event["condition"]["reason"] == "entered"
    assert stream.book.slots_available == stream.book.slots - 1
    assert len(stream.demo.snapshot()["positions"]) == 1


def test_a_gap_recovers_only_after_a_full_clean_spot_window(tmp_path, monkeypatch):
    stream = make_stream(tmp_path, monkeypatch)
    stream.latest_spot_minute = stream.latest_future_minute = BASE + 20
    assert not stream.feed_gap_recovered()
    stream.note_feed_gap()
    stream.last_finalized_minute = BASE + 50            # 30 minutes after: one too few
    assert not stream.feed_gap_recovered()
    stream.last_finalized_minute = BASE + 51
    assert stream.feed_gap_recovered()
    del stream.spot_bars[BASE + 40]
    assert not stream.feed_gap_recovered()


def test_startup_drops_an_earlier_sessions_position_and_keeps_todays(tmp_path, monkeypatch):
    stream = make_stream(tmp_path, monkeypatch)
    finalize(stream, BASE + 45)
    finalize(stream, BASE + 51)
    assert len(stream.book.positions) == 2
    stream.close()

    restarted = make_stream(tmp_path, monkeypatch)                 # same day
    assert len(restarted.book.positions) == 2
    for row in restarted.book.positions.values():                  # as if from yesterday
        row["entry_datetime"] = row["entry_datetime"].replace("2026-12-01", "2026-11-30")
    for row in restarted.demo.positions.values():
        row["entry_time"] = row["entry_time"].replace("2026-12-01", "2026-11-30")
        row["status"] = "TRACKING"
    restarted.book._state.save()
    restarted.demo._save(now=True)

    next_day = make_stream(tmp_path, monkeypatch)
    assert next_day.book.positions == {}
    assert {row["exit_reason"] for row in next_day.book.closed} == {"session_lost"}
    assert {row["status"] for row in next_day.demo.positions.values()} == {"HORIZON_UNAVAILABLE"}


# ------------------------------------------------- the real worker and models

MODELS = [REPO / f"week{w}_hgb_180m_inference" / "model.joblib" for w in (1, 2)]

BOOTSTRAP = """
import sys
sys.path.insert(0, {repo!r})
from pathlib import Path
import sklearn
import pipelines.rv180weeks.pipeline as module
module.ROOT = Path({out!r})
_load = module.load_settings
module.load_settings = lambda path=None: _load(Path({repo!r}) / "pipelines/rv180weeks/config.yaml")
(Path({out!r}) / "sklearn.txt").write_text(sklearn.__version__)
from voltr.service import worker
from voltr.core.io import file_lock
worker.single_writer = lambda path: file_lock(Path({out!r}) / "worker.lock")
worker.main()
"""


@pytest.mark.skipif(not (REPO / ENTRY["python"]).is_file() or not all(m.is_file() for m in MODELS),
                    reason="needs the rv180weeks environment and both model files")
@pytest.mark.parametrize("session, model", [
    ("2026-12-01", "week1_hgb_180m_inference"),
    ("2026-12-02", "week2_hgb_180m_inference"),
    ("2026-12-09", None)])
def test_the_real_worker_runs_in_the_pinned_environment(tmp_path, session, model):
    rows = list(csv.reader(io.StringIO(gzip.decompress(contract_gzip()).decode("utf-8"))))
    for i, strike in enumerate((49800, 49900, 50100, 50200)):
        for side in ("CE", "PE"):
            rows.append([400 + i * 2 + (side == "PE"), 26009, "OPTIDX", "BANKNIFTY",
                         "2026-10-29", strike * 100, side, 30, "N"])
    rows = [[str(v).replace("2026-10-29", "2026-12-29") for v in row] for row in rows]
    data = io.StringIO()
    csv.writer(data, lineterminator="\n").writerows(rows)
    contracts = tmp_path / "contracts.csv.gz"
    contracts.write_bytes(gzip.compress(data.getvalue().encode("utf-8")))
    bootstrap = tmp_path / "isolated.py"
    bootstrap.write_text(BOOTSTRAP.format(repo=str(REPO), out=str(tmp_path)), encoding="utf-8")
    context, status = tmp_path / "context.json", tmp_path / "status.json"
    atomic_write_json(context, dict(
        config_path=str(REPO / "config" / "live_config.json"), contract_file=str(contracts),
        session_date=session, session_id="isolated-rv180weeks", fixture_only=True))
    executable, env = registry.worker_python(ENTRY)
    channel = FeedChannel("rv180weeks", [executable, "-u", str(bootstrap), "--context", str(context),
                                         "--name", "rv180weeks", "--status", str(status)],
                          REPO, tmp_path / "worker.log", extra_env=env)
    fanout = Fanout()
    fanout.channels = {"rv180weeks": channel}
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and read_json(status, {}).get("state") not in ("READY", "RUNNING"):
            assert channel.process.poll() is None, (tmp_path / "worker.log").read_text()[-3000:]
            time.sleep(0.2)
        for _ in range(50):
            fanout.publish(b"F", b"\0\0\0\0")   # valid empty packets; no fabricated prices
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and read_json(status, {}).get("processed") != 50:
            time.sleep(0.2)
        value = read_json(status, {})
        assert value.get("processed") == 50, (tmp_path / "worker.log").read_text()[-3000:]
        # The supervisor only subscribes a worker whose reported pid is the one it started.
        assert value["pid"] == channel.process.pid
        assert (tmp_path / "sklearn.txt").read_text() == "1.5.1"
        assert value["dashboard"].get("error") is None
        assert value["dashboard"]["runtime"]["model_directory"] == model
    finally:
        channel.close()
