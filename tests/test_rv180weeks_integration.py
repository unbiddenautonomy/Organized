"""The established pipeline must be unaffected by the rv180weeks addition."""

from datetime import date, datetime, timedelta

import pytest

EXPIRY = date(2026, 12, 29)
CALL, PUT = 101, 202


def test_ivrv_demo_ledger_behaviour_is_untouched(tmp_path):
    """The parent class must still refuse a taken signal and use a 2-hour horizon."""
    from pipelines.ivrv.demo_positions import DemoPositionLedger

    parent = DemoPositionLedger(tmp_path / "ivrv_demo.json", 35)
    stamp = datetime(2026, 12, 1, 10, 0)
    shared = dict(signal_time=stamp, entry_time=stamp, expiry=EXPIRY.isoformat(),
                  strike=50000.0, threshold=0.7, call_token=CALL, put_token=PUT,
                  call_price=200.0, put_price=200.0, target=1500.0, stop=-750.0)
    # Still refuses a signal the paper book took, and one below the threshold.
    assert parent.consider(probability=0.9, paper_entered=True,
                           paper_skip_reason="", **shared) is False
    assert parent.consider(probability=0.5, paper_entered=False,
                           paper_skip_reason="low", **shared) is False
    assert parent.consider(probability=0.9, paper_entered=False,
                           paper_skip_reason="capacity", **shared) is True
    row = parent.snapshot()["positions"][0]
    assert datetime.fromisoformat(row["horizon_time"]) == stamp + timedelta(hours=2)


def test_a_broken_new_pipeline_cannot_take_the_established_page_down(monkeypatch):
    """The dashboard must still build when the new extension raises on load."""
    import pipelines.ivrv.dashboard as dashboard
    import pipelines.ivrv.extensions as extensions

    def explode():
        raise RuntimeError("deliberate rv180weeks import failure")

    monkeypatch.setattr(extensions, "rv180weeks_module", explode)
    server = dashboard.DashboardServer("127.0.0.1", 0, dashboard_html(), _StubEngine())
    try:
        assert server.server is not None
    finally:
        server.server.server_close()


def dashboard_html():
    from pipelines.ivrv import paths
    return paths.DASHBOARD_HTML


class _StubEngine:
    def status(self):
        return {"state": "WAITING"}

    def recent(self, limit):
        return []


