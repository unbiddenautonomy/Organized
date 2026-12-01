from datetime import date
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PARAMETERS = json.loads(Path(__file__).with_name("parameters.json").read_text(encoding="utf-8"))
WEEK = int(PARAMETERS["week"])
#: The trading sessions after the previous monthly expiry that this model was fitted on.
TRADING_SESSIONS = tuple(int(value) for value in PARAMETERS["trading_sessions"])


def load_model():
    return joblib.load(Path(__file__).with_name("model.joblib"))


def predict_rv(pipeline, spot, t, expiry, session=None):
    """Use an IST-indexed minute spot series, IST signal timestamp and expiry date.

    ``session`` is the 1-based trading-session number after the previous monthly
    expiry. When given it must be one of this model's own ``TRADING_SESSIONS``;
    rv180_week_router passes it so a session can only ever reach its own model.
    """
    if session is not None and int(session) not in TRADING_SESSIONS:
        raise ValueError(
            f"session {int(session)} is outside the week-{WEEK} model's fitted sessions "
            f"{TRADING_SESSIONS}"
        )
    minute_grid = pd.date_range(end=t, periods=31, freq="min")
    window = spot.reindex(minute_grid).to_numpy(dtype=float)
    if (minute_grid[0].date() != t.date() or minute_grid[0].hour * 60 + minute_grid[0].minute < 555
            or t.hour * 60 + t.minute > 930 or expiry < t.date()
            or not np.isfinite(window).all() or (window <= 0).any()):
        raise ValueError("Incomplete or invalid session window")
    returns = np.diff(np.log(window))
    row = {f"rv{n}": np.sqrt(252 * 375 * np.mean(returns[-n:] ** 2)) for n in (5, 15, 30)}
    row["dte"] = (expiry - t.date()).days
    row["timebin"] = (t.hour * 60 + t.minute - 555) // 15
    X = pd.DataFrame([row], columns=["rv5", "rv15", "rv30", "dte", "timebin"])
    forecast = max(0.0, float(pipeline.predict(X)[0]))
    return forecast


if __name__ == "__main__":
    t = pd.Timestamp("2024-05-31 10:00:59", tz="Asia/Kolkata")
    expiry = date(2024, 6, 26)
    minute_grid = pd.date_range(end=t, periods=31, freq="min")
    spot = pd.Series(48500 * np.exp(0.0005 * np.sin(np.arange(31))), index=minute_grid)
    print(f"{predict_rv(load_model(), spot, t, expiry):.6f}")
