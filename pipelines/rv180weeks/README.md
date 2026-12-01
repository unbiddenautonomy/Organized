# rv180weeks: Week 1 / Week 2 BANKNIFTY 180-minute RV paper trading

An independent paper strategy on the two frozen histogram-gradient-boosting
models in `week1_hgb_180m_inference/` and `week2_hgb_180m_inference/` at the
repository root. It is a worker of the daily service and has its own dashboard
at **`/rv180weeks`** on the existing dashboard port.

The established IV/RV trader is untouched: its models, routing, paper positions,
configuration and logs are unchanged, and the only edits outside this folder are
two additive routing hunks (`pipelines/ivrv/extensions.py`,
`pipelines/ivrv/dashboard.py`) and one entry in `config/service.json`.

| File | Holds |
|---|---|
| `pipeline.py` | `Rv180WeeksAdapter` (the service adapter) and `Rv180FeatureStream` |
| `strategy.py` | `evaluate_entry` — the condition, its output and its reason |
| `book.py` | the paper book: slots, spacing, cooldown, exits |
| `demo.py` | the observation ledger: every signal, held to its horizon |
| `costs.py` | this book's cost formula |
| `web.py` | the `/rv180weeks` routes |
| `config.yaml` | every trading rule |
| `dashboard/rv180weeks.html` | the dashboard |
| `logs/` | state, ledgers and per-session signal journals (ignored) |

## Which model trades today

`rv180_week_router.py` resolves the date. The BANKNIFTY monthly expiry is the
**last Tuesday of the month**, rolled back to the previous trading session when
that Tuesday is a closure. Session 1 is the first trading session strictly after
the previous monthly expiry.

| Sessions | Model |
|---|---|
| 1–5 | `week1_hgb_180m_inference` |
| 6–10 | `week2_hgb_180m_inference` |
| 11 to the expiry | neither — the established pipeline runs instead; this book takes no new entries |

Trading days come from `config/nse_trading_holidays.json`. A date whose year is
absent from that file raises rather than being assumed open, so **the next
calendar year must be added before its first session**.

## Entry condition

The model cards' own rule, evaluated once per completed minute:

```
vega-weighted ATM IV (decimal)  >  180-minute RV forecast + 0.02
```

IV is `entry_atm_iv_vega_weighted` from the shared five-strike ATM feature
stream. The forecast needs **31 consecutive one-minute spot points** ending at
the signal minute; a gap invalidates the window until it refills. On a pass the
book opens a short straddle on the ATM strike.

The dashboard shows this as one panel — the condition, its PASS/FAIL output, the
decision, and one machine-readable reason — in place of the established page's
sixteen model-output values.

## Trading rules

Every value below lives in `config.yaml`.

| Rule | Value |
|---|---|
| Slots (concurrent positions) | 3 |
| Size per slot | 5 lots × the contract master's lot size, per leg |
| Horizon | 180 minutes from **each position's own** entry |
| Profit target / stop | +₹10,000 / −₹10,000, **net of modelled costs** |
| Gap between entries | 5 minutes |
| Cooldown after a stop | 120 minutes, book-wide |
| Square-off | 15:15 |
| Entry window | 09:46 – 12:15 |

Exit priority is square-off, then target, then stop, then horizon. A position
opened after a cooldown gets a full fresh 180 minutes.

## The two ledgers

The **paper book** is what the slots, spacing and cooldown allowed. The **demo
ledger** records *every* minute the condition passes, including the minutes the
book also took, and each row runs to its full 180-minute horizon: a target or
stop is flagged but never closes a demo row. The difference between the two is
the cost of the book's constraints, and both are on the page with a per-week
breakdown.

## Running it

The pipeline is registered in `config/service.json` but **not yet in
`enabled_pipelines`**, so the dashboard route is live while the worker does not
run. To trade it in the next daily session, add it:

```json
"enabled_pipelines": ["ivrv", "rv180weeks"]
```

Then open `http://127.0.0.1:8790/rv180weeks` and check `/pipelines` for worker
readiness.

```powershell
python -m pytest pipelines/rv180weeks -q
```

## Stated assumptions

1. The target and stop are measured **per position, after modelled costs**
   (`pnl_includes_costs: true`). Set it to `false` for gross.
2. The post-stop cooldown is **book-wide**, not per slot, and does not apply to
   the demo ledger.
3. The entry window's lower bound is the first minute that can hold 31
   consecutive spot points from the 09:15 open; the upper bound is the latest
   entry whose 180-minute horizon completes before the square-off.
4. One book; every position records its week and session number.
5. The two model folders stay at the repository root and are reached through the
   router, rather than being copied under `models/` as step 4 of
   `docs/ADDING_A_PIPELINE.md` suggests. They are the frozen artifacts as
   delivered, and `model.joblib` is gitignored.

## Environment

`week{1,2}_hgb_180m_inference/model.joblib` were frozen under scikit-learn 1.5.1
and cannot be loaded by the service's own 1.9, so this pipeline's worker runs in
its own environment, named by `"python"` in `config/service.json`. Build it once
on every machine, from the repository root:

```powershell
uv venv runtime/venvs/rv180weeks --python 3.12
uv pip install --python runtime/venvs/rv180weeks/Scripts/python.exe -r week1_hgb_180m_inference/requirements.txt PyYAML pytest
```

Do not install these pins into the service's own environment: its other models
need scikit-learn 1.9. `setup/setup.ps1` does not build this environment.

## Feed faults

While the service reports a feed fault, neither the book nor the demo ledger
opens a position (`feed_fault_active`); open positions keep being marked and
exited. A feed gap clears once 31 spot minutes have been rebuilt after it.

## Files and sessions

`storage.py` writes the state files, at most once a second on marks and at once on
an entry or exit. A file the dashboard or a virus scanner holds open is retried,
never raised into the feed loop. Demo P&L, target and stop flags use the book's own
formula, so they are after costs too. A position an earlier session left open is
closed as `session_lost` at no price and left out of realized P&L; a demo row it
left tracking becomes `HORIZON_UNAVAILABLE`.
