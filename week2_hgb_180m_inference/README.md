# Week 2 BANKNIFTY model card · 180-minute realized volatility

Use this frozen histogram gradient boosting regressor on **NSE trading sessions 6–10 strictly after the previous BANKNIFTY monthly expiry**. Count actual trading sessions, including exchange-declared special sessions. Use the nearest unexpired monthly contract’s listed expiry for DTE. The model produces one annualized RV forecast per eligible minute. A return value of `0.18` means **18% annualized volatility** over the coming 180 minutes of spot returns.

[Fitted pipeline](model.joblib) ? [Inference helper](inference.py) ? [Fitted parameters](parameters.json)

## Input contract

Use a pandas DataFrame with these five named columns in this order. Pass unscaled, finite numeric values. The saved pipeline applies its fitted standard scaler to the first four columns and one-hot encodes the fifth.

| Column | Unit/type | Construction at signal time t |
|---|---|---|
| `rv5` | Decimal annualized volatility, float | Last 5 consecutive one-minute spot log returns, ending at t |
| `rv15` | Decimal annualized volatility, float | Last 15 such returns |
| `rv30` | Decimal annualized volatility, float | Last 30 such returns |
| `dte` | Whole calendar days, integer | Listed monthly expiry date minus local signal date |
| `timebin` | Zero-based integer | Floor of (local minutes since midnight − 555) / 15. At 10:00 IST the value is 3. |

**Building one row from market data.** Use BANKNIFTY index spot in exchange-local time (Asia/Kolkata). The historical pipeline considers bars in the 09:15 through 15:30 local clock minutes. For each timestamp, take the median of the finite, positive spot observations across that timestamp’s strike rows. Preserve the feed’s minute labels and use only quotes available at decision time. Reset at each session. Require 31 consecutive spot timestamps one minute apart through t. A gap invalidates the window until it fills again.

For window length n, compute `r[i] = ln(spot[i] / spot[i-1])` and `rv_n = sqrt(252 × 375 × mean(r[i]²))` over those n returns. Use decimal log returns directly. Training labels use the same formula over the **next** 180 returns, beginning with t to t+1. Future returns are used only to score a forecast.

## Runnable inference example

After extracting this ZIP, use Python 3.12.2 and run the following commands in the extracted folder.

```sh
python -m pip install -r requirements.txt
python inference.py
```

For real data, call `load_model()` once and then `predict_rv(pipeline, spot, t, expiry)` for each eligible timestamp. Pass a pandas Series of one spot value per minute indexed in Asia/Kolkata, an exchange-local timestamp and the listed expiry as a Python date. Select the appropriate trading week before calling the model.

With the included synthetic example, the verified output is `0.105125` (annualized decimal RV).

## Training, evaluation and limits

The Mac fitted this model to **24,223 complete 180-minute training origins** from 42 monthly expiry cycles using only week-2 sessions. Hyperparameters were selected using expanding training-expiry folds, with preprocessing fitted within each fold. Validation and test each covered 14 later expiries. The model uses absolute-error loss, 120 boosting iterations, learning rate 0.1, up to 4 leaves per tree, at least 250 samples per leaf, L2 penalty 5 and random seed 42. Absolute-error loss targets the conditional median.

| Split | Forecast origins | Model MAE | Model RMSE | Trailing RV30 MAE |
|---|---:|---:|---:|---:|
| Validation | 9,676 | 2.844 | 3.669 | 2.889 |
| Test | 9,676 | 3.613 | 4.543 | 3.910 |

Errors are annualized volatility percentage points; adjacent forecasts can share future returns. The tuned model had lower validation and test MAE than trailing RV30 at this horizon. These test periods were also inspected in earlier research.

**Late-session inference.** Complete 180-minute training labels produced fitted time bins **2 through 12**. The encoder maps an unseen bin to all zeros. Later predictions can therefore be computed, but the reported metrics cover only complete in-session horizons. The trading backtest also used the nominal 180-minute model for positions shortened to the 15:15 exit.

**Using the forecast in the saved strategy.** For the selected near-ATM strike, compute vega-weighted call/put IV in decimal units. The entry condition is strictly `IV > forecast + 0.02`. IV and option quotes are additional inputs to the trading strategy. The forecast itself requires only the five columns above.

**Artifact identity.** Mac path: `/Volumes/MySSD/Banknifty/models/week2_rv/tuned_hgb/hgb_180m.joblib`. SHA-256: `1eb4191d62c7375744c3d036a96744b15baee20a482daae3d12f5e9f01c779e0`.
