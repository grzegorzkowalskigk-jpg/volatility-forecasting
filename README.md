# Volatility Forecasting & VaR Backtesting

Forecast the **volatility** of the S&P 500, gold and Bitcoin, compare classical
**GARCH-family** models against baselines and a **machine-learning** benchmark
strictly out-of-sample, and put the forecasts to work in **Value-at-Risk**
backtesting. A portfolio project for markets / quant work — free data, no paid API.

## Purpose

This is a **portfolio project** built to show the end-to-end workflow of a
markets / quantitative-risk analyst on a problem that genuinely has signal. It sets
out to answer three questions honestly:

1. **Can volatility be forecast, and by how much better than naive baselines?** —
   pitting classical econometric models (the GARCH family) against simple baselines
   and a modern ML benchmark, strictly out-of-sample.
2. **Does the choice of evaluation metric change the conclusion?** — because a
   project that reports a single accuracy number can be quietly misleading.
3. **Do better forecasts translate into better risk management?** — turning the
   forecasts into Value-at-Risk and backtesting them the way a risk desk would.

It deliberately confronts the traps that make naive volatility projects wrong: a
noisy realized-vol proxy, look-ahead bias, an evaluation metric that disagrees with
itself, and the fat tails that break normal-distribution VaR. Everything uses free
data (Yahoo Finance), so the results are fully reproducible.

## Why volatility?
Returns are (nearly) unpredictable, but **volatility clusters and is persistent**
— calm follows calm, turbulence follows turbulence — so it is genuinely
forecastable. That is why GARCH models and bank risk systems are built around it.

## What's inside
- **Models:** rolling-window & EWMA baselines; **GARCH / GJR-GARCH / EGARCH**
  (`arch`, Student-t); the **HAR** model (Corsi 2009); and **gradient boosting**
  (LightGBM) on HAR features.
- **Honest evaluation:** rolling **out-of-sample** backtest (train on the first
  half, refit yearly on an expanding window), scored with **QLIKE** and **MSE**
  against the squared-return proxy, with **Diebold-Mariano** significance tests.
- **Risk application:** one-day **Value-at-Risk** with normal and Student-t tails,
  backtested with the **Kupiec** and **Christoffersen** tests.
- **Deliverables:** a narrated [notebook](notebooks/volatility_forecasting.ipynb)
  and an interactive [Streamlit dashboard](app.py).

## Key findings
- **Asymmetric GARCH wins on QLIKE** — EGARCH / GJR capture the *leverage effect*
  (volatility rises more after losses), which matters for equities.
- **The ranking depends on the loss function** — QLIKE (the proper loss for
  volatility) favours GARCH; MSE, dominated by a few big days, favours HAR / GBM.
  Reporting a single number would hide this.
- **Point accuracy ≠ risk calibration** — HAR is often the best *point* forecaster,
  yet **GARCH gives the best-calibrated VaR** (it passes both Kupiec and
  Christoffersen where the others do not).
- **Normal VaR under-covers** because returns are fat-tailed; a **Student-t** tail
  restores coverage.
- **Bitcoin's** volatility is near unit-root (the most persistent) and the hardest
  to cover — a genuinely different regime from equities and gold.

## Assumptions & design decisions

Every modelling choice is stated explicitly so the results can be judged fairly.

- **What is forecast:** one-day-ahead *conditional volatility* — returns themselves
  are treated as unpredictable. Every model outputs a daily volatility.
- **Data:** ~12 years of daily OHLC per asset from Yahoo Finance. Three assets are
  chosen for contrasting regimes — **S&P 500** (equities), **gold** (`GC=F`,
  commodity / haven) and **Bitcoin** (high-vol, trades every day).
- **Realized-volatility proxy:** **Garman-Klass-Yang-Zhang** (OHLC range + overnight
  gap) — low-noise and consistent with close-to-close returns.
- **Training / evaluation:** models train on the first 50% of the sample and are
  **refit every 252 days on an expanding window**; every forecast uses only prior
  data (no look-ahead). Reported numbers are the out-of-sample second half.
- **Loss evaluation:** on the variance scale against the **squared-return proxy**
  (unbiased, same basis) using **QLIKE** — the proper loss for volatility — and
  **MSE**, both robust to the proxy's noise (Patton, 2011); differences are tested
  with **Diebold-Mariano**.
- **HAR / GBM target:** realized *variance*, so the forecast sits on the same scale
  as the return-based models; GBM (LightGBM) uses fixed, sensible hyperparameters.
- **HAR horizons are asset-specific:** 1 / 5 / 22 trading days (day / week / month)
  for weekday markets, 1 / 7 / 30 for Bitcoin, which trades every day.
- **Value-at-Risk:** one-day horizon, zero-mean assumption, and a **common**
  parametric tail (normal or Student-t) across all models, so the test isolates the
  quality of the volatility forecast; exceptions are backtested with **Kupiec**
  (coverage) and **Christoffersen** (coverage + independence).
- **Annualization:** × √252 for equities / gold, × √365 for crypto.

## Roadmap
- [x] Data layer + Garman-Klass-Yang-Zhang realized-vol proxy
- [x] Baselines (rolling, EWMA) + GARCH / GJR-GARCH / EGARCH
- [x] Rolling out-of-sample backtest + QLIKE / MSE / Diebold-Mariano
- [x] HAR + gradient-boosting (LightGBM) benchmark
- [x] Value-at-Risk backtesting (Kupiec, Christoffersen)
- [x] Narrated notebook + Streamlit dashboard

## Quick start
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -e .
```
```python
from volforecast import build_dataset, full_backtest, evaluate_forecasts
df = build_dataset("^GSPC")
evaluate_forecasts(full_backtest(df))    # QLIKE / MSE per model
```
Run the dashboard with `streamlit run app.py`, or open the notebook in
`notebooks/`.

## Limitations / extensions
Daily data with a range-based proxy; the GBM uses fixed hyperparameters
(walk-forward tuning is the natural next step); VaR uses a common parametric tail
rather than filtered-historical or EVT.

## Data source
[Yahoo Finance](https://finance.yahoo.com/) via [`yfinance`](https://github.com/ranaroussi/yfinance).

## License
[Apache License 2.0](LICENSE)
