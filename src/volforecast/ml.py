"""EN: HAR and machine-learning volatility benchmarks.
PL: Modele HAR i uczenia maszynowego jako punkt odniesienia dla zmiennosci.

The **HAR** (Heterogeneous Autoregressive, Corsi 2009) model predicts next-day
realized volatility from its average over the past day, week and month — a tiny,
robust model that captures volatility's long memory and is famously hard to beat.
We use it two ways:

- **HAR** — the classic linear (OLS) model on the three horizon averages.
- **GBM** — gradient boosting on the same features plus the lagged return and
  |return| (so it can also learn the leverage effect), as an ML benchmark.

Horizons are in trading days, so they are asset-specific: 1/5/22 for markets that
trade weekdays, 1/7/30 for assets that trade every day (crypto).
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

HAR_COLS = ["rv_d", "rv_w", "rv_m"]
GBM_COLS = HAR_COLS + ["absret", "ret"]


def har_features(df: pd.DataFrame, week: int, month: int) -> tuple[pd.DataFrame, pd.Series]:
    """EN: Build HAR features and the target — realized VARIANCE (rv²), all lagged to t-1.
    PL: Buduje cechy HAR i cel, czyli zrealizowana wariancje, opoznione do t-1.

    Modelling variance (an unbiased estimator of the return variance) rather than
    volatility keeps the forecast on the same scale as the return-based models —
    important for a fair VaR comparison. Predictions are square-rooted to vol.
    """
    rv2, ret = df["rv"] ** 2, df["ret"]
    x = pd.DataFrame(index=df.index)
    x["rv_d"] = rv2.shift(1)
    x["rv_w"] = rv2.rolling(week).mean().shift(1)
    x["rv_m"] = rv2.rolling(month).mean().shift(1)
    x["absret"] = ret.abs().shift(1)
    x["ret"] = ret.shift(1)
    return x, rv2.rename("y")


def ml_oos(df: pd.DataFrame, train_frac: float = 0.5, refit: int = 252,
           week: int = 5, month: int = 22) -> pd.DataFrame:
    """EN: Rolling OOS 1-day vol forecasts from the HAR and GBM models (refit periodically).
    PL: Kroczace prognozy jednodniowe poza proba z modeli HAR i GBM.
    """
    x, y = har_features(df, week, month)
    data = pd.concat([x, y], axis=1).dropna()
    n = len(data)
    oos_start = int(n * train_frac)
    out: dict[str, dict] = {"HAR": {}, "GBM": {}}

    for start in range(oos_start, n, refit):
        train, block = data.iloc[:start], data.iloc[start:min(start + refit, n)]
        # Floor forecasts at the calmest variance seen in training (avoids absurd
        # near-zero ML predictions that would blow up QLIKE / VaR).
        floor = max(float(train["y"].quantile(0.01)), 1e-10)
        har = LinearRegression().fit(train[HAR_COLS], train["y"])
        gbm = lgb.LGBMRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            min_child_samples=30, verbose=-1,
        ).fit(train[GBM_COLS], train["y"])
        # Predictions are variances → square-root to volatility.
        for idx, pred in zip(block.index, har.predict(block[HAR_COLS])):
            out["HAR"][idx] = float(np.sqrt(max(pred, floor)))
        for idx, pred in zip(block.index, gbm.predict(block[GBM_COLS])):
            out["GBM"][idx] = float(np.sqrt(max(pred, floor)))

    res = pd.DataFrame(out)
    res["realized_return"] = df["ret"].reindex(res.index)
    return res
