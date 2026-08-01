"""EN: Rolling out-of-sample (OOS) volatility backtesting.
PL: Kroczace testowanie prognoz zmiennosci poza proba.

For every model we produce **one-day-ahead** volatility forecasts over an OOS
period, using only information available before each day (no look-ahead):

- Baselines (rolling std, EWMA) are recursive by construction.
- GARCH-family models are estimated on the training window and **refit every
  ``refit`` days** on an expanding window; between refits the parameters are held
  fixed and ``arch``'s ``fix()`` filters the conditional variance forward using
  the realized returns — a valid fixed-parameter OOS forecast.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from .ml import ml_oos
from .models import GARCH_SPECS, ewma_vol, rolling_vol


def garch_oos(returns: pd.Series, spec: str, dist: str, oos_start: int,
              refit: int = 252) -> pd.Series:
    """EN: Rolling 1-day OOS conditional volatility for a GARCH-family model.
    PL: Kroczaca jednodniowa zmiennosc warunkowa poza proba dla modelu z rodziny GARCH.
    """
    scaled = returns.dropna() * 100
    n = len(scaled)
    out: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for start in range(oos_start, n, refit):
            res = arch_model(scaled.iloc[:start], mean="Constant", dist=dist,
                             **GARCH_SPECS[spec]).fit(disp="off")
            block_end = min(start + refit, n)
            fixed = arch_model(scaled.iloc[:block_end], mean="Constant", dist=dist,
                               **GARCH_SPECS[spec]).fix(res.params)
            cv = fixed.conditional_volatility / 100  # back to return units
            for t in range(start, block_end):
                out[returns.index[t]] = cv.iloc[t]
    return pd.Series(out).rename(spec)


def oos_forecasts(returns: pd.Series, train_frac: float = 0.5, refit: int = 252,
                  dist: str = "t") -> pd.DataFrame:
    """EN: OOS 1-day volatility forecasts for all models, aligned on the OOS window.
    PL: Jednodniowe prognozy poza proba dla wszystkich modeli, zrownane w czasie.
    """
    returns = returns.dropna()
    oos_start = int(len(returns) * train_frac)
    oos_index = returns.index[oos_start:]

    forecasts = {
        "Rolling": rolling_vol(returns).reindex(oos_index),
        "EWMA": ewma_vol(returns).reindex(oos_index),
    }
    for spec in GARCH_SPECS:
        forecasts[spec] = garch_oos(returns, spec, dist, oos_start, refit).reindex(oos_index)

    df = pd.DataFrame(forecasts)
    df["realized_return"] = returns.reindex(oos_index)   # for r² proxy in evaluation
    return df.dropna()


def full_backtest(df: pd.DataFrame, train_frac: float = 0.5, refit: int = 252,
                  dist: str = "t", week: int = 5, month: int = 22) -> pd.DataFrame:
    """EN: All models (baselines + GARCH family + HAR + GBM) on one aligned OOS frame.
    PL: Wszystkie modele na jednej, zrownanej ramce poza proba.
    """
    garch = oos_forecasts(df["ret"], train_frac, refit, dist).drop(columns="realized_return")
    ml = ml_oos(df, train_frac, refit, week, month).drop(columns="realized_return")
    merged = pd.concat([garch, ml], axis=1)
    merged["realized_return"] = df["ret"].reindex(merged.index)
    return merged.dropna()
