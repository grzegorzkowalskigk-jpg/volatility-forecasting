"""EN: Value-at-Risk from volatility forecasts, and exception backtesting.
PL: Wartosc zagrozona liczona z prognoz zmiennosci wraz z testami przekroczen.

A one-day VaR is the return threshold a loss should breach only ``alpha`` of the
time (e.g. 1% for 99% VaR). From each model's volatility forecast we build the
VaR and then check the **exceptions** (days the realized loss was worse than VaR):

- **Kupiec POF** — unconditional coverage: is the exception rate ≈ ``alpha``?
- **Christoffersen** — independence (exceptions shouldn't cluster) and the joint
  conditional-coverage test.

A common (normal) tail is used across all models so the test isolates the quality
of the volatility forecast itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def value_at_risk(vol_forecast: pd.Series, alpha: float = 0.01,
                  mu: float = 0.0, dist: str = "normal", dof: float = 8) -> pd.Series:
    """EN: One-day VaR return threshold (negative) at level ``alpha``.
    PL: Jednodniowy prog wartosci zagrozonej na zadanym poziomie.
    """
    if dist == "t":
        q = stats.t.ppf(alpha, dof) * np.sqrt((dof - 2) / dof)  # unit-variance t
    else:
        q = stats.norm.ppf(alpha)
    return mu + vol_forecast * q


def _xlogx(count: int, prob: float) -> float:
    """EN: count·log(prob), with the 0·log(0) := 0 convention.
    PL: Iloczyn licznika i logarytmu prawdopodobienstwa, z konwencja zero razy log zera.
    """
    return 0.0 if count == 0 else count * np.log(prob)


def kupiec_pof(exceptions: pd.Series, alpha: float) -> tuple[float, float]:
    """EN: Kupiec proportion-of-failures LR test. Returns (LR, p-value).
    PL: Test Kupca na czestosc przekroczen.
    """
    n = len(exceptions)
    x = int(exceptions.sum())
    pi = x / n
    lr = -2 * (_xlogx(n - x, 1 - alpha) + _xlogx(x, alpha)
               - _xlogx(n - x, 1 - pi) - _xlogx(x, pi))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))


def christoffersen(exceptions: pd.Series, alpha: float) -> tuple[float, float]:
    """EN: Christoffersen conditional-coverage LR test (coverage + independence).
    PL: Test Christoffersena na pokrycie warunkowe: czestosc i niezaleznosc.

    Returns (LR_cc, p-value) on χ²(2).
    """
    e = exceptions.to_numpy()
    n00 = n01 = n10 = n11 = 0
    for prev, cur in zip(e[:-1], e[1:]):
        n00 += (prev == 0) and (cur == 0)
        n01 += (prev == 0) and (cur == 1)
        n10 += (prev == 1) and (cur == 0)
        n11 += (prev == 1) and (cur == 1)

    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    lr_ind = -2 * (_xlogx(n00 + n10, 1 - pi) + _xlogx(n01 + n11, pi)
                   - _xlogx(n00, 1 - pi01) - _xlogx(n01, pi01)
                   - _xlogx(n10, 1 - pi11) - _xlogx(n11, pi11))
    lr_pof, _ = kupiec_pof(exceptions, alpha)
    lr_cc = lr_pof + lr_ind
    return float(lr_cc), float(1 - stats.chi2.cdf(lr_cc, 2))


def var_backtest(returns: pd.Series, vol_forecast: pd.Series, alpha: float = 0.01,
                 dist: str = "normal") -> dict:
    """EN: Backtest a single model's VaR: exception rate + Kupiec + Christoffersen.
    PL: Test wsteczny VaR jednego modelu: czestosc przekroczen oraz oba testy.
    """
    var_t = value_at_risk(vol_forecast, alpha, dist=dist)
    exc = (returns < var_t).astype(int)
    kp_lr, kp_p = kupiec_pof(exc, alpha)
    cc_lr, cc_p = christoffersen(exc, alpha)
    return {
        "exceptions": int(exc.sum()), "rate": float(exc.mean()), "expected": alpha,
        "kupiec_p": kp_p, "christoffersen_p": cc_p,
    }


def var_backtest_table(forecasts: pd.DataFrame, alpha: float = 0.01,
                       dist: str = "normal") -> pd.DataFrame:
    """EN: VaR backtest for every model column (rate, Kupiec p, Christoffersen p).
    PL: Test wsteczny VaR dla kazdej kolumny modelu.
    """
    r = forecasts["realized_return"]
    rows = {}
    for m in [c for c in forecasts.columns if c != "realized_return"]:
        res = var_backtest(r, forecasts[m], alpha, dist)
        rows[m] = {"exc_rate": res["rate"], "expected": alpha,
                   "Kupiec_p": res["kupiec_p"], "Christoffersen_p": res["christoffersen_p"]}
    return pd.DataFrame(rows).T
