"""EN: Evaluation of volatility forecasts.
PL: Ocena prognoz zmiennosci.

The realized-variance proxy is the **squared return** (r²) — the standard
unbiased, same-basis proxy for close-to-close forecasts. Losses are computed on
the variance (σ²) scale: **QLIKE** and **MSE**, both robust to the noise in r²
(Patton, 2011). The **Diebold-Mariano** test checks whether the difference in two
models' losses is statistically significant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def qlike_loss(proxy_var: pd.Series, fc_var: pd.Series) -> pd.Series:
    """EN: Per-observation QLIKE loss: log(f) + proxy/f (f = forecast variance).
    PL: Strata QLIKE dla pojedynczej obserwacji.
    """
    f = fc_var.clip(lower=1e-12)
    return np.log(f) + proxy_var / f


def mse_loss(proxy_var: pd.Series, fc_var: pd.Series) -> pd.Series:
    """EN: Per-observation squared error on the variance scale.
    PL: Blad kwadratowy pojedynczej obserwacji na skali wariancji.
    """
    return (proxy_var - fc_var) ** 2


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series) -> tuple[float, float]:
    """EN: DM test on two per-obs loss series (Newey-West variance). Returns (stat, p).
    PL: Test Diebolda-Mariano na dwoch szeregach strat.

    Negative stat ⇒ model A has the lower loss (is better).
    """
    d = (loss_a - loss_b).dropna().to_numpy()
    n = len(d)
    if n < 10:
        return float("nan"), float("nan")
    dbar = d.mean()
    lag = int(np.floor(n ** (1 / 3)))
    var = np.var(d, ddof=0)
    for k in range(1, lag + 1):
        cov = np.cov(d[k:], d[:-k])[0, 1]
        var += 2 * (1 - k / (lag + 1)) * cov
    stat = dbar / np.sqrt(var / n)
    p = 2 * (1 - stats.norm.cdf(abs(stat)))
    return float(stat), float(p)


def _model_columns(forecasts: pd.DataFrame) -> list[str]:
    """EN: Zwraca kolumny odpowiadajace modelom.
    PL: Zwraca kolumny odpowiadajace modelom.
    """
    return [c for c in forecasts.columns if c != "realized_return"]


def evaluate(forecasts: pd.DataFrame) -> pd.DataFrame:
    """EN: QLIKE / MSE table per model (proxy = squared return), best QLIKE first.
    PL: Tabela QLIKE i MSE dla kazdego modelu, od najlepszego QLIKE.
    """
    proxy_var = forecasts["realized_return"] ** 2
    rows = {}
    for m in _model_columns(forecasts):
        fc_var = forecasts[m] ** 2
        rows[m] = {"QLIKE": qlike_loss(proxy_var, fc_var).mean(),
                   "MSE(x1e6)": mse_loss(proxy_var, fc_var).mean() * 1e6}
    return pd.DataFrame(rows).T.sort_values("QLIKE")


def dm_vs_benchmark(forecasts: pd.DataFrame, benchmark: str = "EWMA") -> pd.DataFrame:
    """EN: Diebold-Mariano (QLIKE) of each model vs a benchmark. Negative stat = better.
    PL: Test Diebolda-Mariano kazdego modelu wobec modelu odniesienia.
    """
    proxy_var = forecasts["realized_return"] ** 2
    bench_loss = qlike_loss(proxy_var, forecasts[benchmark] ** 2)
    rows = {}
    for m in _model_columns(forecasts):
        if m == benchmark:
            continue
        stat, p = diebold_mariano(qlike_loss(proxy_var, forecasts[m] ** 2), bench_loss)
        rows[m] = {"DM stat": stat, "p-value": p}
    return pd.DataFrame(rows).T
