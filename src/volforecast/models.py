"""EN: Volatility models: baselines and the GARCH family.
PL: Modele zmiennosci: warianty odniesienia i rodzina GARCH.

Every model exposes a series of **one-day-ahead** conditional-volatility values
in daily-return units, aligned so that ``vol[t]`` is the volatility for day ``t``
predicted from information available up to ``t-1`` (no look-ahead).

GARCH models are fitted on returns scaled to percent (×100) for numerical
stability, then scaled back.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model

# --- Baselines ---------------------------------------------------------------


def rolling_vol(returns: pd.Series, window: int = 21) -> pd.Series:
    """EN: Rolling-window historical volatility as a naive 1-day-ahead forecast.
    PL: Zmiennosc historyczna w oknie kroczacym jako naiwna prognoza jednodniowa.
    """
    return returns.rolling(window).std().shift(1).rename("Rolling")


def ewma_vol(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """EN: RiskMetrics EWMA volatility (1-day-ahead forecast).
    PL: Zmiennosc EWMA wedlug RiskMetrics jako prognoza jednodniowa.

    sigma^2_{t|t-1} = lam*sigma^2_{t-1|t-2} + (1-lam)*r^2_{t-1}.
    """
    ewma_var = returns.pow(2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(ewma_var.shift(1)).rename("EWMA")


# --- GARCH family (arch) -----------------------------------------------------

#: Model specs passed to ``arch_model`` (o>0 adds the leverage/asymmetry term).
GARCH_SPECS: dict[str, dict] = {
    "GARCH": dict(vol="GARCH", p=1, q=1, o=0),
    "GJR-GARCH": dict(vol="GARCH", p=1, q=1, o=1),   # asymmetric (leverage effect)
    "EGARCH": dict(vol="EGARCH", p=1, q=1, o=1),      # log-variance, asymmetric
}


def fit_garch(returns: pd.Series, spec: str = "GARCH", dist: str = "t"):
    """EN: Fit a GARCH-family model (returns scaled ×100). Returns the arch result.
    PL: Dopasowuje model z rodziny GARCH i zwraca wynik dopasowania.
    """
    scaled = returns.dropna() * 100
    model = arch_model(scaled, mean="Constant", dist=dist, **GARCH_SPECS[spec])
    return model.fit(disp="off")


def conditional_vol(returns: pd.Series, spec: str = "GARCH", dist: str = "t") -> pd.Series:
    """EN: In-sample one-day conditional volatility (daily return units).
    PL: Zmiennosc warunkowa w probie, w jednostkach zwrotow dziennych.
    """
    res = fit_garch(returns, spec, dist)
    cv = pd.Series(res.conditional_volatility / 100, index=returns.dropna().index)
    return cv.rename(spec)


def persistence(returns: pd.Series, spec: str = "GARCH", dist: str = "t") -> float:
    """EN: Volatility persistence (α+β for GARCH) — how slowly shocks decay.
    PL: Trwalosc zmiennosci, czyli jak wolno wygasaja szoki.
    """
    params = fit_garch(returns, spec, dist).params
    alpha = sum(v for k, v in params.items() if k.startswith("alpha"))
    beta = sum(v for k, v in params.items() if k.startswith("beta"))
    gamma = sum(v for k, v in params.items() if k.startswith("gamma"))
    return float(alpha + beta + 0.5 * gamma)  # GJR half-weights the asymmetry term
