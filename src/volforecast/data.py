"""Price data and realized-volatility proxies.

Daily OHLC prices come from Yahoo Finance. From them we derive log returns and
a realized-volatility proxy. We prefer the **Garman-Klass** estimator (uses the
full OHLC bar) over plain squared returns because it is far less noisy — a better
target for training and evaluating volatility forecasts without intraday data.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import yfinance as yf

TRADING_DAYS = 252  # annualization factor for equities (crypto ~365, see annualize())

#: Assets compared in the project, with their annualization factor (periods/year).
#: Equities/futures trade ~252 weekdays; crypto trades every day (~365).
ASSETS: dict[str, dict] = {
    "S&P 500": {"ticker": "^GSPC", "periods": 252},
    "Gold": {"ticker": "GC=F", "periods": 252},
    "Bitcoin": {"ticker": "BTC-USD", "periods": 365},
}


def get_ohlc(ticker: str, years: int = 12, end: dt.datetime | None = None) -> pd.DataFrame:
    """Return a daily OHLC DataFrame (Open/High/Low/Close) for ``ticker``."""
    end = end or dt.datetime.today()
    start = end - pd.DateOffset(years=years)
    data = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if data.empty:
        return pd.DataFrame()
    # A single ticker yields MultiIndex columns (Price, Ticker) — flatten them.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
    data.index = pd.to_datetime(data.index).tz_localize(None)
    return data[["Open", "High", "Low", "Close"]].dropna()


def log_returns(close: pd.Series) -> pd.Series:
    """Daily log returns from a close-price series."""
    return np.log(close).diff().dropna()


def garman_klass_vol(ohlc: pd.DataFrame) -> pd.Series:
    """Daily Garman-Klass volatility (std) from OHLC — intraday only, no overnight.

    GK variance = 0.5·(ln(H/L))² − (2·ln2 − 1)·(ln(C/O))². Efficient, but it drops
    the overnight gap, so it underestimates close-to-close volatility for assets
    that gap (equities). Prefer :func:`gkyz_vol` as the forecast target.
    """
    o, h, l, c = ohlc["Open"], ohlc["High"], ohlc["Low"], ohlc["Close"]
    gk_var = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    return np.sqrt(gk_var.clip(lower=0)).rename("gk_vol")


def gkyz_vol(ohlc: pd.DataFrame) -> pd.Series:
    """Garman-Klass-Yang-Zhang volatility (std): GK plus the overnight gap.

    Adds (ln(O_t / C_{t-1}))² to the GK variance, so it captures the close-to-open
    jump too — making it a consistent, low-noise proxy for the close-to-close
    volatility that the return-based models forecast.
    """
    overnight = np.log(ohlc["Open"] / ohlc["Close"].shift(1)) ** 2
    gkyz_var = overnight + garman_klass_vol(ohlc) ** 2
    return np.sqrt(gkyz_var.clip(lower=0)).rename("rv")


def squared_return_vol(returns: pd.Series) -> pd.Series:
    """Simple realized-volatility proxy: |daily return| (√ of squared return)."""
    return returns.abs().rename("abs_return")


def annualize(daily_vol: float | pd.Series, periods: int = TRADING_DAYS):
    """Scale a daily volatility to annual terms (× √periods)."""
    return daily_vol * np.sqrt(periods)


def build_dataset(ticker: str, years: int = 12) -> pd.DataFrame:
    """Assemble a modelling frame: returns and the Garman-Klass vol proxy."""
    ohlc = get_ohlc(ticker, years)
    if ohlc.empty:
        return pd.DataFrame()
    df = pd.DataFrame(index=ohlc.index)
    df["ret"] = np.log(ohlc["Close"]).diff()
    df["rv"] = gkyz_vol(ohlc)   # realized-vol proxy (GKYZ, includes overnight)
    return df.dropna()
