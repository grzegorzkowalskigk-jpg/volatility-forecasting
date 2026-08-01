"""EN: Streamlit dashboard for volatility forecasting & VaR backtesting.
PL: Panel Streamlit do prognozowania zmiennosci i testowania VaR.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from volforecast.data import ASSETS, annualize, build_dataset
from volforecast.evaluate import dm_vs_benchmark, evaluate
from volforecast.backtest import full_backtest
from volforecast.var import value_at_risk, var_backtest_table

st.set_page_config(page_title="Volatility Forecasting", page_icon="📈", layout="wide")


@st.cache_data(ttl=86400, show_spinner="Loading prices…")
def load_data(ticker: str, years: int = 12) -> pd.DataFrame:
    """EN: Wczytuje dane cenowe dla wybranego waloru i okresu.
    PL: Wczytuje dane cenowe dla wybranego waloru i okresu.
    """
    return build_dataset(ticker, years)


@st.cache_data(show_spinner="Fitting models & backtesting (first run is slow)…")
def load_backtest(name: str) -> pd.DataFrame:
    """EN: Wczytuje zapisany wynik testu wstecznego.
    PL: Wczytuje zapisany wynik testu wstecznego.
    """
    df = load_data(ASSETS[name]["ticker"])
    week, month = (7, 30) if ASSETS[name]["periods"] == 365 else (5, 22)
    return full_backtest(df, train_frac=0.5, refit=252, dist="t", week=week, month=month)


# --- sidebar -----------------------------------------------------------------

st.sidebar.title("📈 Volatility Forecasting")
name = st.sidebar.selectbox("Asset", list(ASSETS))
confidence = st.sidebar.select_slider("VaR confidence", options=[0.90, 0.95, 0.99], value=0.99)
alpha = round(1 - confidence, 2)
tail = st.sidebar.selectbox("VaR tail", ["t", "normal"],
                            format_func=lambda t: "Student-t" if t == "t" else "Normal")
st.sidebar.caption("Data: Yahoo Finance. Realized vol: Garman-Klass-Yang-Zhang. "
                   "Models trained on the first half, refit yearly, evaluated out-of-sample.")

df = load_data(ASSETS[name]["ticker"])
periods = ASSETS[name]["periods"]
scale = np.sqrt(periods) * 100  # daily vol → annualized %

# --- header ------------------------------------------------------------------

st.title(f"{name} — Volatility Forecasting & VaR")
k = st.columns(3)
k[0].metric("Observations", f"{len(df):,}")
k[1].metric("Ann. realized vol (GKYZ)", f"{annualize(np.sqrt((df['rv']**2).mean()), periods) * 100:.0f}%")
k[2].metric("RV autocorrelation(1)", f"{df['rv'].autocorr(1):.2f}")

st.subheader("Realized volatility (annualized)")
st.line_chart((df["rv"] * scale).rename("Realized vol %"))

# --- model comparison --------------------------------------------------------

fc = load_backtest(name)
models = [c for c in fc.columns if c != "realized_return"]

st.subheader("Out-of-sample model comparison")
st.caption(f"OOS window: {fc.index.min().date()} → {fc.index.max().date()} ({len(fc):,} days). "
           "QLIKE is the preferred loss for volatility; MSE is shown alongside.")
c1, c2 = st.columns(2)
c1.markdown("**Loss — lower is better**")
c1.dataframe(evaluate(fc).round(4), width="stretch")
c2.markdown("**Diebold-Mariano vs EWMA** (stat < 0 = better; p < 0.05 = significant)")
c2.dataframe(dm_vs_benchmark(fc, "EWMA").round(4), width="stretch")

st.subheader("Forecast vs realized volatility (last 500 OOS days)")
selected = st.multiselect("Models to plot", models,
                          default=[m for m in ["EGARCH", "EWMA"] if m in models])
window = fc.iloc[-500:]
plot_df = pd.DataFrame({m: window[m] * scale for m in selected})
plot_df["Realized"] = df["rv"].reindex(window.index) * scale
st.line_chart(plot_df)

# --- VaR ---------------------------------------------------------------------

st.subheader(f"{int(confidence * 100)}% Value-at-Risk backtest")
st.caption("Exception rate should be ≈ 1 − confidence. Kupiec tests coverage; "
           "Christoffersen tests coverage + independence (p > 0.05 = well-calibrated).")
st.dataframe(var_backtest_table(fc, alpha, tail).round(4), width="stretch")

var_model = st.selectbox("VaR chart — model", models,
                         index=models.index("GARCH") if "GARCH" in models else 0)
returns = fc["realized_return"] * 100
var_line = value_at_risk(fc[var_model], alpha, dist=tail) * 100
exceptions = returns < var_line

fig, ax = plt.subplots(figsize=(11, 4))
ax.scatter(returns.index, returns, s=3, color="steelblue", label="daily return")
ax.plot(var_line.index, var_line, color="orange", lw=0.9,
        label=f"{var_model} {int(confidence*100)}% VaR ({'Student-t' if tail=='t' else 'Normal'})")
ax.scatter(returns.index[exceptions], returns[exceptions], s=16, color="red",
           label=f"exceptions ({int(exceptions.sum())})")
ax.set_ylabel("%")
ax.legend(loc="lower left")
st.pyplot(fig)

st.caption("Educational project — not investment advice.")
