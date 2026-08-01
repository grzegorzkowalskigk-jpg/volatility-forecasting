"""EN: Polished charts — dark-theme matplotlib (for the notebook / GitHub) and
PL: Wykresy: ciemny motyw matplotlib oraz interaktywne Plotly eksportowane do HTML.

interactive Plotly (exported to standalone HTML for a website).
"""

from __future__ import annotations

import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# --- dark palette ------------------------------------------------------------

BG = "#0d1117"        # background
GRID = "#21262d"
FG = "#e6edf3"        # foreground text
MUTED = "#8b949e"
ACCENT = "#58a6ff"    # blue
WARN = "#f0883e"      # orange (VaR line)
DOWN = "#f85149"      # red (exceptions)
COLORS = ["#58a6ff", "#f0883e", "#3fb950", "#f85149", "#a371f7", "#d29922", "#ff7b72"]


def _rgba(hex_color: str, alpha: float) -> str:
    """EN: Zamienia kolor szesnastkowy na zapis RGBA z przezroczystoscia.
    PL: Zamienia kolor szesnastkowy na zapis RGBA z przezroczystoscia.
    """
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{alpha})"


def use_dark_style() -> None:
    """EN: Apply a clean dark matplotlib theme.
    PL: Wlacza czysty, ciemny motyw matplotlib.
    """
    mpl.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "savefig.dpi": 150, "figure.dpi": 120,
        "axes.edgecolor": GRID, "axes.linewidth": 1.0,
        "axes.labelcolor": MUTED, "text.color": FG,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "grid.color": GRID, "grid.linewidth": 0.7, "axes.grid": True, "grid.alpha": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlecolor": FG, "axes.titleweight": "bold", "axes.titlesize": 13,
        "axes.titlepad": 10, "font.size": 11, "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=COLORS),
    })


# --- matplotlib (static, dark) ----------------------------------------------

def realized_vol_panel(data: dict, assets: dict):
    """EN: Stacked annualized-realized-vol panels, filled area, peak annotation.
    PL: Panele zannualizowanej zmiennosci zrealizowanej z zaznaczonym szczytem.
    """
    use_dark_style()
    fig, axes = plt.subplots(len(data), 1, figsize=(11, 2.7 * len(data)))
    for ax, color, (name, df) in zip(np.atleast_1d(axes), COLORS, data.items()):
        ann = df["rv"] * np.sqrt(assets[name]["periods"]) * 100
        ax.fill_between(ann.index, ann, color=color, alpha=0.14)
        ax.plot(ann.index, ann, color=color, lw=0.9)
        peak = ann.idxmax()
        ax.annotate(f"{ann.max():.0f}%", xy=(peak, ann.max()), xytext=(0, 6),
                    textcoords="offset points", color=color, fontsize=9,
                    ha="center", weight="bold")
        ax.set_title(f"{name} — annualized realized volatility (GKYZ)", loc="left")
        ax.set_ylabel("%")
        ax.margins(x=0.01)
    fig.tight_layout()
    return fig


def forecast_vs_realized(fc: pd.DataFrame, rv: pd.Series, models: list[str],
                         scale: float, title: str):
    """EN: Realized vol as a filled area with model forecasts overlaid.
    PL: Zmiennosc zrealizowana jako obszar z nalozonymi prognozami modeli.
    """
    use_dark_style()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    r = rv.reindex(fc.index) * scale
    ax.fill_between(r.index, r, color=MUTED, alpha=0.18)
    ax.plot(r.index, r, color=MUTED, lw=0.6, label="Realized (GKYZ)")
    for m, c in zip(models, COLORS):
        ax.plot(fc.index, fc[m] * scale, color=c, lw=1.4, label=m)
    ax.set_title(title, loc="left")
    ax.set_ylabel("%")
    ax.margins(x=0.01)
    ax.legend(loc="upper right", ncol=len(models) + 1, fontsize=9)
    fig.tight_layout()
    return fig


def var_chart(returns_pct: pd.Series, var_line_pct: pd.Series, label: str, title: str):
    """EN: Returns scatter with the VaR line and exceptions highlighted.
    PL: Rozrzut zwrotow z linia VaR i wyroznionymi przekroczeniami.
    """
    use_dark_style()
    exc = returns_pct < var_line_pct
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.axhline(0, color=GRID, lw=1)
    ax.scatter(returns_pct.index, returns_pct, s=5, color=ACCENT, alpha=0.5,
               edgecolors="none", label="daily return")
    ax.plot(var_line_pct.index, var_line_pct, color=WARN, lw=1.2, label=label)
    ax.scatter(returns_pct.index[exc], returns_pct[exc], s=30, color=DOWN,
               edgecolors="white", linewidths=0.4, zorder=5,
               label=f"exceptions ({int(exc.sum())})")
    ax.set_title(title, loc="left")
    ax.set_ylabel("%")
    ax.margins(x=0.01)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    return fig


# --- plotly (interactive, dark) ---------------------------------------------

def _layout(title: str) -> dict:
    """EN: Wspolny uklad wykresu Plotly.
    PL: Wspolny uklad wykresu Plotly.
    """
    return dict(
        title=dict(text=title, x=0.02, font=dict(size=16, color=FG)),
        paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=MUTED),
        margin=dict(l=55, r=25, t=55, b=45), yaxis_title="%",
        hovermode="x unified",
        xaxis=dict(gridcolor=GRID, showspikes=True, spikethickness=1),
        yaxis=dict(gridcolor=GRID),
        legend=dict(orientation="h", y=1.03, x=1, xanchor="right"),
    )


def plotly_realized_vol(data: dict, assets: dict) -> go.Figure:
    """EN: Interaktywny wykres zmiennosci zrealizowanej.
    PL: Interaktywny wykres zmiennosci zrealizowanej.
    """
    fig = go.Figure()
    for (name, df), c in zip(data.items(), COLORS):
        ann = df["rv"] * np.sqrt(assets[name]["periods"]) * 100
        fig.add_trace(go.Scatter(x=ann.index, y=ann, name=name, line=dict(color=c, width=1),
                                 fill="tozeroy", fillcolor=_rgba(c, 0.10)))
    fig.update_layout(**_layout("Annualized realized volatility (GKYZ)"))
    return fig


def plotly_forecast(fc: pd.DataFrame, rv: pd.Series, models: list[str],
                    scale: float, title: str) -> go.Figure:
    """EN: Interaktywny wykres prognoz na tle zmiennosci zrealizowanej.
    PL: Interaktywny wykres prognoz na tle zmiennosci zrealizowanej.
    """
    fig = go.Figure()
    r = rv.reindex(fc.index) * scale
    fig.add_trace(go.Scatter(x=r.index, y=r, name="Realized", line=dict(color=MUTED, width=1),
                             fill="tozeroy", fillcolor=_rgba(MUTED, 0.12)))
    for m, c in zip(models, COLORS):
        fig.add_trace(go.Scatter(x=fc.index, y=fc[m] * scale, name=m, line=dict(color=c, width=1.6)))
    fig.update_layout(**_layout(title))
    return fig


def plotly_var(returns_pct: pd.Series, var_line_pct: pd.Series, label: str, title: str) -> go.Figure:
    """EN: Interaktywny wykres VaR z przekroczeniami.
    PL: Interaktywny wykres VaR z przekroczeniami.
    """
    exc = returns_pct < var_line_pct
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=returns_pct.index, y=returns_pct, mode="markers", name="daily return",
                             marker=dict(size=3, color=ACCENT, opacity=0.45)))
    fig.add_trace(go.Scatter(x=var_line_pct.index, y=var_line_pct, name=label,
                             line=dict(color=WARN, width=1.3)))
    fig.add_trace(go.Scatter(x=returns_pct.index[exc], y=returns_pct[exc], mode="markers",
                             name=f"exceptions ({int(exc.sum())})",
                             marker=dict(size=7, color=DOWN, line=dict(color="white", width=0.5))))
    fig.update_layout(**_layout(title))
    return fig


def export_html(figures: dict, folder: str = "charts") -> None:
    """EN: Write each Plotly figure to a standalone HTML file (Plotly.js from CDN).
    PL: Zapisuje kazda figure Plotly jako samodzielny plik HTML.
    """
    out = pathlib.Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.write_html(str(out / f"{name}.html"), include_plotlyjs="cdn", full_html=True)
