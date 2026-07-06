"""volforecast — volatility forecasting and VaR backtesting (S&P 500, BTC).

Data → realized-vol proxy → baseline / GARCH / ML forecasts → out-of-sample
evaluation (QLIKE, MSE, Diebold-Mariano) → Value-at-Risk backtesting.
"""

from __future__ import annotations

from . import backtest, data, evaluate, ml, models, var
from .backtest import full_backtest, oos_forecasts
from .data import ASSETS, build_dataset, garman_klass_vol, gkyz_vol, get_ohlc, log_returns
from .evaluate import dm_vs_benchmark, evaluate as evaluate_forecasts
from .ml import ml_oos
from .models import conditional_vol, ewma_vol, fit_garch, rolling_vol
from .var import value_at_risk, var_backtest, var_backtest_table

__all__ = [
    "backtest", "data", "evaluate", "ml", "models", "var", "ASSETS", "build_dataset",
    "get_ohlc", "log_returns", "garman_klass_vol", "gkyz_vol", "rolling_vol", "ewma_vol",
    "fit_garch", "conditional_vol", "oos_forecasts", "ml_oos", "full_backtest",
    "evaluate_forecasts", "dm_vs_benchmark", "value_at_risk", "var_backtest", "var_backtest_table",
]
