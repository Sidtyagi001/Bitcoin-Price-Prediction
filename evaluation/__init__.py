"""Evaluation package: metrics, walk-forward backtesting, baselines."""
from evaluation.backtest import BacktestResult, WalkForwardBacktester
from evaluation.metrics import (
    directional_accuracy,
    mae,
    mape,
    mape_with_coverage,
    price_metrics,
    r2,
    rmse,
    safe_float,
)

__all__ = [
    "BacktestResult",
    "WalkForwardBacktester",
    "directional_accuracy",
    "mae",
    "mape",
    "mape_with_coverage",
    "price_metrics",
    "r2",
    "rmse",
    "safe_float",
]
