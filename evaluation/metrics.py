"""Forecast quality metrics with explicit zero-value safeguards."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

ZERO_EPS = 1e-8


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


def mae(y_true, y_pred) -> float:
    a, b = _arr(y_true), _arr(y_pred)
    return float(np.mean(np.abs(a - b))) if len(a) else float("nan")


def rmse(y_true, y_pred) -> float:
    a, b = _arr(y_true), _arr(y_pred)
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else float("nan")


def mape(y_true, y_pred, zero_eps: float = ZERO_EPS) -> float:
    """Mean absolute percentage error, in percent.

    Rows where ``|y_true| < zero_eps`` are excluded from the average rather
    than producing ``inf``/``nan``. If no valid rows remain, returns ``nan``.
    Use :func:`mape_with_coverage` to see how many rows were excluded.
    """
    value, _ = mape_with_coverage(y_true, y_pred, zero_eps)
    return value


def mape_with_coverage(y_true, y_pred, zero_eps: float = ZERO_EPS):
    a, b = _arr(y_true), _arr(y_pred)
    if not len(a):
        return float("nan"), {"valid": 0, "excluded_near_zero": 0}
    mask = np.abs(a) >= zero_eps
    if not mask.any():
        return float("nan"), {"valid": 0, "excluded_near_zero": int(len(a))}
    value = float(np.mean(np.abs((a[mask] - b[mask]) / a[mask])) * 100.0)
    return value, {"valid": int(mask.sum()), "excluded_near_zero": int((~mask).sum())}


def r2(y_true, y_pred) -> float:
    """Coefficient of determination; ``nan`` when undefined (n<2 or constant target)."""
    a, b = _arr(y_true), _arr(y_pred)
    if len(a) < 2:
        return float("nan")
    sst = float(np.sum((a - a.mean()) ** 2))
    if sst < 1e-15:
        return float("nan")
    sse = float(np.sum((a - b) ** 2))
    return 1.0 - sse / sst


def directional_accuracy(actual_price, predicted_price, origin_close) -> float:
    """Share of forecasts whose predicted *direction* (up/down vs origin) was right.

    A predicted change of exactly zero is counted as "up" (``>= 0``), matching
    the actual-side convention, so flat predictions are not silently rewarded.
    """
    actual = _arr(actual_price)
    pred = _arr(predicted_price)
    origin = _arr(origin_close)
    if not len(actual):
        return float("nan")
    actual_up = (actual - origin) >= 0
    pred_up = (pred - origin) >= 0
    return float(np.mean(actual_up == pred_up))


def return_metrics(y_true, y_pred) -> Dict[str, float]:
    """Metrics in log-return space (used for model diagnostics)."""
    return {"mae": mae(y_true, y_pred), "rmse": rmse(y_true, y_pred), "r2": r2(y_true, y_pred)}


def price_metrics(actual_price, predicted_price, origin_close) -> Dict[str, object]:
    """Full metric bundle in USD price space."""
    m, cov = mape_with_coverage(actual_price, predicted_price)
    return {
        "mae": mae(actual_price, predicted_price),
        "rmse": rmse(actual_price, predicted_price),
        "mape": m,
        "r2": r2(actual_price, predicted_price),
        "directional_accuracy": directional_accuracy(actual_price, predicted_price, origin_close),
        "n": int(len(_arr(actual_price))),
        "mape_valid_rows": cov["valid"],
        "mape_excluded_near_zero": cov["excluded_near_zero"],
    }


def safe_float(value: Optional[float], digits: int = 6) -> Optional[float]:
    """Convert NaN/inf to ``None`` so results stay valid JSON."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return round(v, digits)
