"""Walk-forward (expanding window) backtesting and naive baselines.

Protocol
--------
* The first ``initial_train_fraction`` of supervised origins form the initial
  training window.
* For every later origin ``p`` the model is refit on all samples whose
  **target date is on or before origin p** (an embargo of ``horizon`` samples
  removes the last rows whose outcome was not yet known), then asked to
  predict the forward log return ``log(close[p+h] / close[p])``.
* Tabular models are refit every ``refit_every`` bars, deep models every
  ``deep_refit_every`` bars; between refits the frozen model is applied to the
  newest features. Nothing from the future of an origin is visible to it.

Baselines use the same origins so comparisons are like-for-like.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.logging_setup import get_logger
from config.registry import load_model_config
from evaluation.metrics import safe_float
from features.builder import (
    FeatureFrame,
    SequenceDataset,
    SupervisedDataset,
    align_sequences_to_supervised,
    make_sequences,
    make_supervised,
)
from models.registry import MODEL_REGISTRY, create_model

log = get_logger("evaluation.backtest")


def _r(x: Any) -> Optional[float]:
    return safe_float(x, 6)


@dataclass
class BacktestResult:
    model: str
    label: str
    horizon: int
    predictions: pd.DataFrame
    metrics: Dict[str, Any]
    n_refits: int = 0
    duration_s: float = 0.0
    is_baseline: bool = False

    def to_summary(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "label": self.label,
            "horizon": self.horizon,
            "is_baseline": self.is_baseline,
            "n_predictions": int(len(self.predictions)),
            "n_refits": self.n_refits,
            "duration_s": _r(self.duration_s),
            "metrics": self.metrics,
            "first_origin": self.predictions["origin_date"].iloc[0].strftime("%Y-%m-%d") if len(self.predictions) else None,
            "last_origin": self.predictions["origin_date"].iloc[-1].strftime("%Y-%m-%d") if len(self.predictions) else None,
        }


class WalkForwardBacktester:
    """Runs walk-forward evaluation for one horizon on a shared feature frame."""

    def __init__(
        self,
        feature_frame: FeatureFrame,
        horizon: int,
        *,
        initial_train_fraction: Optional[float] = None,
        refit_every: Optional[int] = None,
        deep_refit_every: Optional[int] = None,
        seq_len: Optional[int] = None,
        seed: Optional[int] = None,
        params_override: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        cfg = load_model_config()
        bt = cfg.get("backtest", {})
        self.ff = feature_frame
        self.horizon = int(horizon)
        self.initial_train_fraction = float(
            initial_train_fraction if initial_train_fraction is not None else bt.get("initial_train_fraction", 0.55)
        )
        self.refit_every = int(refit_every if refit_every is not None else bt.get("refit_every", 21))
        self.deep_refit_every = int(deep_refit_every if deep_refit_every is not None else bt.get("deep_refit_every", 63))
        self.seq_len = int(seq_len if seq_len is not None else cfg.get("features", {}).get("sequence_length", 30))
        self.seed = int(seed if seed is not None else cfg.get("seed", 42))
        self.params_override = params_override or {}

        self.sup: SupervisedDataset = make_supervised(feature_frame, self.horizon)
        seq, seq_meta = make_sequences(feature_frame, self.horizon, self.seq_len)
        self.seq: SequenceDataset = align_sequences_to_supervised(seq_meta, seq.windows, self.sup)
        self.n = len(self.sup)
        self.start = int(self.n * self.initial_train_fraction)
        if self.n - self.start < 10:
            raise ValueError(f"Not enough samples ({self.n}) for walk-forward testing at horizon {self.horizon}")

    # ------------------------------------------------------------------
    def origins(self) -> np.ndarray:
        return np.arange(self.start, self.n)

    def _run(self, name: str, label: str, kind: str, params: Optional[Dict[str, Any]], refit_every: int, is_baseline: bool = False) -> BacktestResult:
        t0 = time.perf_counter()
        X_all = self.sup.X if kind == "tabular" else self.seq.windows
        meta = self.sup.meta
        rows: List[Dict[str, Any]] = []
        last_fit_p: Optional[int] = None
        model = None
        n_refits = 0
        for p in range(self.start, self.n):
            if last_fit_p is None or (p - last_fit_p) >= refit_every:
                train_end = p - self.horizon  # embargo: only outcomes known at origin p
                if train_end < 10:
                    raise ValueError("Initial training window too small for this horizon")
                model = create_model(name, overrides=params, seed=self.seed)
                model.fit(X_all[: train_end + 1], self.sup.y[: train_end + 1])
                last_fit_p = p
                n_refits += 1
            pred_log = float(model.predict(X_all[p : p + 1])[0])
            origin_close = float(meta["origin_close"].iloc[p])
            rows.append(
                {
                    "origin_date": meta["origin_date"].iloc[p],
                    "target_date": meta["target_date"].iloc[p],
                    "origin_close": origin_close,
                    "actual_close": float(meta["target_close"].iloc[p]),
                    "predicted_price": origin_close * float(np.exp(pred_log)),
                    "pred_log_return": pred_log,
                    "actual_log_return": float(self.sup.y[p]),
                    "fold": (p - self.start) // refit_every,
                }
            )
        preds = pd.DataFrame(rows)
        preds["error"] = preds["predicted_price"] - preds["actual_close"]
        preds["abs_error"] = preds["error"].abs()
        preds["abs_pct_error"] = 100.0 * preds["abs_error"] / preds["actual_close"]
        preds["correct_direction"] = ((preds["predicted_price"] - preds["origin_close"]) >= 0) == ((preds["actual_close"] - preds["origin_close"]) >= 0)
        duration = time.perf_counter() - t0
        metrics = _metrics(preds)
        log.info(
            "Backtest %-18s h=%-2d n=%-4d refits=%-3d RMSE=%8.1f MAE=%7.1f dir=%.3f (%.1fs)",
            name, self.horizon, len(preds), n_refits, metrics["rmse"], metrics["mae"], metrics["directional_accuracy"], duration,
        )
        return BacktestResult(name, label, self.horizon, preds, metrics, n_refits, duration, is_baseline)

    # ---- public runners ------------------------------------------------
    def run_model(self, name: str, params: Optional[Dict[str, Any]] = None, refit_every: Optional[int] = None) -> BacktestResult:
        if name not in MODEL_REGISTRY:
            raise KeyError(f"Unknown model '{name}'")
        kind = MODEL_REGISTRY[name].kind
        from config.registry import model_label

        if kind == "sequence":
            cfg_models = load_model_config().get("models", {})
            merged = dict(cfg_models.get(name, {}).get("params", {}) or {})
            if params:
                merged.update(params)
            merged["epochs"] = int(load_model_config().get("backtest", {}).get("deep_epochs", 40))
            merged["patience"] = min(int(merged.get("patience", 10)), 8)
            params = merged
            refit_every = refit_every or self.deep_refit_every
        else:
            refit_every = refit_every or self.refit_every
        return self._run(name, model_label(name), kind, params, refit_every)

    def run_baselines(self) -> List[BacktestResult]:
        """Naive, drift and expanding linear-trend baselines on the same origins."""
        results = []
        n = self.n
        meta = self.sup.meta
        ts = self.ff.frame["timestamp"]
        close = self.ff.frame["close"].to_numpy(dtype=float)
        log_close = np.log(close)
        log_ret = self.ff.frame["log_ret"].to_numpy(dtype=float)
        # cumulative sums for O(1) expanding OLS of log price on time index
        idx = np.arange(len(close), dtype=float)
        cum_x = np.cumsum(idx)
        cum_y = np.cumsum(log_close)
        cum_xy = np.cumsum(idx * log_close)
        cum_xx = np.cumsum(idx * idx)

        for baseline in ("naive", "drift", "linear_trend"):
            rows = []
            for p in range(self.start, n):
                t_pos = int(self.sup.origin_index[p])  # position in the feature frame
                origin_close = float(meta["origin_close"].iloc[p])
                h = self.horizon
                if baseline == "naive":
                    pred_price = origin_close
                elif baseline == "drift":
                    hist = log_ret[1 : t_pos + 1]
                    mu = float(np.nanmean(hist)) if len(hist) else 0.0
                    pred_price = origin_close * float(np.exp(mu * h))
                else:  # expanding OLS on log price vs time, refit at every origin
                    m = t_pos + 1  # points 0..t_pos
                    sx, sy, sxy, sxx = cum_x[m - 1], cum_y[m - 1], cum_xy[m - 1], cum_xx[m - 1]
                    denom = m * sxx - sx * sx
                    if denom <= 1e-12:
                        pred_price = origin_close
                    else:
                        slope = (m * sxy - sx * sy) / denom
                        intercept = (sy - slope * sx) / m
                        pred_log_price = intercept + slope * (t_pos + h)
                        pred_price = float(np.exp(pred_log_price))
                rows.append(
                    {
                        "origin_date": meta["origin_date"].iloc[p],
                        "target_date": meta["target_date"].iloc[p],
                        "origin_close": origin_close,
                        "actual_close": float(meta["target_close"].iloc[p]),
                        "predicted_price": pred_price,
                        "pred_log_return": float(np.log(pred_price / origin_close)),
                        "actual_log_return": float(self.sup.y[p]),
                        "fold": 0,
                    }
                )
            preds = pd.DataFrame(rows)
            preds["error"] = preds["predicted_price"] - preds["actual_close"]
            preds["abs_error"] = preds["error"].abs()
            preds["abs_pct_error"] = 100.0 * preds["abs_error"] / preds["actual_close"]
            preds["correct_direction"] = ((preds["predicted_price"] - preds["origin_close"]) >= 0) == ((preds["actual_close"] - preds["origin_close"]) >= 0)
            labels = {"naive": "Baseline: Naive (last price)", "drift": "Baseline: Drift", "linear_trend": "Baseline: Linear trend (log price)"}
            results.append(BacktestResult(baseline, labels[baseline], self.horizon, preds, _metrics(preds), 0, 0.0, True))
        return results


def _metrics(preds: pd.DataFrame) -> Dict[str, Any]:
    from evaluation.metrics import price_metrics

    m = price_metrics(preds["actual_close"].to_numpy(), preds["predicted_price"].to_numpy(), preds["origin_close"].to_numpy())
    return {
        "mae": _r(m["mae"]),
        "rmse": _r(m["rmse"]),
        "mape": _r(m["mape"]),
        "r2": _r(m["r2"]),
        "directional_accuracy": _r(m["directional_accuracy"]),
        "n": int(m["n"]),
        "mape_excluded_near_zero": int(m["mape_excluded_near_zero"]),
    }
