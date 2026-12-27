"""Training pipeline: chronological split, evaluation, interval calibration, persistence.

For every (model, horizon) pair the trainer:

1. Fits an **evaluation model** on the training split only.
2. Scores it on the untouched validation and test splits (USD price space).
3. Calibrates an empirical 80% prediction interval from validation residuals.
4. Refits a **production model** on all available history and stores it under
   ``artifacts/models/<run_id>/`` together with a JSON manifest.

Run from the command line::

    python -m forecasting.train --horizons 1 7 30 --models all
    python -m forecasting.train --refresh-data            # refresh OHLCV first
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.logging_setup import get_logger
from config.registry import load_model_config, model_label
from config.settings import ensure_directories, get_settings
from evaluation.metrics import price_metrics, safe_float
from features.builder import (
    FeatureFrame,
    align_sequences_to_supervised,
    build_features,
    latest_feature_row,
    latest_sequence,
    make_sequences,
    make_supervised,
)
from market.base import MarketData
from models.registry import MODEL_REGISTRY, create_model, resolve_model_names
from preprocessing.pipeline import chronological_split

log = get_logger("forecasting.trainer")

INTERVAL_COVERAGE = 0.80


@dataclass
class TrainConfig:
    horizons: List[int] = field(default_factory=lambda: [1, 7, 30])
    models: List[str] = field(default_factory=lambda: ["all"])
    seed: Optional[int] = None
    run_id: Optional[str] = None
    refresh_data: bool = False
    verbose: bool = True


def _r(x: Any, digits: int = 6) -> Optional[float]:
    return safe_float(x, digits)


def git_short_hash() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=get_settings().base_dir, capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def _price_eval(meta: pd.DataFrame, pred_log: np.ndarray) -> Dict[str, Any]:
    origin = meta["origin_close"].to_numpy(dtype=float)
    actual = meta["target_close"].to_numpy(dtype=float)
    pred_price = origin * np.exp(np.asarray(pred_log, dtype=float))
    m = price_metrics(actual, pred_price, origin)
    return {
        "mae": _r(m["mae"]),
        "rmse": _r(m["rmse"]),
        "mape": _r(m["mape"]),
        "r2": _r(m["r2"]),
        "directional_accuracy": _r(m["directional_accuracy"]),
        "n": int(m["n"]),
        "mape_excluded_near_zero": int(m["mape_excluded_near_zero"]),
    }


def _round_importance(imp: Optional[Dict[str, float]], top: int = 15) -> Dict[str, float]:
    if not imp:
        return {}
    return {k: round(float(v), 6) for k, v in list(imp.items())[:top]}


def train_models(ohlcv: pd.DataFrame, data_meta: Dict[str, Any], config: Optional[TrainConfig] = None) -> Dict[str, Any]:
    """Train all requested models and return the manifest dictionary."""
    settings = ensure_directories()
    cfg = load_model_config()
    config = config or TrainConfig()
    seed = int(config.seed if config.seed is not None else cfg.get("seed", 42))
    horizons = [int(h) for h in (config.horizons or cfg.get("horizons", [1, 7, 30]))]
    model_names = resolve_model_names(config.models)
    run_id = config.run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = settings.models_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    splits_cfg = cfg.get("splits", {"train": 0.70, "validation": 0.15, "test": 0.15})
    feature_cfg = cfg.get("features", {})
    seq_len = int(feature_cfg.get("sequence_length", 30))

    ff: FeatureFrame = build_features(ohlcv, feature_cfg)
    results: List[Dict[str, Any]] = []

    for horizon in horizons:
        sup = make_supervised(ff, horizon)
        seq_all, seq_meta = make_sequences(ff, horizon, seq_len)
        seq = align_sequences_to_supervised(seq_meta, seq_all.windows, sup)
        split = chronological_split(len(sup), float(splits_cfg["train"]), float(splits_cfg["validation"]))
        tr, va, te = split.train, split.validation, split.test

        def _range(idx: np.ndarray) -> Optional[List[str]]:
            if len(idx) == 0:
                return None
            return [sup.meta["origin_date"].iloc[idx[0]].strftime("%Y-%m-%d"), sup.meta["target_date"].iloc[idx[-1]].strftime("%Y-%m-%d")]

        for name in model_names:
            kind = MODEL_REGISTRY[name].kind
            label = model_label(name)
            X = sup.X if kind == "tabular" else seq.windows
            if len(tr) < 30 or len(va) < 5 or len(te) < 5:
                log.warning("Skipping %s h=%d: split too small (train=%d val=%d test=%d)", name, horizon, len(tr), len(va), len(te))
                continue
            t0 = time.perf_counter()
            eval_model = create_model(name, seed=seed)
            if kind == "tabular":
                eval_model.feature_names_ = list(sup.feature_names)
            eval_model.fit(X[tr], sup.y[tr])
            fit_train_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            pred_tr = eval_model.predict(X[tr])
            pred_va = eval_model.predict(X[va])
            pred_te = eval_model.predict(X[te])
            predict_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(tr) + len(va) + len(te))

            metrics = {
                "train": _price_eval(sup.meta.iloc[tr].reset_index(drop=True), pred_tr),
                "validation": _price_eval(sup.meta.iloc[va].reset_index(drop=True), pred_va),
                "test": _price_eval(sup.meta.iloc[te].reset_index(drop=True), pred_te),
            }

            # Empirical prediction interval from validation residuals (log-return space).
            residuals = sup.y[va] - pred_va
            q_low, q_high = np.quantile(residuals, [(1 - INTERVAL_COVERAGE) / 2, 1 - (1 - INTERVAL_COVERAGE) / 2])
            interval = {
                "coverage": INTERVAL_COVERAGE,
                "low_q": _r(q_low, 8),
                "high_q": _r(q_high, 8),
                "residual_std": _r(float(np.std(residuals, ddof=1)), 8),
                "basis": "empirical 10th/90th percentiles of validation-split log-return residuals (evaluation model)",
            }

            # Production model refit on all history for future forecasts.
            t0 = time.perf_counter()
            prod = create_model(name, seed=seed)
            if kind == "tabular":
                prod.feature_names_ = list(sup.feature_names)
            prod.fit(X, sup.y)
            fit_full_s = time.perf_counter() - t0
            ext = ".pt" if kind == "sequence" else ".joblib"
            artifact_name = f"{name}_h{horizon}{ext}"
            prod.save(run_dir / artifact_name)

            # Latest forecast from the newest complete bar.
            try:
                if kind == "tabular":
                    origin_ts, origin_close, vec = latest_feature_row(ff)
                    pred_log_latest = float(prod.predict(vec.reshape(1, -1))[0])
                else:
                    origin_ts = pd.Timestamp(ff.frame["timestamp"].iloc[-1])
                    origin_close = float(ff.frame["close"].iloc[-1])
                    pred_log_latest = float(prod.predict(latest_sequence(ff, seq_len).reshape(1, -1))[0])
                latest = {
                    "origin_date": origin_ts.strftime("%Y-%m-%d"),
                    "origin_close": _r(origin_close, 4),
                    "pred_log_return": _r(pred_log_latest, 8),
                    "predicted_price": _r(origin_close * float(np.exp(pred_log_latest)), 4),
                    "expected_change_pct": _r((float(np.exp(pred_log_latest)) - 1.0) * 100.0, 4),
                    "target_date": (origin_ts + pd.Timedelta(days=horizon)).strftime("%Y-%m-%d"),
                }
            except Exception as exc:  # pragma: no cover - diagnostic only
                log.warning("Could not compute latest forecast for %s h=%d: %s", name, horizon, exc)
                latest = None

            record = {
                "model": name,
                "label": label,
                "kind": kind,
                "horizon": horizon,
                "artifact": artifact_name,
                "artifact_format": "torch" if ext == ".pt" else "joblib",
                "params": prod.params,
                "seed": seed,
                "n_train": int(len(tr)),
                "n_validation": int(len(va)),
                "n_test": int(len(te)),
                "train_range": _range(tr),
                "validation_range": _range(va),
                "test_range": _range(te),
                "metrics": metrics,
                "timing": {"fit_train_s": _r(fit_train_s, 3), "fit_full_s": _r(fit_full_s, 3), "predict_ms_per_row": _r(predict_ms, 4)},
                "feature_importance": _round_importance(prod.feature_importance()) if kind == "tabular" else {},
                "feature_importance_available": bool(kind == "tabular" and prod.feature_importance()),
                "interval": interval,
                "latest": latest,
                "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            results.append(record)
            log.info(
                "Trained %-18s h=%-2d | test RMSE=%9.2f MAE=%8.2f MAPE=%6.2f%% R2=%+.3f dir=%.3f | fit %.2fs",
                name, horizon, metrics["test"]["rmse"], metrics["test"]["mae"], metrics["test"]["mape"] or float("nan"),
                metrics["test"]["r2"] if metrics["test"]["r2"] is not None else float("nan"),
                metrics["test"]["directional_accuracy"] or float("nan"), fit_train_s,
            )

    if not results:
        raise RuntimeError("No models were trained - check the dataset size and configuration")

    manifest: Dict[str, Any] = {
        "run_id": run_id,
        "model_version": run_id,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_version": git_short_hash(),
        "data": data_meta,
        "config": {
            "splits": splits_cfg,
            "features": feature_cfg,
            "horizons": horizons,
            "seed": seed,
            "sequence_length": seq_len,
            "models": model_names,
        },
        "preprocessing": {
            "feature_names": list(ff.feature_names),
            "has_ohlc": ff.has_ohlc,
            "sequence_length": seq_len,
            "target": "forward log return: log(close[t+h] / close[t])",
            "prediction_rule": "predicted_price[t+h] = close[t] * exp(predicted_log_return)",
            "tabular_scaling": "StandardScaler fitted inside each sklearn Pipeline (linear_regression, svr)",
            "sequence_scaling": "global mean/std of training windows stored inside each .pt artifact",
            "interval": "predicted_price * exp([low_q, high_q]) from validation residuals",
        },
        "models": results,
    }

    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "preprocessing.json").write_text(json.dumps(manifest["preprocessing"], indent=2), encoding="utf-8")
    (settings.models_dir / "latest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_reports(manifest)
    log.info("Training run %s finished: %d model/horizon artifacts saved to %s", run_id, len(results), run_dir)
    return manifest


def _write_reports(manifest: Dict[str, Any]) -> None:
    settings = get_settings()
    rows = []
    for rec in manifest["models"]:
        for split_name in ("train", "validation", "test"):
            m = rec["metrics"][split_name]
            rows.append(
                {
                    "run_id": manifest["run_id"],
                    "model": rec["model"],
                    "label": rec["label"],
                    "horizon": rec["horizon"],
                    "split": split_name,
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "mape": m["mape"],
                    "r2": m["r2"],
                    "directional_accuracy": m["directional_accuracy"],
                    "n": m["n"],
                    "fit_train_s": rec["timing"]["fit_train_s"],
                    "predict_ms_per_row": rec["timing"]["predict_ms_per_row"],
                }
            )
    pd.DataFrame(rows).to_csv(settings.reports_dir / "metrics_summary.csv", index=False)


def run_training(config: Optional[TrainConfig] = None, engine=None) -> Dict[str, Any]:
    """Fetch (or load cached) daily OHLCV data and train models."""
    from market.engine import MarketDataEngine

    config = config or TrainConfig()
    engine = engine or MarketDataEngine()
    md: MarketData = engine.get_history("1d", refresh=config.refresh_data)
    data_meta = {
        "symbol": md.symbol,
        "provider": md.provider,
        "provider_label": md.provider_label,
        "status": md.status,
        "fetched_at": md.fetched_at,
        "rows": md.rows,
        "first_bar": md.frame["timestamp"].iloc[0].strftime("%Y-%m-%d"),
        "last_bar": md.frame["timestamp"].iloc[-1].strftime("%Y-%m-%d"),
        "has_ohlc": md.has_ohlc,
        "missing_bars": md.missing_bars,
        "warnings": md.warnings,
        "interval": md.interval,
    }
    return train_models(md.frame, data_meta, config)


def load_manifest(run_id: str = "latest") -> Dict[str, Any]:
    """Load a training manifest ('latest' or a specific run id)."""
    settings = get_settings()
    path = settings.models_dir / "latest.json" if run_id == "latest" else settings.models_dir / run_id / "manifest.json"
    if not path.exists():
        raise FileNotFoundError("No trained model manifest found. Run `python -m forecasting.train` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def list_runs() -> List[Dict[str, Any]]:
    """Summarise every training run stored on disk (newest first)."""
    settings = get_settings()
    runs = []
    if not settings.models_dir.exists():
        return runs
    for d in settings.models_dir.iterdir():
        mp = d / "manifest.json"
        if d.is_dir() and mp.exists():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                runs.append({"run_id": m["run_id"], "created_at": m["created_at"], "models": sorted({r["model"] for r in m["models"]}), "horizons": m["config"]["horizons"], "n_artifacts": len(m["models"])})
            except Exception:
                continue
    return sorted(runs, key=lambda r: r["created_at"], reverse=True)


def main(argv: Optional[List[str]] = None) -> int:
    cfg = load_model_config()
    parser = argparse.ArgumentParser(description="Train Bitcoin forecasting models (chronological split, no leakage).")
    parser.add_argument("--horizons", nargs="+", type=int, default=cfg.get("horizons", [1, 7, 30]))
    parser.add_argument("--models", nargs="+", default=["all"], help="Model names or 'all'. Options: " + ", ".join(MODEL_REGISTRY))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--refresh-data", action="store_true", help="Force a fresh OHLCV download instead of the cache")
    args = parser.parse_args(argv)
    manifest = run_training(TrainConfig(horizons=args.horizons, models=args.models, seed=args.seed, run_id=args.run_id, refresh_data=args.refresh_data))
    print(f"\nRun {manifest['run_id']} complete - {len(manifest['models'])} artifacts. Manifest: artifacts/models/{manifest['run_id']}/manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
