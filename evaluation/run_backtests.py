"""Walk-forward backtest runner (CLI + library).

Usage::

    python -m evaluation.run_backtests                       # all models, all horizons
    python -m evaluation.run_backtests --horizons 1 7 --models linear_regression xgboost
    python -m evaluation.run_backtests --baselines-only

Outputs
-------
``artifacts/reports/backtest_summary.json``        - metrics for every model/horizon + baselines
``artifacts/reports/backtest_predictions_h{h}.csv`` - per-origin predictions (used by the dashboard)
``artifacts/reports/backtest_comparison.csv``       - flat comparison table
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from config.logging_setup import get_logger
from config.registry import load_model_config
from config.settings import ensure_directories, get_settings
from evaluation.backtest import BacktestResult, WalkForwardBacktester
from features.builder import build_features
from models.registry import MODEL_REGISTRY, resolve_model_names

log = get_logger("evaluation.run_backtests")


@dataclass
class BacktestConfig:
    horizons: List[int] = field(default_factory=lambda: [1, 7, 30])
    models: List[str] = field(default_factory=lambda: ["all"])
    refresh_data: bool = False
    baselines_only: bool = False


def run_all_backtests(config: Optional[BacktestConfig] = None, market_data=None, engine=None) -> Dict[str, Any]:
    from market.engine import MarketDataEngine

    settings = ensure_directories()
    cfg_yaml = load_model_config()
    config = config or BacktestConfig()
    engine = engine or MarketDataEngine()
    md = market_data if market_data is not None else engine.get_history("1d", refresh=config.refresh_data)
    ff = build_features(md.frame, cfg_yaml.get("features"))
    horizons = [int(h) for h in (config.horizons or cfg_yaml.get("horizons", [1, 7, 30]))]
    model_names = [] if config.baselines_only else resolve_model_names(config.models)
    bt_cfg = cfg_yaml.get("backtest", {})

    summary_results: List[Dict[str, Any]] = []
    comparison_rows: List[Dict[str, Any]] = []
    all_pred_frames: List[pd.DataFrame] = []
    t_start = time.time()

    for horizon in horizons:
        tester = WalkForwardBacktester(ff, horizon)
        results: List[BacktestResult] = tester.run_baselines()
        for name in model_names:
            try:
                results.append(tester.run_model(name))
            except Exception as exc:  # keep the run alive if one model fails
                log.exception("Backtest failed for %s h=%d: %s", name, horizon, exc)
        for res in results:
            s = res.to_summary()
            summary_results.append(s)
            comparison_rows.append(
                {
                    "horizon": horizon,
                    "model": res.model,
                    "label": res.label,
                    "is_baseline": res.is_baseline,
                    "n_predictions": s["n_predictions"],
                    "n_refits": res.n_refits,
                    "rmse": res.metrics["rmse"],
                    "mae": res.metrics["mae"],
                    "mape": res.metrics["mape"],
                    "r2": res.metrics["r2"],
                    "directional_accuracy": res.metrics["directional_accuracy"],
                    "duration_s": s["duration_s"],
                }
            )
            p = res.predictions.copy()
            p.insert(0, "model", res.model)
            p.insert(1, "label", res.label)
            p.insert(2, "is_baseline", res.is_baseline)
            p.insert(3, "horizon", horizon)
            all_pred_frames.append(p)
        log.info("Horizon %d complete (%d series)", horizon, len(results))

    preds_all = pd.concat(all_pred_frames, ignore_index=True) if all_pred_frames else pd.DataFrame()
    summary = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "horizons": horizons,
            "models": model_names,
            "initial_train_fraction": float(bt_cfg.get("initial_train_fraction", 0.55)),
            "refit_every": int(bt_cfg.get("refit_every", 21)),
            "deep_refit_every": int(bt_cfg.get("deep_refit_every", 63)),
            "deep_epochs": int(bt_cfg.get("deep_epochs", 40)),
        },
        "data": {
            "symbol": md.symbol,
            "provider": md.provider,
            "provider_label": md.provider_label,
            "status": md.status,
            "fetched_at": md.fetched_at,
            "rows": md.rows,
            "first_bar": md.frame["timestamp"].iloc[0].strftime("%Y-%m-%d"),
            "last_bar": md.frame["timestamp"].iloc[-1].strftime("%Y-%m-%d"),
        },
        "duration_s": round(time.time() - t_start, 1),
        "results": summary_results,
    }
    reports = settings.reports_dir
    (reports / "backtest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(comparison_rows).to_csv(reports / "backtest_comparison.csv", index=False)
    if not preds_all.empty:
        for horizon, group in preds_all.groupby("horizon"):
            group.reset_index(drop=True).to_csv(reports / f"backtest_predictions_h{int(horizon)}.csv", index=False)
    log.info("Backtest report written to %s", reports / "backtest_summary.json")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    cfg = load_model_config()
    parser = argparse.ArgumentParser(description="Run walk-forward backtests against naive baselines.")
    parser.add_argument("--horizons", nargs="+", type=int, default=cfg.get("horizons", [1, 7, 30]))
    parser.add_argument("--models", nargs="+", default=["all"], help="Model names or 'all'. Options: " + ", ".join(MODEL_REGISTRY))
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--baselines-only", action="store_true")
    args = parser.parse_args(argv)
    summary = run_all_backtests(BacktestConfig(horizons=args.horizons, models=args.models, refresh_data=args.refresh_data, baselines_only=args.baselines_only))
    print(f"\nBacktests finished in {summary['duration_s']}s - {len(summary['results'])} series written to artifacts/reports/backtest_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
