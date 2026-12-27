"""Inference: load persisted artifacts and generate forecasts from the latest data."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.logging_setup import get_logger
from config.settings import get_settings
from features.builder import build_features, latest_feature_row, latest_sequence
from market.base import MarketData
from models.registry import MODEL_REGISTRY

log = get_logger("forecasting.predictor")


@dataclass
class ForecastResult:
    model: str
    label: str
    model_version: str
    kind: str
    horizon: int
    origin_date: str
    origin_close: float
    target_date: str
    predicted_price: float
    expected_change_pct: float
    pred_log_return: float
    interval_low: float
    interval_high: float
    interval_coverage: float
    interval_basis: str
    created_at: str
    input_data_until: str
    data_source: str
    data_status: str
    data_fetched_at: str
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_model_record(manifest: Dict[str, Any], model: str, horizon: int) -> Dict[str, Any]:
    for rec in manifest.get("models", []):
        if rec["model"] == model and int(rec["horizon"]) == int(horizon):
            return rec
    available = sorted({(r["model"], r["horizon"]) for r in manifest.get("models", [])})
    raise KeyError(f"No trained artifact for model='{model}', horizon={horizon}. Available: {available}")


def load_trained_model(manifest: Dict[str, Any], record: Dict[str, Any]):
    """Load the persisted production model for a manifest record."""
    settings = get_settings()
    path: Path = settings.models_dir / manifest["run_id"] / record["artifact"]
    if not path.exists():
        raise FileNotFoundError(f"Model artifact missing: {path}. Re-run training (`python -m forecasting.train`).")
    if record["artifact_format"] == "torch":
        from models.deep import TorchSequenceForecaster

        return TorchSequenceForecaster.load(path)
    return MODEL_REGISTRY[record["model"]].load(path)


def forecast(
    model: str,
    horizon: int,
    *,
    manifest: Optional[Dict[str, Any]] = None,
    market_data: Optional[MarketData] = None,
    refresh_data: bool = False,
    engine=None,
    run_id: str = "latest",
) -> ForecastResult:
    """Generate one forecast for ``model`` at ``horizon`` days."""
    from forecasting.trainer import load_manifest
    from market.engine import MarketDataEngine

    manifest = manifest or load_manifest(run_id)
    record = get_model_record(manifest, model, horizon)
    if market_data is None:
        engine = engine or MarketDataEngine()
        market_data = engine.get_history("1d", refresh=refresh_data)
    md = market_data
    warnings: List[str] = []

    ff = build_features(md.frame, manifest["config"].get("features"))
    seq_len = int(manifest.get("config", {}).get("sequence_length", 30))
    trained_model = load_trained_model(manifest, record)

    if record["kind"] == "tabular":
        origin_ts, origin_close, vec = latest_feature_row(ff)
        pred_log = float(trained_model.predict(vec.reshape(1, -1))[0])
    else:
        origin_ts = pd.Timestamp(ff.frame["timestamp"].iloc[-1])
        origin_close = float(ff.frame["close"].iloc[-1])
        pred_log = float(trained_model.predict(latest_sequence(ff, seq_len).reshape(1, -1))[0])

    price = origin_close * float(np.exp(pred_log))
    iv = record.get("interval", {})
    low_q = float(iv.get("low_q", -0.05) or -0.05)
    high_q = float(iv.get("high_q", 0.05) or 0.05)
    target_ts = origin_ts + pd.Timedelta(days=int(horizon))

    # Data freshness warnings - never hide stale inputs.
    if md.status == "stale_cache":
        warnings.append("Market data came from a stale cache because all providers failed; forecasts may be based on old prices.")
    if md.status == "fallback":
        warnings.append(f"Primary data provider was unavailable; data served by fallback provider '{md.provider_label}'.")
    if not md.has_ohlc:
        warnings.append("Data provider does not supply open/high/low; OHLC-only features were excluded at training time.")
    if md.missing_bars:
        warnings.append(f"{md.missing_bars} bars are missing inside the cached history (kept as gaps).")

    return ForecastResult(
        model=record["model"],
        label=record["label"],
        model_version=manifest["run_id"],
        kind=record["kind"],
        horizon=int(horizon),
        origin_date=origin_ts.strftime("%Y-%m-%d"),
        origin_close=round(float(origin_close), 4),
        target_date=target_ts.strftime("%Y-%m-%d"),
        predicted_price=round(float(price), 4),
        expected_change_pct=round((float(np.exp(pred_log)) - 1.0) * 100.0, 4),
        pred_log_return=round(pred_log, 8),
        interval_low=round(float(price * np.exp(low_q)), 4),
        interval_high=round(float(price * np.exp(high_q)), 4),
        interval_coverage=float(iv.get("coverage", 0.8)),
        interval_basis=iv.get("basis", "empirical residual quantiles"),
        created_at=_now_iso(),
        input_data_until=origin_ts.strftime("%Y-%m-%d"),
        data_source=md.provider_label,
        data_status=md.status,
        data_fetched_at=md.fetched_at,
        warnings=warnings,
    )


def forecast_many(
    model: str,
    horizons: List[int],
    *,
    manifest: Optional[Dict[str, Any]] = None,
    market_data: Optional[MarketData] = None,
    refresh_data: bool = False,
    engine=None,
    run_id: str = "latest",
) -> List[ForecastResult]:
    """Generate forecasts for several horizons sharing one data snapshot."""
    from forecasting.trainer import load_manifest
    from market.engine import MarketDataEngine

    manifest = manifest or load_manifest(run_id)
    if market_data is None:
        engine = engine or MarketDataEngine()
        market_data = engine.get_history("1d", refresh=refresh_data)
    out: List[ForecastResult] = []
    for h in horizons:
        try:
            out.append(forecast(model, h, manifest=manifest, market_data=market_data))
        except KeyError as exc:
            log.warning("Skipping horizon %s for %s: %s", h, model, exc)
    return out
