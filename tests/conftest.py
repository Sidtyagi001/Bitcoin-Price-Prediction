"""Shared pytest fixtures: isolated artifact directories and deterministic synthetic data.

Every test that writes artifacts uses ``isolated_artifacts`` so the real
``artifacts/`` folder (trained models, ledger, reports) is never touched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def clear_config_caches() -> None:
    """Drop cached settings / model config after environment overrides change."""
    from config.registry import load_model_config
    from config.settings import get_settings

    get_settings.cache_clear()
    load_model_config.cache_clear()


def write_fast_config(path: Path) -> Path:
    """Write ``config/models.yaml`` with tiny training budgets for fast integration tests."""
    src = REPO_ROOT / "config" / "models.yaml"
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    cfg["features"]["sequence_length"] = 10
    for name in ("lstm", "gru", "nbeats"):
        cfg["models"][name]["params"].update({"epochs": 2, "patience": 2, "batch_size": 32, "hidden_size": 8})
    cfg["models"]["random_forest"]["params"].update({"n_estimators": 25, "max_depth": 4})
    cfg["models"]["xgboost"]["params"]["n_estimators"] = 25
    cfg["models"]["lightgbm"]["params"]["n_estimators"] = 25
    cfg["backtest"].update({"deep_epochs": 2, "refit_every": 40, "deep_refit_every": 80})
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture()
def isolated_artifacts(tmp_path, monkeypatch):
    """Redirect artifacts/ to a temporary directory and reset cached settings."""
    art = tmp_path / "artifacts"
    monkeypatch.setenv("ARTIFACTS_DIR", str(art))
    clear_config_caches()
    yield art
    clear_config_caches()


@pytest.fixture()
def fast_model_config(tmp_path, monkeypatch):
    """Tiny deep-learning / tree budgets so integration tests finish in seconds."""
    path = write_fast_config(tmp_path / "models_test.yaml")
    monkeypatch.setenv("MODEL_CONFIG_PATH", str(path))
    clear_config_caches()
    yield path
    clear_config_caches()


def make_ohlcv(
    n: int = 420,
    *,
    start: str = "2020-01-01",
    seed: int = 7,
    start_price: float = 9000.0,
    drift: float = 0.0008,
    vol: float = 0.025,
) -> pd.DataFrame:
    """Deterministic synthetic daily OHLCV frame with internally consistent candles."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    close = start_price * np.exp(np.cumsum(rets))
    prev_close = np.r_[start_price, close[:-1]]
    open_ = prev_close * (1.0 + rng.normal(0.0, 0.003, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, n)))
    volume = rng.lognormal(mean=10.0, sigma=0.4, size=n)
    ts = pd.date_range(start=start, periods=n, freq="D")
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": volume})


@pytest.fixture()
def ohlcv() -> pd.DataFrame:
    return make_ohlcv(420)
