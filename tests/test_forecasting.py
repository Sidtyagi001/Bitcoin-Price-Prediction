"""Integration tests: training run -> artifacts -> inference -> ledger, on synthetic data.

The training run is module-scoped (one run shared by every test in this file) and
uses the fast config from ``conftest.write_fast_config``; artifacts go to a
temporary directory, never to the real ``artifacts/`` folder.
"""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import clear_config_caches, make_ohlcv, write_fast_config
from forecasting import tracker
from forecasting.predictor import forecast, forecast_many, get_model_record
from forecasting.trainer import TrainConfig, list_runs, load_manifest, train_models
from market.base import MarketData

ALL_MODELS = ("linear_regression", "random_forest", "xgboost", "lightgbm", "svr", "lstm", "gru", "nbeats")
DATA_META = {"symbol": "BTCUSDT", "provider": "synthetic", "provider_label": "Synthetic test data", "status": "live", "rows": 0}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """Module-scoped isolated artifacts dir + fast model config."""
    base = tmp_path_factory.mktemp("forecasting")
    art = base / "artifacts"
    cfg = write_fast_config(base / "models_test.yaml")
    mp = pytest.MonkeyPatch()
    mp.setenv("ARTIFACTS_DIR", str(art))
    mp.setenv("MODEL_CONFIG_PATH", str(cfg))
    clear_config_caches()
    yield {"artifacts": art, "ohlcv": make_ohlcv(420)}
    mp.undo()
    clear_config_caches()


@pytest.fixture(scope="module")
def run(env):
    ohlcv = env["ohlcv"]
    cfg = TrainConfig(horizons=[1, 7], models=["all"], run_id="testrun", seed=42, verbose=False)
    return train_models(ohlcv, dict(DATA_META, rows=len(ohlcv)), cfg)


def _md(ohlcv):
    return MarketData(
        frame=ohlcv,
        symbol="BTCUSDT",
        interval="1d",
        provider="synthetic",
        provider_label="Synthetic test data",
        fetched_at="2021-02-24T00:00:00Z",
        status="live",
    )


def test_training_produces_complete_manifest_and_artifacts(run, env):
    art = env["artifacts"]
    assert run["run_id"] == "testrun" and run["model_version"] == "testrun"
    assert len(run["models"]) == 16  # 8 models x 2 horizons
    assert {(r["model"], r["horizon"]) for r in run["models"]} == {(m, h) for m in ALL_MODELS for h in (1, 7)}

    run_dir = art / "models" / "testrun"
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "preprocessing.json").exists()
    assert (art / "models" / "latest.json").exists()
    assert (art / "reports" / "metrics_summary.csv").exists()

    summary = pd.read_csv(art / "reports" / "metrics_summary.csv")
    assert len(summary) == 16 * 3
    assert set(summary["split"]) == {"train", "validation", "test"}

    for rec in run["models"]:
        path = run_dir / rec["artifact"]
        assert path.exists() and path.stat().st_size > 0, rec["artifact"]
        assert rec["artifact_format"] == ("torch" if rec["kind"] == "sequence" else "joblib")
        assert rec["n_train"] > rec["n_validation"] > 0 and rec["n_test"] >= 5

        # Chronological split: origin dates are strictly ordered across splits (train < validation
        # < test), and each range runs forward in time. Ranges are [first origin, last target]:
        # for multi-day horizons the last train target naturally extends past the next split's
        # first origin, exactly as it did in the full-data training run.
        assert rec["train_range"][0] < rec["validation_range"][0] < rec["test_range"][0]
        assert rec["train_range"][0] < rec["train_range"][1]
        assert rec["validation_range"][0] < rec["validation_range"][1]
        assert rec["test_range"][0] < rec["test_range"][1]
        if rec["horizon"] == 1:
            assert rec["train_range"][1] <= rec["validation_range"][0]
            assert rec["validation_range"][1] <= rec["test_range"][0]

        # Metrics exist for all splits and are JSON-safe (float or None).
        for split in ("train", "validation", "test"):
            m = rec["metrics"][split]
            assert m["n"] > 0
            for key in ("mae", "rmse", "mape", "r2", "directional_accuracy"):
                assert key in m
                assert m[key] is None or np.isfinite(m[key])
            assert m["mae"] >= 0 and m["rmse"] >= 0
            if m["directional_accuracy"] is not None:
                assert 0.0 <= m["directional_accuracy"] <= 1.0
        assert rec["metrics"]["test"]["n"] == rec["n_test"]

        # Validation-calibrated interval is ordered, and the latest forecast is present.
        iv = rec["interval"]
        assert iv["low_q"] < iv["high_q"] and iv["coverage"] == 0.80
        latest = rec["latest"]
        assert latest is not None
        assert latest["predicted_price"] == pytest.approx(latest["origin_close"] * np.exp(latest["pred_log_return"]), rel=1e-5)

        # Tabular models report feature importance, sequence models do not pretend to.
        if rec["kind"] == "tabular" and rec["model"] != "svr":
            assert rec["feature_importance_available"] is True
            imp = rec["feature_importance"]
            assert 1 <= len(imp) <= 15  # manifest keeps the top-15 shares of the full (sum-to-1) importance
            vals = list(imp.values())
            assert vals == sorted(vals, reverse=True)
            assert all(v > 0 for v in vals)
            assert sum(vals) <= 1.0 + 1e-4
            assert list(imp)[0] in run["preprocessing"]["feature_names"]
        else:
            # SVR (kernel) and sequence models have no native feature importance; nothing is fabricated.
            assert rec["feature_importance"] == {}
            assert rec["feature_importance_available"] is False
        assert rec["timing"]["fit_full_s"] is not None and rec["timing"]["fit_full_s"] >= 0


def test_production_manifest_is_strict_json(run, env):
    raw = (env["artifacts"] / "models" / "testrun" / "manifest.json").read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    assert json.loads(raw)["run_id"] == "testrun"


def test_latest_manifest_and_list_runs(run):
    latest = load_manifest("latest")
    assert latest["run_id"] == "testrun"
    runs = list_runs()
    assert runs and runs[0]["run_id"] == "testrun"
    assert runs[0]["n_artifacts"] == 16
    assert set(runs[0]["horizons"]) == {1, 7}
    assert len(runs[0]["models"]) == 8
    with pytest.raises(FileNotFoundError):
        load_manifest("no-such-run")


def test_get_model_record_validates_availability(run):
    rec = get_model_record(run, "lstm", 7)
    assert rec["model"] == "lstm" and rec["horizon"] == 7
    with pytest.raises(KeyError):
        get_model_record(run, "lstm", 30)  # horizon 30 was not trained in this run


@pytest.mark.parametrize("model", ALL_MODELS)
def test_forecast_for_every_model_uses_latest_bar(run, env, model):
    ohlcv = env["ohlcv"]
    f = forecast(model, 1, manifest=run, market_data=_md(ohlcv))
    rec = get_model_record(run, model, 1)
    last_ts = ohlcv["timestamp"].iloc[-1]
    assert f.model == model and f.horizon == 1
    assert f.model_version == "testrun"
    assert f.origin_date == last_ts.strftime("%Y-%m-%d")
    assert f.origin_close == pytest.approx(float(ohlcv["close"].iloc[-1]), rel=1e-6)
    assert f.target_date == (last_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    assert f.predicted_price == pytest.approx(f.origin_close * np.exp(f.pred_log_return), rel=1e-4)
    assert f.expected_change_pct == pytest.approx((np.exp(f.pred_log_return) - 1) * 100.0, rel=1e-3)
    # Interval comes from the trained record's validation residuals and brackets the point forecast.
    assert f.interval_low < f.predicted_price < f.interval_high
    assert f.interval_low == pytest.approx(f.predicted_price * np.exp(rec["interval"]["low_q"]), rel=1e-4)
    assert f.interval_high == pytest.approx(f.predicted_price * np.exp(rec["interval"]["high_q"]), rel=1e-4)
    assert f.data_source == "Synthetic test data" and f.data_status == "live"
    assert f.warnings == []


def test_forecast_horizon_7_and_forecast_many(run, env):
    ohlcv = env["ohlcv"]
    out = forecast_many("gru", [1, 7, 30], manifest=run, market_data=_md(ohlcv))
    # Horizon 30 is not in this run: skipped with a warning, not fabricated.
    assert [f.horizon for f in out] == [1, 7]
    last_ts = ohlcv["timestamp"].iloc[-1]
    assert out[1].target_date == (last_ts + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    assert out[0].created_at.endswith("Z")


def test_forecast_warns_about_degraded_data(run, env):
    stale = _md(env["ohlcv"])
    stale.status = "stale_cache"
    stale.has_ohlc = False
    stale.missing_bars = 3
    f = forecast("linear_regression", 1, manifest=run, market_data=stale)
    joined = " | ".join(f.warnings)
    assert "stale cache" in joined
    assert "missing" in joined


def test_forecasts_roundtrip_through_ledger(run, env):
    md = _md(env["ohlcv"])
    for model in ("linear_regression", "lstm"):
        f = forecast(model, 1, manifest=run, market_data=md)
        row_id, created = tracker.record_forecast(f)
        assert created is True and row_id > 0
        again_id, created_again = tracker.record_forecast(f)
        assert created_again is False and again_id == row_id
    df = tracker.get_predictions()
    assert len(df) == 2
    assert set(df["status"]) == {"pending"}
    assert tracker.verify_chain() == (True, [])
