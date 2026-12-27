"""Tests for walk-forward backtesting: baselines, embargo (no look-ahead), report files."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import make_ohlcv
from features.builder import build_features
from evaluation.backtest import WalkForwardBacktester
from evaluation.run_backtests import BacktestConfig, run_all_backtests
from market.base import MarketData

pytestmark = pytest.mark.usefixtures("fast_model_config")


def _bt(ohlcv, horizon=1, **kw):
    ff = build_features(ohlcv)
    defaults = dict(initial_train_fraction=0.60, refit_every=25, deep_refit_every=25, seq_len=10, seed=42)
    defaults.update(kw)
    return WalkForwardBacktester(ff, horizon, **defaults)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def test_baselines_share_origins_and_naive_equals_last_price(ohlcv):
    bt = _bt(ohlcv, horizon=1)
    results = {r.model: r for r in bt.run_baselines()}
    assert set(results) == {"naive", "drift", "linear_trend"}
    n_expected = bt.n - bt.start
    for name, res in results.items():
        assert res.is_baseline is True
        assert len(res.predictions) == n_expected
        assert res.to_summary()["n_predictions"] == n_expected
        assert res.predictions["origin_date"].is_monotonic_increasing
        assert (res.predictions["target_date"] > res.predictions["origin_date"]).all()
        assert (res.predictions["predicted_price"] > 0).all()
        for key in ("mae", "rmse", "mape", "r2", "directional_accuracy"):
            assert res.metrics[key] is not None and np.isfinite(res.metrics[key])
        assert 0.0 <= res.metrics["directional_accuracy"] <= 1.0

    # Naive baseline predicts exactly the origin close (the random-walk benchmark).
    naive = results["naive"].predictions
    np.testing.assert_allclose(naive["predicted_price"], naive["origin_close"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(naive["actual_log_return"], np.log(naive["actual_close"] / naive["origin_close"]), rtol=1e-12)

    # Baselines use the same origins as each other and as every model.
    for name in ("drift", "linear_trend"):
        assert results[name].predictions["origin_date"].equals(naive["origin_date"])
        assert results[name].predictions["target_date"].equals(naive["target_date"])


def test_drift_baseline_uses_only_past_returns(ohlcv):
    bt = _bt(ohlcv, horizon=3)
    drift = {r.model: r for r in bt.run_baselines()}["drift"].predictions
    frame = bt.ff.frame
    log_ret = frame["log_ret"].to_numpy(dtype=float)
    for i in (0, len(drift) // 2, len(drift) - 1):
        t_pos = int(bt.sup.origin_index[bt.start + i])
        mu = float(np.nanmean(log_ret[1 : t_pos + 1]))
        expected = float(drift["origin_close"].iloc[i]) * np.exp(mu * 3)
        assert drift["predicted_price"].iloc[i] == pytest.approx(expected, rel=1e-12)


def test_target_dates_are_exactly_h_bars_ahead(ohlcv):
    for h in (1, 7, 30):
        bt = _bt(ohlcv, horizon=h)
        months = (bt.sup.meta["target_date"] - bt.sup.meta["origin_date"]).dt.days
        assert (months == h).all()
        # Every origin is scored against a bar that exists in the data (never extrapolated).
        assert bt.sup.meta["target_date"].max() <= bt.ff.frame["timestamp"].max()


def test_too_few_samples_raises():
    """A series with only a handful of usable origins is rejected instead of producing a fake walk-forward run."""
    tiny = make_ohlcv(72)  # after indicator warm-up only a few supervised rows remain
    with pytest.raises(ValueError):
        WalkForwardBacktester(build_features(tiny), 1, initial_train_fraction=0.55, seq_len=10)


# ---------------------------------------------------------------------------
# Walk-forward model runs (no look-ahead)
# ---------------------------------------------------------------------------
def test_linear_model_walk_forward_refit_schedule(ohlcv):
    bt = _bt(ohlcv, horizon=1, refit_every=25)
    res = bt.run_model("linear_regression")
    n_expected = bt.n - bt.start
    assert len(res.predictions) == n_expected
    assert res.n_refits == int(np.ceil(n_expected / 25))
    assert res.is_baseline is False
    assert res.label == "Linear Regression"
    # Predictions exist for every origin after the initial training window, in order.
    assert (res.predictions["origin_date"] >= bt.sup.meta["origin_date"].iloc[bt.start]).all()
    assert res.predictions["fold"].nunique() == res.n_refits
    assert res.metrics["n"] == n_expected
    assert (res.predictions["predicted_price"] > 0).all()
    assert np.isfinite(res.predictions["pred_log_return"]).all()


def test_unknown_model_raises(ohlcv):
    with pytest.raises(KeyError):
        _bt(ohlcv).run_model("mystery_model")


def test_predictions_do_not_depend_on_data_after_the_origin(ohlcv):
    """Embargo test: scaling every price AFTER origin k must not change any prediction up to k."""
    horizon = 1
    refit_every = 10
    base_bt = _bt(ohlcv, horizon=horizon, refit_every=refit_every)
    k_sup = base_bt.start + 18                       # supervised index of the last untouched origin
    cutoff_frame_pos = int(base_bt.sup.origin_index[k_sup])  # frame position of that origin

    shocked = ohlcv.copy()
    for col in ("open", "high", "low", "close"):
        shocked.loc[cutoff_frame_pos + 1 :, col] = shocked.loc[cutoff_frame_pos + 1 :, col] * 2.0
    shocked_bt = _bt(shocked, horizon=horizon, refit_every=refit_every)

    # Both runs share the same origins and inputs up to and including origin k_sup, and the
    # same *known outcomes* for every training row whose target lies on or before the cutoff.
    # (The outcome of origin k_sup itself lands after the cutoff, so it is the first one that differs.)
    assert base_bt.sup.origin_index[: k_sup + 1].tolist() == shocked_bt.sup.origin_index[: k_sup + 1].tolist()
    np.testing.assert_allclose(base_bt.sup.X[: k_sup + 1], shocked_bt.sup.X[: k_sup + 1], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(base_bt.sup.y[:k_sup], shocked_bt.sup.y[:k_sup], rtol=1e-12, atol=1e-14)
    assert base_bt.sup.y[k_sup] != pytest.approx(shocked_bt.sup.y[k_sup], rel=1e-6)

    for runner in (lambda bt: bt.run_model("linear_regression", refit_every=refit_every), lambda bt: _baseline(bt, "linear_trend")):
        a = runner(base_bt).predictions
        b = runner(shocked_bt).predictions
        # Origins up to and including the cutoff: predictions are bit-for-bit identical.
        np.testing.assert_allclose(a["predicted_price"].iloc[: k_sup + 1 - base_bt.start], b["predicted_price"].iloc[: k_sup + 1 - base_bt.start], rtol=1e-10, atol=1e-8)
        # Later origins DO change, proving the shock was real (the test is not vacuous).
        assert not np.allclose(a["predicted_price"].iloc[-10:], b["predicted_price"].iloc[-10:], rtol=1e-6)


def _baseline(bt, name):
    return {r.model: r for r in bt.run_baselines()}[name]


def test_horizon_7_embargo_ignores_unknown_outcomes(ohlcv):
    """For horizon h, a refit at origin p may only train on rows whose target is <= p."""
    h = 7
    bt = _bt(ohlcv, horizon=h, refit_every=15)
    res = bt.run_model("linear_regression")
    # If the embargo were missing, the last h training rows would peek at unknown future bars.
    # Verify directly: the first refit trains on sup rows [0 .. start - h].
    first_origin_pos = int(bt.sup.origin_index[bt.start])
    last_train_target_pos = int(bt.sup.origin_index[bt.start - h]) + h
    assert last_train_target_pos == first_origin_pos
    assert bt.sup.meta["target_date"].iloc[bt.start - h] == bt.sup.meta["origin_date"].iloc[bt.start]
    assert len(res.predictions) == bt.n - bt.start


def test_deep_model_walk_forward_runs(ohlcv):
    bt = _bt(ohlcv, horizon=1, deep_refit_every=40)
    res = bt.run_model("lstm", params={"epochs": 2, "hidden_size": 8, "batch_size": 32}, refit_every=40)
    assert len(res.predictions) == bt.n - bt.start
    assert res.n_refits == int(np.ceil((bt.n - bt.start) / 40))
    assert np.isfinite(res.predictions["predicted_price"]).all()
    assert res.metrics["rmse"] is not None


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------
def test_run_all_backtests_writes_consistent_reports(isolated_artifacts, ohlcv):
    md = MarketData(
        frame=ohlcv, symbol="BTCUSDT", interval="1d", provider="synthetic", provider_label="Synthetic test data",
        fetched_at="2021-02-24T00:00:00Z", status="live",
    )
    cfg = BacktestConfig(horizons=[1, 7], models=["linear_regression"], baselines_only=False)
    summary = run_all_backtests(cfg, market_data=md)

    reports = isolated_artifacts / "reports"
    on_disk = json.loads((reports / "backtest_summary.json").read_text(encoding="utf-8"))
    assert on_disk["created_at"] == summary["created_at"]
    assert on_disk["data"]["provider"] == "synthetic"
    assert on_disk["config"]["horizons"] == [1, 7]
    # 3 baselines + 1 model per horizon.
    assert len(on_disk["results"]) == 8
    for h in (1, 7):
        names = [r["model"] for r in on_disk["results"] if r["horizon"] == h]
        assert names == ["naive", "drift", "linear_trend", "linear_regression"]

    comp = pd.read_csv(reports / "backtest_comparison.csv")
    assert len(comp) == 8
    assert set(comp.columns) >= {"horizon", "model", "label", "is_baseline", "n_predictions", "rmse", "mae", "mape", "r2", "directional_accuracy"}
    assert comp.loc[comp["model"] == "naive", "is_baseline"].all()

    for h in (1, 7):
        preds = pd.read_csv(reports / f"backtest_predictions_h{h}.csv")
        assert set(preds["model"]) == {"naive", "drift", "linear_trend", "linear_regression"}
        assert set(preds["horizon"]) == {h}
        # Every series was scored on the exact same origins.
        counts = preds.groupby("model")["origin_date"].nunique()
        assert counts.nunique() == 1
        assert np.allclose(preds["abs_error"], (preds["predicted_price"] - preds["actual_close"]).abs())
    # No stray horizon files (h=30 was not requested).
    assert not (reports / "backtest_predictions_h30.csv").exists()


def test_baselines_only_mode_writes_three_series_per_horizon(isolated_artifacts, ohlcv):
    md = MarketData(
        frame=ohlcv, symbol="BTCUSDT", interval="1d", provider="synthetic", provider_label="Synthetic test data",
        fetched_at="2021-02-24T00:00:00Z", status="live",
    )
    summary = run_all_backtests(BacktestConfig(horizons=[1], models=["linear_regression"], baselines_only=True), market_data=md)
    assert [r["model"] for r in summary["results"]] == ["naive", "drift", "linear_trend"]
    assert summary["config"]["models"] == []
