"""Tests for the append-only prediction ledger (hash chain, resolution, tamper detection)."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from forecasting import tracker

pytestmark = pytest.mark.usefixtures("isolated_artifacts")


def _forecast(model="linear_regression", horizon=1, origin="2020-06-01", target="2020-06-02", origin_price=10000.0, predicted=10200.0, version="v1", **extra):
    base = {
        "model": model,
        "label": model.replace("_", " ").title(),
        "model_version": version,
        "horizon": horizon,
        "origin_date": origin,
        "target_date": target,
        "origin_close": origin_price,
        "predicted_price": predicted,
        "interval_low": predicted * 0.95,
        "interval_high": predicted * 1.05,
        "interval_coverage": 0.80,
        "interval_basis": "validation residual quantiles",
        "input_data_until": origin,
        "data_source": "test provider",
        "data_status": "live",
    }
    base.update(extra)
    return base


def _ohlcv(start="2020-01-01", periods=420, seed=7):
    rng = np.random.default_rng(seed)
    close = 10000.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, periods)))
    ts = pd.date_range(start=start, periods=periods, freq="D")
    return pd.DataFrame({"timestamp": ts, "open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": 100.0})


def _sql(statement, params=()):
    conn = sqlite3.connect(tracker.db_path())
    try:
        conn.execute(statement, params)
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Append-only behaviour
# ---------------------------------------------------------------------------
def test_empty_ledger_summary():
    s = tracker.summary()
    assert s["total"] == 0 and s["pending"] == 0 and s["resolved"] == 0
    assert s["mae"] is None and s["mape"] is None and s["directional_accuracy"] is None
    assert tracker.verify_chain() == (True, [])


def test_record_forecast_appends_and_deduplicates():
    id1, created1 = tracker.record_forecast(_forecast())
    assert created1 is True and id1 > 0
    # Same (model, version, horizon, origin) again -> ignored, existing id returned.
    id2, created2 = tracker.record_forecast(_forecast(predicted=99999.0))
    assert created2 is False and id2 == id1
    # A new model version or origin is a new row.
    _, created3 = tracker.record_forecast(_forecast(predicted=10300.0, version="v2"))
    _, created4 = tracker.record_forecast(_forecast(origin="2020-06-02", target="2020-06-03"))
    assert created3 and created4
    df = tracker.get_predictions()
    assert len(df) == 3
    assert df.loc[df["id"] == id1, "predicted_price"].iloc[0] == pytest.approx(10200.0)  # original never overwritten
    assert set(df["status"]) == {"pending"}


def test_hash_chain_links_consecutive_rows():
    for i in range(5):
        tracker.record_forecast(_forecast(model=f"m{i}", origin="2020-06-01", target="2020-06-02"))
    assert tracker.verify_chain() == (True, [])
    df = tracker.get_predictions().sort_values("id").reset_index(drop=True)
    assert df["prev_hash"].iloc[0] == tracker.GENESIS_HASH
    for i in range(1, len(df)):
        assert df["prev_hash"].iloc[i] == df["record_hash"].iloc[i - 1]
    assert df["record_hash"].nunique() == len(df)


def test_tampering_with_a_forecast_is_detected():
    id1, _ = tracker.record_forecast(_forecast(origin="2020-06-01", target="2020-06-02"))
    id2, _ = tracker.record_forecast(_forecast(origin="2020-06-02", target="2020-06-03"))
    id3, _ = tracker.record_forecast(_forecast(origin="2020-06-03", target="2020-06-04"))
    ok, broken = tracker.verify_chain()
    assert ok and broken == []

    # Silently editing a historical forecast must break the chain.
    _sql("UPDATE predictions SET predicted_price = predicted_price + 1 WHERE id = ?", (id1,))
    ok, broken = tracker.verify_chain()
    assert ok is False
    assert broken == [id1]  # the edited row no longer matches its own record_hash

    # A second scenario: deleting a middle row breaks the chain as well.
    id4, _ = tracker.record_forecast(_forecast(origin="2020-06-04", target="2020-06-05"))
    _sql("DELETE FROM predictions WHERE id = ?", (id2,))
    ok2, broken2 = tracker.verify_chain()
    assert ok2 is False and id3 in broken2


# ---------------------------------------------------------------------------
# Resolution against real OHLCV bars
# ---------------------------------------------------------------------------
def test_resolve_uses_exact_target_bar_and_never_touches_forecast_fields():
    ohlcv = _ohlcv()
    closes = pd.Series(ohlcv["close"].to_numpy(), index=ohlcv["timestamp"].dt.strftime("%Y-%m-%d"))
    origin_date, target_date = "2020-06-01", "2020-06-02"
    origin_price = float(closes[origin_date])
    predicted = origin_price * 1.05  # forecast of a 5% rise
    fid, _ = tracker.record_forecast(_forecast(origin=origin_date, target=target_date, origin_price=origin_price, predicted=predicted))
    before = tracker.get_predictions().set_index("id").loc[fid]

    res = tracker.resolve_predictions(ohlcv)
    assert res == {"resolved": 1, "pending": 0, "waiting_for_data": 0}

    row = tracker.get_predictions().set_index("id").loc[fid]
    actual = float(closes[target_date])
    assert row["status"] == "resolved"
    assert row["actual_price"] == pytest.approx(actual)
    assert row["actual_date"] == target_date
    assert row["abs_error"] == pytest.approx(abs(predicted - actual))
    assert row["pct_error"] == pytest.approx(100.0 * abs(predicted - actual) / actual)
    assert int(row["directional_correct"]) == int((predicted - origin_price >= 0) == (actual - origin_price >= 0))
    assert row["resolved_at"].endswith("Z")

    # The forecast itself is immutable: only outcome columns were filled in.
    for col in tracker.FORECAST_FIELDS + ("prev_hash", "record_hash"):
        assert row[col] == before[col], col
    # Resolving is not tampering: the chain stays intact.
    assert tracker.verify_chain() == (True, [])

    # Running resolution again does not double-resolve or change anything.
    assert tracker.resolve_predictions(ohlcv) == {"resolved": 0, "pending": 0, "waiting_for_data": 0}


def test_resolve_falls_back_to_next_available_bar_and_records_substitution():
    ohlcv = _ohlcv()
    # Remove the exact target bar -> the first bar AFTER the target is used, and recorded as such.
    missing = pd.Timestamp("2020-06-02")
    holed = ohlcv[ohlcv["timestamp"] != missing].reset_index(drop=True)
    fid, _ = tracker.record_forecast(_forecast(origin="2020-06-01", target="2020-06-02", origin_price=10000.0, predicted=10100.0))
    res = tracker.resolve_predictions(holed)
    assert res["resolved"] == 1
    row = tracker.get_predictions().set_index("id").loc[fid]
    assert row["actual_date"] == "2020-06-03"
    expected = float(holed.loc[holed["timestamp"] == pd.Timestamp("2020-06-03"), "close"].iloc[0])
    assert row["actual_price"] == pytest.approx(expected)


def test_pending_forecast_beyond_available_data_is_not_resolved():
    ohlcv = _ohlcv(periods=100)  # data ends 2020-04-09
    fid, _ = tracker.record_forecast(_forecast(origin="2020-06-01", target="2020-06-02"))
    res = tracker.resolve_predictions(ohlcv)
    assert res == {"resolved": 0, "pending": 1, "waiting_for_data": 1}
    row = tracker.get_predictions().set_index("id").loc[fid]
    assert row["status"] == "pending" and pd.isna(row["actual_price"])
    # Empty/missing OHLCV is a no-op, not a crash.
    assert tracker.resolve_predictions(pd.DataFrame())["resolved"] == 0


def test_summary_aggregates_resolved_rows_only():
    ohlcv = _ohlcv()
    fid1, _ = tracker.record_forecast(_forecast(origin="2020-06-01", target="2020-06-02", origin_price=10000.0, predicted=10100.0))
    fid2, _ = tracker.record_forecast(_forecast(model="random_forest", origin="2020-06-01", target="2020-06-02", origin_price=10000.0, predicted=9900.0))
    fid3, _ = tracker.record_forecast(_forecast(model="lstm", origin="2020-06-03", target="2030-01-01", origin_price=10000.0, predicted=12000.0))
    tracker.resolve_predictions(ohlcv)

    s = tracker.summary()
    assert s["total"] == 3 and s["resolved"] == 2 and s["pending"] == 1
    rows = tracker.get_predictions().set_index("id")
    assert rows.loc[fid3, "status"] == "pending"
    expected_mae = np.mean([rows.loc[fid1, "abs_error"], rows.loc[fid2, "abs_error"]])
    assert s["mae"] == pytest.approx(expected_mae)
    assert s["directional_accuracy"] == pytest.approx(np.mean([rows.loc[fid1, "directional_correct"], rows.loc[fid2, "directional_correct"]]))
    assert {r["model"] for r in s["by_model"]} == {"linear_regression", "random_forest"}
    assert s["by_horizon"] == [{"horizon": 1, "resolved": 2, "mae": pytest.approx(expected_mae), "mape": pytest.approx(s["mape"]), "directional_accuracy": pytest.approx(s["directional_accuracy"])}]
    # Only resolved rows feed the per-model leaderboard; a model with no outcomes yet is absent.
    assert "lstm" not in {r["model"] for r in s["by_model"]}


def test_get_predictions_for_filters_by_model_and_horizon():
    tracker.record_forecast(_forecast(model="lstm", horizon=7, target="2020-06-08"))
    tracker.record_forecast(_forecast(model="lstm", horizon=1))
    tracker.record_forecast(_forecast(model="gru", horizon=7, target="2020-06-08"))
    df = tracker.get_predictions_for("lstm", 7)
    assert len(df) == 1 and df["model"].iloc[0] == "lstm" and int(df["horizon"].iloc[0]) == 7
    assert len(tracker.get_predictions(status="pending")) == 3
    assert len(tracker.get_predictions(status="resolved")) == 0
