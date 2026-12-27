"""Tests for evaluation.metrics - including the MAPE zero-value safeguard."""
import math

import numpy as np
import pytest

from evaluation import metrics as M


def test_mae_and_rmse_basic():
    y = [100.0, 200.0, 300.0]
    p = [110.0, 190.0, 300.0]
    assert M.mae(y, p) == pytest.approx((10 + 10 + 0) / 3)
    assert M.rmse(y, p) == pytest.approx(math.sqrt((100 + 100 + 0) / 3))


def test_empty_inputs_return_nan():
    assert math.isnan(M.mae([], []))
    assert math.isnan(M.rmse([], []))
    assert math.isnan(M.mape([], []))


def test_mape_excludes_near_zero_actuals_instead_of_inf():
    y = [0.0, 1e-12, 100.0, 200.0]
    p = [50.0, 50.0, 110.0, 180.0]
    value, cov = M.mape_with_coverage(y, p)
    # Only the two non-zero rows contribute: |10/100| and |20/200| -> 10% and 10%.
    assert value == pytest.approx(10.0)
    assert cov == {"valid": 2, "excluded_near_zero": 2}


def test_mape_all_near_zero_is_nan_not_inf():
    value, cov = M.mape_with_coverage([0.0, 0.0], [1.0, 2.0])
    assert math.isnan(value)
    assert cov["valid"] == 0 and cov["excluded_near_zero"] == 2


def test_mape_handles_negative_actuals_with_abs_denominator():
    assert M.mape([-100.0], [-90.0]) == pytest.approx(10.0)


def test_r2_perfect_fit_and_undefined_cases():
    y = [1.0, 2.0, 3.0]
    assert M.r2(y, y) == pytest.approx(1.0)
    assert M.r2(y, [0.0, 0.0, 0.0]) < 0.0
    assert math.isnan(M.r2([5.0], [5.0]))          # n < 2
    assert math.isnan(M.r2([5.0, 5.0, 5.0], [5.0, 5.0, 5.0]))  # constant target


def test_directional_accuracy_counts_flat_forecast_as_up():
    origin = [100.0, 100.0, 100.0, 100.0]
    actual = [110.0, 90.0, 105.0, 95.0]
    pred = [100.0, 100.0, 120.0, 80.0]
    # Row 0: flat prediction -> "up"; actual up -> correct.
    # Row 1: flat prediction -> "up"; actual down -> wrong.
    # Row 2: up/up -> correct. Row 3: down/down -> correct.
    assert M.directional_accuracy(actual, pred, origin) == pytest.approx(0.75)


def test_price_metrics_bundle_and_zero_reporting():
    m = M.price_metrics([0.0, 100.0, 200.0], [0.0, 110.0, 190.0], [90.0, 95.0, 205.0])
    assert m["n"] == 3
    assert m["mape_valid_rows"] == 2
    assert m["mape_excluded_near_zero"] == 1
    assert m["mape"] == pytest.approx(7.5)  # mean of |10/100| and |10/200|; the zero row is excluded
    assert m["mae"] == pytest.approx(20.0 / 3)
    assert 0.0 <= m["directional_accuracy"] <= 1.0


def test_safe_float_converts_nan_and_inf_to_none():
    assert M.safe_float(float("nan")) is None
    assert M.safe_float(float("inf")) is None
    assert M.safe_float(None) is None
    assert M.safe_float(1.23456789, 4) == pytest.approx(1.2346)


def test_metrics_are_numpy_safe():
    rng = np.random.default_rng(0)
    y = rng.lognormal(10, 0.2, 50)
    p = y * (1 + rng.normal(0, 0.02, 50))
    m = M.price_metrics(y, p, y)
    for key in ("mae", "rmse", "mape", "r2", "directional_accuracy"):
        assert np.isfinite(m[key])
