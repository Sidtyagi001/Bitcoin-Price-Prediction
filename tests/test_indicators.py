"""Tests for technical indicators: correctness basics + strict causality (no look-ahead)."""
import numpy as np
import pandas as pd
import pytest

from features import indicators as ind


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(11)
    n = 260
    close = pd.Series(20000.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n))))
    open_ = close.shift(1).fillna(close.iloc[0]) * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, n)))
    volume = pd.Series(rng.lognormal(10, 0.3, n))
    log_ret = np.log(close / close.shift(1))
    return {"close": close, "open": open_, "high": high, "low": low, "volume": volume, "log_ret": log_ret}


# Each entry: (name, callable(series_dict) -> Series or DataFrame)
INDICATOR_CALLS = {
    "sma": lambda s: ind.sma(s["close"], 20),
    "ema": lambda s: ind.ema(s["close"], 12),
    "rsi": lambda s: ind.rsi(s["close"], 14),
    "macd": lambda s: ind.macd(s["close"]),
    "bollinger": lambda s: ind.bollinger(s["close"]),
    "true_range": lambda s: ind.true_range(s["high"], s["low"], s["close"]),
    "atr": lambda s: ind.atr(s["high"], s["low"], s["close"], 14),
    "rolling_volatility": lambda s: ind.rolling_volatility(s["log_ret"], 20),
    "momentum": lambda s: ind.momentum(s["close"], 10),
    "volume_sma_ratio": lambda s: ind.volume_sma_ratio(s["volume"], 20),
    "volume_zscore": lambda s: ind.volume_zscore(s["volume"], 20),
    "obv": lambda s: ind.obv(s["close"], s["volume"]),
    "obv_slope": lambda s: ind.obv_slope(s["close"], s["volume"], 10),
}


@pytest.mark.parametrize("name", sorted(INDICATOR_CALLS))
def test_indicator_is_causal_truncation_invariant(name, series):
    """Value at row t must be identical whether or not future rows exist (truncation test)."""
    full = INDICATOR_CALLS[name](series)
    k = 180
    cut = INDICATOR_CALLS[name]({key: val.iloc[:k] for key, val in series.items()})
    if isinstance(full, pd.DataFrame):
        pd.testing.assert_frame_equal(full.iloc[:k], cut, check_exact=False, rtol=1e-12, atol=1e-12)
    else:
        pd.testing.assert_series_equal(full.iloc[:k], cut, check_exact=False, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", sorted(INDICATOR_CALLS))
def test_indicator_changes_when_future_is_shocked(name, series):
    """Sanity check for the truncation test: shocking future rows must not affect the prefix."""
    k = 180
    shocked = {key: val.copy() for key, val in series.items()}
    for key in ("close", "high", "low", "volume"):
        shocked[key].iloc[k:] = shocked[key].iloc[k:] * 3.0
    shocked["log_ret"] = np.log(shocked["close"] / shocked["close"].shift(1))
    a = INDICATOR_CALLS[name](series)
    b = INDICATOR_CALLS[name](shocked)
    a_pre = a.iloc[:k].to_numpy() if isinstance(a, pd.DataFrame) else a.iloc[:k].to_numpy()
    b_pre = b.iloc[:k].to_numpy() if isinstance(b, pd.DataFrame) else b.iloc[:k].to_numpy()
    np.testing.assert_allclose(a_pre, b_pre, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_sma_ema_values(series):
    close = series["close"]
    assert ind.sma(close, 10).iloc[20] == pytest.approx(close.iloc[11:21].mean())
    assert ind.sma(close, 10).iloc[:9].isna().all()
    ema = ind.ema(close, 10)
    assert ema.iloc[:9].isna().all()
    assert np.isfinite(ema.iloc[-1])


def test_rsi_bounded_and_edge_cases():
    up = pd.Series(np.arange(1, 80, dtype=float))
    flat = pd.Series(np.full(80, 100.0))
    rsi_up = ind.rsi(up, 14)
    # Monotonic gains -> avg_loss == 0 -> RSI defined as 100.
    assert (rsi_up.dropna() == 100.0).all()
    rsi_flat = ind.rsi(flat, 14)
    assert (rsi_flat.dropna() == 50.0).all()


def test_rsi_range_on_random_walk(series):
    rsi = ind.rsi(series["close"], 14).dropna()
    assert rsi.between(0.0, 100.0).all()
    assert len(rsi) > 200


def test_bollinger_ordering_and_width(series):
    bb = ind.bollinger(series["close"], 20, 2.0).dropna()
    assert (bb["bb_upper"] >= bb["bb_mid"]).all()
    assert (bb["bb_mid"] >= bb["bb_lower"]).all()
    assert (bb["bb_width"] > 0).all()
    assert (bb["bb_pct_b"].between(-0.5, 1.5)).all()


def test_true_range_and_atr_positive(series):
    tr = ind.true_range(series["high"], series["low"], series["close"]).dropna()
    assert (tr >= 0).all()
    atr = ind.atr(series["high"], series["low"], series["close"], 14).dropna()
    assert (atr > 0).all()


def test_rolling_volatility_is_annualised(series):
    lr = series["log_ret"]
    vol = ind.rolling_volatility(lr, 30, periods_per_year=365).dropna()
    expected = lr.iloc[-30:].std(ddof=1) * np.sqrt(365)
    assert vol.iloc[-1] == pytest.approx(expected)


def test_obv_direction(series):
    close, volume = series["close"], series["volume"]
    o = ind.obv(close, volume)
    # A rising bar adds volume, a falling bar subtracts it.
    i = 100
    delta = o.iloc[i] - o.iloc[i - 1]
    expected = volume.iloc[i] if close.iloc[i] > close.iloc[i - 1] else -volume.iloc[i]
    if close.iloc[i] != close.iloc[i - 1]:
        assert delta == pytest.approx(expected)
