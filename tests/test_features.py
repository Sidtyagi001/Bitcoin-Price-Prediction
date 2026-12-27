"""Tests for feature engineering and chronological splitting (leakage-focused)."""
import numpy as np
import pandas as pd
import pytest

from features.builder import (
    align_sequences_to_supervised,
    build_features,
    latest_feature_row,
    latest_sequence,
    make_sequences,
    make_supervised,
)
from preprocessing.pipeline import chronological_split


def test_build_features_schema_and_no_all_nan_columns(ohlcv):
    ff = build_features(ohlcv)
    assert ff.has_ohlc is True
    assert len(ff) == len(ohlcv)
    assert ff.frame["timestamp"].is_monotonic_increasing
    assert len(ff.feature_names) >= 25
    # Columns that are entirely NaN are dropped; the leading warm-up rows are NaN by design.
    for col in ff.feature_names:
        assert ff.frame[col].notna().any(), col
    last = ff.frame.iloc[-1]
    assert not last[ff.feature_names].isna().any()


def test_build_features_is_causal_truncation_invariant(ohlcv):
    """Features at row t must be identical when computed on data truncated at t."""
    full = build_features(ohlcv)
    for k in (150, 260, 380):
        part = build_features(ohlcv.iloc[:k])
        assert part.feature_names == full.feature_names
        pd.testing.assert_frame_equal(
            part.frame.reset_index(drop=True),
            full.frame.iloc[:k].reset_index(drop=True),
            check_exact=False,
            rtol=1e-10,
            atol=1e-12,
        )


def test_build_features_future_shock_does_not_touch_past(ohlcv):
    k = 300
    shocked = ohlcv.copy()
    for col in ("open", "high", "low", "close"):
        shocked.loc[k:, col] = shocked.loc[k:, col] * 4.0
    a = build_features(ohlcv).frame.iloc[:k][lambda d: [c for c in d.columns if c not in ("timestamp", "close")]]
    b = build_features(shocked).frame.iloc[:k][lambda d: [c for c in d.columns if c not in ("timestamp", "close")]]
    np.testing.assert_allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), rtol=1e-10, atol=1e-12, equal_nan=True)


def test_missing_ohlc_omits_ohlc_features_without_fabricating(ohlcv):
    close_only = ohlcv.copy()
    for col in ("open", "high", "low"):
        close_only[col] = np.nan
    ff = build_features(close_only)
    assert ff.has_ohlc is False
    for ohlc_col in ("atr_14_pct", "hl_range", "oc_return", "co_gap"):
        assert ohlc_col not in ff.feature_names
    # Price/volume features are still present.
    assert "rsi_14" in ff.feature_names
    assert not ff.frame.iloc[-1][ff.feature_names].isna().any()


@pytest.mark.parametrize("horizon", [1, 7, 30])
def test_make_supervised_targets_are_forward_returns(ohlcv, horizon):
    ff = build_features(ohlcv)
    sup = make_supervised(ff, horizon)
    assert len(sup) > 50
    assert sup.X.shape == (len(sup), len(sup.feature_names))
    assert not np.isnan(sup.X).any()
    assert not np.isnan(sup.y).any()
    expected = np.log(sup.meta["target_close"].to_numpy() / sup.meta["origin_close"].to_numpy())
    np.testing.assert_allclose(sup.y, expected, rtol=1e-12, atol=1e-12)

    # Targets are exactly h bars ahead and never beyond the last available bar.
    frame = ff.frame
    for i in (0, len(sup) // 2, len(sup) - 1):
        pos = int(sup.origin_index[i])
        assert sup.meta["origin_date"].iloc[i] == frame["timestamp"].iloc[pos]
        assert sup.meta["target_date"].iloc[i] == frame["timestamp"].iloc[pos + horizon]
        assert sup.meta["origin_close"].iloc[i] == pytest.approx(frame["close"].iloc[pos])
    assert frame["timestamp"].iloc[int(sup.origin_index[-1]) + horizon] == sup.meta["target_date"].iloc[-1]
    assert sup.meta["target_date"].iloc[-1] == frame["timestamp"].iloc[-1]


def test_make_supervised_rejects_non_positive_horizon(ohlcv):
    ff = build_features(ohlcv)
    with pytest.raises(ValueError):
        make_supervised(ff, 0)


def test_sequences_align_with_supervised_origins(ohlcv):
    ff = build_features(ohlcv)
    h, seq_len = 7, 15
    sup = make_supervised(ff, h)
    seq_all, seq_meta = make_sequences(ff, h, seq_len)
    seq = align_sequences_to_supervised(seq_meta, seq_all.windows, sup)
    assert seq.windows.shape == (len(sup), seq_len)
    rets = ff.frame["log_ret"].to_numpy(dtype=float)
    for i in (0, len(sup) // 2, len(sup) - 1):
        pos = int(sup.origin_index[i])
        # Window ends at the origin row and contains only returns known at the origin.
        np.testing.assert_allclose(seq.windows[i], rets[pos - seq_len + 1 : pos + 1], rtol=0, atol=1e-12)
        assert not np.isnan(seq.windows[i]).any()


def test_latest_feature_row_and_sequence(ohlcv):
    ff = build_features(ohlcv)
    origin_ts, origin_close, vec = latest_feature_row(ff)
    assert origin_ts == ff.frame["timestamp"].iloc[-1]
    assert origin_close == pytest.approx(float(ff.frame["close"].iloc[-1]))
    assert vec.shape == (len(ff.feature_names),)
    assert np.isfinite(vec).all()
    seq = latest_sequence(ff, 20)
    np.testing.assert_allclose(seq, ff.frame["log_ret"].to_numpy()[-20:])
    # Too little history -> explicit error rather than a padded window.
    short = build_features(ohlcv.iloc[:3])
    assert len(short.feature_names) < len(ff.feature_names)  # indicators without enough history are dropped, not fabricated
    with pytest.raises(ValueError):
        latest_sequence(short, 20)
    # No rows at all -> explicit error.
    empty = build_features(ohlcv.iloc[:0])
    with pytest.raises(ValueError):
        latest_feature_row(empty)


# ---------------------------------------------------------------------------
# Chronological split
# ---------------------------------------------------------------------------
def test_chronological_split_is_ordered_and_disjoint():
    s = chronological_split(1000, 0.70, 0.15)
    assert len(s.train) == 700 and len(s.validation) == 150 and len(s.test) == 150
    assert s.train[0] == 0 and s.train[-1] == 699
    assert s.validation[0] == 700 and s.validation[-1] == 849
    assert s.test[0] == 850 and s.test[-1] == 999
    # No overlap, full coverage, strictly ascending.
    combined = np.concatenate([s.train, s.validation, s.test])
    assert len(np.unique(combined)) == 1000
    assert list(combined) == list(range(1000))
    assert s.train.max() < s.validation.min() <= s.validation.max() < s.test.min()


@pytest.mark.parametrize("bad", [(1000, 0.9, 0.15), (1000, 1.0, 0.0), (1000, 0.0, 0.2), (1000, 0.8, 0.2), (1000, -0.1, 0.2)])
def test_chronological_split_rejects_invalid_fractions(bad):
    with pytest.raises(ValueError):
        chronological_split(*bad)


def test_chronological_split_too_small_raises():
    # 3 samples -> train=2, validation=0, test=1, below the requested minimum test size.
    with pytest.raises(ValueError):
        chronological_split(3, 0.70, 0.15, min_test=2)
