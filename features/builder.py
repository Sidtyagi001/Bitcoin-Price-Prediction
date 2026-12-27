"""Feature engineering: turns an OHLCV frame into causal model inputs.

Two representations are produced from the same underlying data:

* **Tabular features** (for Linear Regression, Random Forest, XGBoost,
  LightGBM, SVR): technical indicators and lagged returns computed from data
  available at the forecast origin ``t``.
* **Sequence windows** (for LSTM, GRU, N-BEATS): the last ``seq_len`` daily
  log returns ending at ``t``.

The supervised target for horizon ``h`` is the forward log return
``log(close[t+h] / close[t])``. Models never see ``close[t+h]`` in their
inputs; the splitter guarantees the target date lies in the evaluation period.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config.registry import load_model_config
from features import indicators as ind

META_COLS = ("timestamp", "close", "log_ret")


@dataclass
class FeatureFrame:
    """Feature matrix indexed by row, plus the aligned close/log-return series."""

    frame: pd.DataFrame          # columns: timestamp, close, log_ret, <features...>
    feature_names: List[str]
    has_ohlc: bool

    def __len__(self) -> int:
        return len(self.frame)


@dataclass
class SupervisedDataset:
    """Aligned design matrix, target and metadata for one horizon."""

    X: np.ndarray                # (n, d) float64
    y: np.ndarray                # (n,) forward log returns
    feature_names: List[str]
    meta: pd.DataFrame           # origin_date, origin_close, target_date, target_close
    origin_index: np.ndarray     # positional index of each origin in the feature frame

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, positions: np.ndarray) -> "SupervisedDataset":
        positions = np.asarray(positions)
        return SupervisedDataset(
            X=self.X[positions],
            y=self.y[positions],
            feature_names=self.feature_names,
            meta=self.meta.iloc[positions].reset_index(drop=True),
            origin_index=self.origin_index[positions],
        )


@dataclass
class SequenceDataset:
    """Rolling windows of log returns aligned to the same origins as a SupervisedDataset."""

    windows: np.ndarray          # (n, seq_len)
    seq_len: int

    def subset(self, positions: np.ndarray) -> "SequenceDataset":
        return SequenceDataset(windows=self.windows[np.asarray(positions)], seq_len=self.seq_len)


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------
def build_features(ohlcv: pd.DataFrame, config: Optional[Dict] = None) -> FeatureFrame:
    """Build the causal feature matrix from a validated OHLCV frame.

    ``ohlcv`` must contain ``timestamp``, ``close`` and ``volume``. When
    ``open/high/low`` are missing or NaN (fallback providers), OHLC-only
    features are omitted rather than fabricated.
    """
    cfg = config or load_model_config().get("features", {})
    df = ohlcv.sort_values("timestamp").reset_index(drop=True)
    close = df["close"].astype(float)
    volume = df["volume"].astype(float) if "volume" in df.columns else pd.Series(np.nan, index=df.index)
    has_ohlc = all(c in df.columns and df[c].notna().all() for c in ("open", "high", "low"))

    log_ret = np.log(close / close.shift(1))
    feats: Dict[str, pd.Series] = {}

    # Lagged daily log returns: ret_lag_k = k-th most recent return known at t.
    for k in cfg.get("return_lags", [1, 2, 3, 5, 10]):
        feats[f"ret_lag_{k}"] = log_ret.shift(k - 1)

    # Trend: price relative to moving averages.
    for w in cfg.get("sma_windows", [10, 20, 50]):
        feats[f"close_sma_{w}_ratio"] = close / ind.sma(close, w) - 1.0
    ema_fast, ema_slow = (cfg.get("ema_windows", [12, 26]) + [12, 26])[:2]
    feats[f"ema_{ema_fast}_{ema_slow}_ratio"] = ind.ema(close, ema_fast) / ind.ema(close, ema_slow) - 1.0

    # Oscillators.
    feats[f"rsi_{cfg.get('rsi_window', 14)}"] = ind.rsi(close, cfg.get("rsi_window", 14)) / 100.0
    macd_df = ind.macd(close, *cfg.get("macd", [12, 26, 9]))
    feats["macd_line"] = macd_df["macd"] / close
    feats["macd_signal"] = macd_df["macd_signal"] / close
    feats["macd_hist"] = macd_df["macd_hist"] / close
    bb = ind.bollinger(close, *cfg.get("bollinger", [20, 2.0]))
    feats["bb_pct_b"] = bb["bb_pct_b"]
    feats["bb_width"] = bb["bb_width"]

    # Volatility.
    for w in cfg.get("volatility_windows", [20, 60]):
        feats[f"volatility_{w}"] = ind.rolling_volatility(log_ret, w)
    vol_windows = cfg.get("volatility_windows", [20, 60])
    if len(vol_windows) >= 2:
        feats["volatility_ratio"] = feats[f"volatility_{vol_windows[0]}"] / feats[f"volatility_{vol_windows[1]}"]

    # Momentum.
    for w in cfg.get("momentum_windows", [5, 10, 20, 60]):
        feats[f"momentum_{w}"] = ind.momentum(close, w)

    # Volume indicators.
    vw = cfg.get("volume_window", 20)
    feats[f"volume_ratio_{vw}"] = ind.volume_sma_ratio(volume, vw)
    feats[f"volume_z_{vw}"] = ind.volume_zscore(volume, vw)
    feats["obv_slope_10"] = ind.obv_slope(close, volume, 10)
    feats["log_volume"] = np.log1p(volume)

    # OHLC-only features (skipped when high/low/open are unavailable).
    if has_ohlc:
        open_, high, low = df["open"].astype(float), df["high"].astype(float), df["low"].astype(float)
        atr_w = cfg.get("atr_window", 14)
        feats[f"atr_{atr_w}_pct"] = ind.atr(high, low, close, atr_w) / close
        feats["hl_range"] = (high - low) / close
        feats["oc_return"] = np.log(close / open_)
        feats["co_gap"] = np.log(open_ / close.shift(1))

    feat_df = pd.DataFrame(feats, index=df.index)
    # Drop feature columns that are entirely NaN (e.g. missing inputs).
    feat_df = feat_df.dropna(axis=1, how="all")
    out = pd.concat([df[["timestamp", "close"]], log_ret.rename("log_ret"), feat_df], axis=1)
    return FeatureFrame(frame=out, feature_names=list(feat_df.columns), has_ohlc=has_ohlc)


# ---------------------------------------------------------------------------
# Supervised targets
# ---------------------------------------------------------------------------
def make_supervised(ff: FeatureFrame, horizon: int) -> SupervisedDataset:
    """Align features at origin ``t`` with the forward log return to ``t+h``."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    f = ff.frame
    n = len(f)
    close = f["close"].to_numpy(dtype=float)
    ts = f["timestamp"].to_numpy()
    feats = f[ff.feature_names].to_numpy(dtype=float)

    idx = np.arange(0, n - horizon)
    ok = ~np.isnan(feats[idx]).any(axis=1) & ~np.isnan(close[idx]) & ~np.isnan(close[idx + horizon])
    idx = idx[ok]
    y = np.log(close[idx + horizon] / close[idx])
    meta = pd.DataFrame(
        {
            "origin_date": pd.to_datetime(ts[idx]),
            "origin_close": close[idx],
            "target_date": pd.to_datetime(ts[idx + horizon]),
            "target_close": close[idx + horizon],
        }
    )
    return SupervisedDataset(X=feats[idx], y=y, feature_names=ff.feature_names, meta=meta, origin_index=idx)


def make_sequences(ff: FeatureFrame, horizon: int, seq_len: int) -> Tuple[SequenceDataset, pd.DataFrame]:
    """Rolling ``seq_len`` windows of daily log returns ending at each valid origin.

    Returns ``(SequenceDataset, alignment_meta)`` where ``alignment_meta`` has
    one row per window (origin_date / target_date) so callers can join it with
    a :class:`SupervisedDataset` by origin date.
    """
    f = ff.frame
    n = len(f)
    rets = f["log_ret"].to_numpy(dtype=float)
    ts = pd.to_datetime(f["timestamp"])
    # A window ending at row t needs log_ret[t-seq_len+1 .. t] (all non-NaN).
    windows, origins, targets = [], [], []
    for t in range(seq_len - 1, n - horizon):
        w = rets[t - seq_len + 1 : t + 1]
        if np.isnan(w).any():
            continue
        windows.append(w)
        origins.append(ts.iloc[t])
        targets.append(ts.iloc[t + horizon])
    W = np.asarray(windows, dtype=float).reshape(-1, seq_len)
    align = pd.DataFrame({"origin_date": pd.to_datetime(origins), "target_date": pd.to_datetime(targets)})
    return SequenceDataset(windows=W, seq_len=seq_len), align


def align_sequences_to_supervised(seq_meta: pd.DataFrame, windows: np.ndarray, supervised: SupervisedDataset) -> SequenceDataset:
    """Select the sequence windows whose origins match the supervised dataset (same order)."""
    lookup = {d: i for i, d in enumerate(pd.to_datetime(seq_meta["origin_date"]))}
    positions = np.array([lookup[d] for d in pd.to_datetime(supervised.meta["origin_date"])], dtype=int)
    return SequenceDataset(windows=windows[positions], seq_len=windows.shape[1])


def latest_feature_row(ff: FeatureFrame) -> Tuple[pd.Timestamp, float, np.ndarray]:
    """Return ``(origin_date, origin_close, feature_vector)`` for the newest complete bar."""
    if len(ff.frame) == 0:
        raise ValueError("empty feature frame")
    last = ff.frame.iloc[-1]
    vec = last[ff.feature_names].to_numpy(dtype=float)
    if np.isnan(vec).any():
        raise ValueError("latest feature row contains NaN - not enough history for all indicators")
    return pd.Timestamp(last["timestamp"]), float(last["close"]), vec


def latest_sequence(ff: FeatureFrame, seq_len: int) -> np.ndarray:
    """Return the most recent ``seq_len`` daily log returns."""
    rets = ff.frame["log_ret"].to_numpy(dtype=float)
    if len(rets) < seq_len or np.isnan(rets[-seq_len:]).any():
        raise ValueError("not enough history to build the latest sequence window")
    return rets[-seq_len:].copy()
