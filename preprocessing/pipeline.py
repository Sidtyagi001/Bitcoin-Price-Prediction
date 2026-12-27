"""Preprocessing utilities: chronological splitting and data-quality reports."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from market.base import INTERVAL_MINUTES
from market.engine import validate_ohlcv


@dataclass
class ChronologicalSplit:
    """Contiguous, non-overlapping index ranges (never shuffled)."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


def chronological_split(n: int, train_frac: float = 0.70, val_frac: float = 0.15, min_test: int = 1) -> ChronologicalSplit:
    """Split ``n`` ordered samples into train / validation / test ranges.

    The last ``1 - train_frac - val_frac`` share forms the test set. No sample
    is ever shuffled or shared between splits.
    """
    if not (0 < train_frac < 1) or not (0 <= val_frac < 1) or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must leave a positive test share")
    n_train = int(np.floor(n * train_frac))
    n_val = int(np.floor(n * val_frac))
    n_test = n - n_train - n_val
    if n_test < min_test:
        raise ValueError(f"Not enough samples ({n}) for the requested split")
    train = np.arange(0, n_train)
    val = np.arange(n_train, n_train + n_val)
    test = np.arange(n_train + n_val, n)
    return ChronologicalSplit(train=train, validation=val, test=test)


def clean_ohlcv(df: pd.DataFrame, interval: str = "1d", has_ohlc: bool = True) -> Tuple[pd.DataFrame, list]:
    """Re-validate a raw OHLCV frame (used for externally supplied CSV files)."""
    clean, report = validate_ohlcv(df, interval, has_ohlc=has_ohlc, drop_incomplete=False)
    return clean, report.warnings


def detect_gaps(timestamps: pd.Series, interval: str = "1d") -> List[Dict[str, str]]:
    """List timestamp gaps longer than one bar (reported, never filled)."""
    ts = pd.to_datetime(pd.Series(timestamps)).sort_values().reset_index(drop=True)
    if len(ts) < 2:
        return []
    step = pd.Timedelta(minutes=INTERVAL_MINUTES[interval])
    diffs = ts.diff()
    gaps = []
    for i in np.where(diffs > step * 1.5)[0]:
        missing = int(round((diffs.iloc[i] - step) / step))
        gaps.append(
            {
                "after": ts.iloc[i - 1].strftime("%Y-%m-%d %H:%M"),
                "before": ts.iloc[i].strftime("%Y-%m-%d %H:%M"),
                "missing_bars": missing,
            }
        )
    return gaps


def data_quality_report(df: pd.DataFrame, interval: str = "1d") -> Dict[str, object]:
    """Summarise completeness and sanity of an OHLCV frame for the Data Center."""
    if df is None or df.empty:
        return {"rows": 0, "ok": False}
    ts = pd.to_datetime(df["timestamp"])
    step = pd.Timedelta(minutes=INTERVAL_MINUTES[interval])
    expected = int(round((ts.iloc[-1] - ts.iloc[0]) / step)) + 1
    gaps = detect_gaps(ts, interval)
    missing_bars = int(sum(g["missing_bars"] for g in gaps))
    nan_counts = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
    non_positive = int((df[["open", "high", "low", "close"]].dropna() <= 0).any(axis=1).sum()) if "open" in df else int((df["close"] <= 0).sum())
    duplicates = int(ts.duplicated().sum())
    zero_volume = int((df["volume"].fillna(0) <= 0).sum())
    strictly_increasing = bool(ts.is_monotonic_increasing) if hasattr(ts, "is_monotonic_increasing") else bool(ts.is_monotonic_increasing)
    coverage = 100.0 * len(df) / expected if expected else 0.0
    return {
        "rows": int(len(df)),
        "first_bar": ts.iloc[0].strftime("%Y-%m-%d %H:%M"),
        "last_bar": ts.iloc[-1].strftime("%Y-%m-%d %H:%M"),
        "expected_bars": expected,
        "missing_bars": missing_bars,
        "coverage_pct": round(coverage, 3),
        "gaps": gaps[:25],
        "gap_count": len(gaps),
        "nan_counts": nan_counts,
        "non_positive_prices": non_positive,
        "duplicate_timestamps": duplicates,
        "zero_volume_bars": zero_volume,
        "sorted_ascending": strictly_increasing,
        "has_ohlc": bool(all(c in df.columns and not df[c].isna().any() for c in ("open", "high", "low"))),
        "ok": bool(missing_bars == 0 and non_positive == 0 and duplicates == 0 and strictly_increasing),
    }


def parse_timestamp(value: str) -> Optional[datetime]:
    """Parse an ISO-like timestamp (accepts trailing 'Z')."""
    if value is None:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None
