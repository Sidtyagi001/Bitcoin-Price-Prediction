"""Loader and quality summary for the preserved legacy dataset.

The original ``bitcoin_dataset.csv`` (2,906 daily rows, 2010-02-17 to
2018-01-31, 24 blockchain/market columns) is kept untouched in
``data/raw/``. It is shown as reference material in the Data Center and the
audit, and is **not** used for model training or forecasting - models consume
validated live exchange OHLCV from the market data engine.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from config.settings import get_settings

LEGACY_TARGET = "btc_market_price"
LEGACY_COLUMNS_WITH_MISSING = ("btc_trade_volume", "btc_transaction_fees", "btc_difficulty", "btc_total_bitcoins", "btc_blocks_size", "btc_median_confirmation_time")


@dataclass
class LegacyDatasetSummary:
    path: str
    exists: bool
    rows: int = 0
    columns: int = 0
    first_date: Optional[str] = None
    last_date: Optional[str] = None
    missing_cells: int = 0
    columns_with_missing: Optional[dict] = None
    zero_price_rows: int = 0
    first_nonzero_price_date: Optional[str] = None
    sha256_12: str = ""
    fingerprint_unchanged: Optional[bool] = None

    def to_dict(self) -> dict:
        return asdict(self)


# SHA-256 prefix of the original file as committed to the repository. Used to
# prove the dataset was preserved byte-for-byte.
ORIGINAL_SHA256_12 = "5fcd3a52e7ef"


def sha256_12(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_legacy_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the legacy dataset with a parsed ``timestamp`` column."""
    settings = get_settings()
    path = Path(path) if path else settings.raw_data_path
    df = pd.read_csv(path)
    if "Date" in df.columns:
        df["timestamp"] = pd.to_datetime(df["Date"], format="%m/%d/%Y", errors="coerce")
    return df


def summarize_legacy_dataset(path: Optional[Path] = None) -> LegacyDatasetSummary:
    settings = get_settings()
    path = Path(path) if path else settings.raw_data_path
    if not path.exists():
        return LegacyDatasetSummary(path=str(path), exists=False)
    df = load_legacy_dataset(path)
    missing = df.isna().sum()
    price = df[LEGACY_TARGET] if LEGACY_TARGET in df.columns else pd.Series(dtype=float)
    nonzero = df[df[LEGACY_TARGET] > 0] if LEGACY_TARGET in df.columns else df.iloc[0:0]
    fp = sha256_12(path)
    return LegacyDatasetSummary(
        path=str(path),
        exists=True,
        rows=int(len(df)),
        columns=int(df.shape[1]),
        first_date=df["timestamp"].min().strftime("%Y-%m-%d") if "timestamp" in df else None,
        last_date=df["timestamp"].max().strftime("%Y-%m-%d") if "timestamp" in df else None,
        missing_cells=int(missing.sum()),
        columns_with_missing={k: int(v) for k, v in missing[missing > 0].items()},
        zero_price_rows=int((price == 0).sum()),
        first_nonzero_price_date=nonzero["timestamp"].min().strftime("%Y-%m-%d") if len(nonzero) else None,
        sha256_12=fp,
        fingerprint_unchanged=(fp == ORIGINAL_SHA256_12) if ORIGINAL_SHA256_12 != "TO_BE_FILLED" else None,
    )
