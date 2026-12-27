"""Service layer between the Streamlit UI and the core platform.

Only this module talks to Streamlit's caching primitives; the core packages
(``market``, ``features``, ``models``, ``forecasting``, ``evaluation``) remain
plain Python and are independently testable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from config.settings import ensure_directories, get_settings
from data.loader import LegacyDatasetSummary, summarize_legacy_dataset
from forecasting import tracker
from market.base import INTERVAL_MINUTES, MarketData, MarketDataError, SpotTicker
from market.engine import MarketDataEngine

INTERVAL_LABELS = {"1h": "1 Hour", "4h": "4 Hours", "1d": "1 Day", "1w": "1 Week"}


@st.cache_resource(show_spinner=False)
def get_engine() -> MarketDataEngine:
    return MarketDataEngine()


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------
@st.cache_data(ttl=120, show_spinner=False)
def load_window(interval: str, bars: int, refresh: bool = False) -> MarketData:
    """Load ``bars`` most recent validated candles for ``interval``."""
    engine = get_engine()
    step = INTERVAL_MINUTES[interval]
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    start = now - timedelta(minutes=step * int(bars * 1.6) + step * 6)
    md = engine.get_ohlcv(interval, start=start, refresh=refresh)
    if len(md.frame) > bars:
        md.frame = md.frame.tail(int(bars)).reset_index(drop=True)
    return md


@st.cache_data(ttl=30, show_spinner=False)
def load_ticker(refresh: bool = False) -> SpotTicker:
    return get_engine().get_ticker(refresh=refresh)


@st.cache_data(ttl=3600, show_spinner=False)
def legacy_summary() -> LegacyDatasetSummary:
    return summarize_legacy_dataset()


@st.cache_data(ttl=300, show_spinner=False)
def cache_info(interval: str) -> Optional[Dict[str, Any]]:
    return get_engine().cache_info(interval)


# ---------------------------------------------------------------------------
# Training artifacts
# ---------------------------------------------------------------------------
@st.cache_data(ttl=30, show_spinner=False)
def load_manifest() -> Optional[Dict[str, Any]]:
    from forecasting.trainer import load_manifest as _load

    try:
        return _load("latest")
    except FileNotFoundError:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def load_runs() -> List[Dict[str, Any]]:
    from forecasting.trainer import list_runs

    return list_runs()


@st.cache_data(ttl=30, show_spinner=False)
def load_backtest_summary() -> Optional[Dict[str, Any]]:
    path = ensure_directories().reports_dir / "backtest_summary.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(ttl=120, show_spinner=False)
def load_backtest_predictions(horizon: int) -> Optional[pd.DataFrame]:
    path = ensure_directories().reports_dir / f"backtest_predictions_h{int(horizon)}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["origin_date", "target_date"])
    return df


def clear_artifact_caches() -> None:
    load_manifest.clear()
    load_runs.clear()
    load_backtest_summary.clear()
    load_backtest_predictions.clear()


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
def tracker_predictions(status: Optional[str] = None) -> pd.DataFrame:
    return tracker.get_predictions(status=status)


def tracker_summary() -> Dict[str, Any]:
    return tracker.summary()


def tracker_verify() -> tuple:
    return tracker.verify_chain()


def tracker_resolve() -> Dict[str, int]:
    """Resolve pending predictions against the newest cached daily OHLCV data."""
    engine = get_engine()
    md = engine.get_history("1d", refresh=False)
    result = tracker.resolve_predictions(md.frame)
    result["last_bar"] = md.frame["timestamp"].iloc[-1].strftime("%Y-%m-%d")
    result["status"] = md.status
    return result


# ---------------------------------------------------------------------------
# Small pure helpers shared by views
# ---------------------------------------------------------------------------
@dataclass
class OverviewSnapshot:
    price: float
    change_24h_pct: Optional[float]
    volume_24h: Optional[float]
    quote_volume_24h: Optional[float]
    high_24h: Optional[float]
    low_24h: Optional[float]
    trend_label: str
    trend_detail: str
    last_bar: str
    change_7d_pct: Optional[float]
    change_30d_pct: Optional[float]
    provider: str
    provider_label: str
    fetched_at: str
    status: str
    warnings: List[str]


def build_overview(ticker: SpotTicker, daily: pd.DataFrame) -> OverviewSnapshot:
    """Derive trend and multi-day performance from validated daily closes."""
    close = daily["close"].astype(float).reset_index(drop=True)

    def _pct(days: int) -> Optional[float]:
        if len(close) > days and close.iloc[-1 - days] > 0:
            return float(close.iloc[-1] / close.iloc[-1 - days] - 1.0) * 100.0
        return None

    sma20 = close.rolling(20).mean().iloc[-1] if len(close) >= 20 else None
    sma50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else None
    last = float(close.iloc[-1]) if len(close) else ticker.price
    if sma20 is not None and sma50 is not None and pd.notna(sma20) and pd.notna(sma50):
        if last > sma20 > sma50:
            label, detail = "Bullish", "Price above rising 20-day and 50-day moving averages"
        elif last < sma20 < sma50:
            label, detail = "Bearish", "Price below falling 20-day and 50-day moving averages"
        else:
            label, detail = "Neutral", "Price and moving averages are mixed (no clear trend)"
    else:
        label, detail = "Insufficient history", "Not enough daily bars to classify the trend"
    return OverviewSnapshot(
        price=float(ticker.price),
        change_24h_pct=ticker.change_24h_pct,
        volume_24h=ticker.volume_24h,
        quote_volume_24h=ticker.quote_volume_24h,
        high_24h=ticker.high_24h,
        low_24h=ticker.low_24h,
        trend_label=label,
        trend_detail=detail,
        last_bar=pd.Timestamp(daily["timestamp"].iloc[-1]).strftime("%Y-%m-%d"),
        change_7d_pct=_pct(7),
        change_30d_pct=_pct(30),
        provider=ticker.provider,
        provider_label=ticker.provider_label,
        fetched_at=ticker.fetched_at,
        status=ticker.status,
        warnings=list(ticker.warnings),
    )
