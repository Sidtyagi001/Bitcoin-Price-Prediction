"""Tests for the market data engine: validation, failover, caching, stale-cache labelling."""
import time
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from config.settings import get_settings
from market.base import MarketDataError, MarketDataProvider, MarketDataUnavailable, SpotTicker, utc_now_iso
from market.engine import MarketDataEngine, validate_ohlcv


class FakeProvider(MarketDataProvider):
    """Configurable in-memory provider used to exercise failover and caching."""

    supported_intervals = ("1d", "1h")
    provides_ohlc = True
    description = "fake provider for tests"

    def __init__(self, name, frame=None, error=None, ticker=None, ticker_error=None):
        self.name = name
        self.label = f"{name.title()} (fake)"
        self._frame = frame
        self._error = error
        self._ticker = ticker
        self._ticker_error = ticker_error
        self.ohlcv_calls = 0
        self.ticker_calls = 0

    def fetch_ohlcv(self, symbol, interval, start=None, end=None, limit=None):
        self.ohlcv_calls += 1
        if self._error is not None:
            raise self._error
        return self._frame.copy()

    def fetch_ticker(self, symbol):
        self.ticker_calls += 1
        if self._ticker_error is not None:
            raise self._ticker_error
        return self._ticker


def _ticker(provider="p"):
    return SpotTicker(
        symbol="BTCUSDT",
        price=50000.0,
        change_24h_pct=1.5,
        volume_24h=1000.0,
        quote_volume_24h=5e7,
        high_24h=51000.0,
        low_24h=49000.0,
        provider=provider,
        provider_label=f"{provider} label",
        fetched_at=utc_now_iso(),
    )


def _sample_frame(n=30, start="2021-01-01"):
    ts = pd.date_range(start, periods=n, freq="D")
    close = 30000.0 + np.arange(n) * 10.0
    return pd.DataFrame(
        {"timestamp": ts, "open": close - 5, "high": close + 50, "low": close - 50, "close": close, "volume": 100.0 + np.arange(n)}
    )


# ---------------------------------------------------------------------------
# validate_ohlcv
# ---------------------------------------------------------------------------
def test_validate_dedupes_sorts_and_keeps_last_duplicate():
    df = _sample_frame(10)
    dup = df.iloc[[3]].copy()
    dup["close"] = 99999.0
    messy = pd.concat([df.iloc[::-1], dup], ignore_index=True)  # reversed order + duplicate timestamp
    clean, report = validate_ohlcv(messy, "1d", now=datetime(2021, 6, 1))
    assert report.dropped_duplicates == 1
    assert clean["timestamp"].is_monotonic_increasing
    row = clean[clean["timestamp"] == pd.Timestamp("2021-01-04")].iloc[0]
    assert row["close"] == pytest.approx(99999.0)  # keep="last"
    assert len(clean) == 10


def test_validate_drops_invalid_rows_and_reports_gaps():
    df = _sample_frame(12)
    df.loc[2, "close"] = -5.0          # non-positive close
    df.loc[4, "high"] = df.loc[4, "low"] - 1.0  # high < low
    df.loc[6, "open"] = np.nan         # missing OHLC field
    keep = df.drop(index=[5, 7])       # creates a gap
    clean, report = validate_ohlcv(keep, "1d", now=datetime(2021, 6, 1))
    assert report.dropped_invalid == 3
    # 12 rows - 3 invalid rows - 2 removed rows = 7 kept rows.
    assert report.rows_out == len(clean) == 7
    # Jan 1..Jan 12 spans 12 daily bars; 7 exist -> 5 are missing (3 invalid + 2 removed).
    assert report.expected_bars == 12
    assert report.missing_bars == 5
    assert any("missing" in w for w in report.warnings)
    # Gaps are reported, never filled with invented bars.
    present = set(clean["timestamp"])
    for day in ("2021-01-03", "2021-01-05", "2021-01-06", "2021-01-07", "2021-01-08"):
        assert pd.Timestamp(day) not in present
    assert pd.Timestamp("2021-01-04") in present and pd.Timestamp("2021-01-09") in present


def test_validate_drops_in_progress_bar_only():
    df = _sample_frame(10, start="2021-01-01")  # last bar = 2021-01-10 00:00, completes 2021-01-11 00:00
    clean, report = validate_ohlcv(df, "1d", now=datetime(2021, 1, 10, 12, 0))
    assert report.dropped_incomplete == 1
    assert clean["timestamp"].iloc[-1] == pd.Timestamp("2021-01-09")
    # Once the bar has closed it is kept.
    clean2, report2 = validate_ohlcv(df, "1d", now=datetime(2021, 1, 11, 0, 1))
    assert report2.dropped_incomplete == 0
    assert clean2["timestamp"].iloc[-1] == pd.Timestamp("2021-01-10")


def test_validate_daily_timestamps_are_normalised_to_midnight():
    df = _sample_frame(5)
    df["timestamp"] = df["timestamp"] + pd.Timedelta(hours=13, minutes=7)
    clean, _ = validate_ohlcv(df, "1d", now=datetime(2021, 6, 1))
    assert (clean["timestamp"].dt.hour == 0).all()
    assert (clean["timestamp"].dt.minute == 0).all()


def test_validate_empty_and_unsupported_interval():
    clean, report = validate_ohlcv(pd.DataFrame(), "1d")
    assert clean.empty and list(clean.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert report.warnings
    with pytest.raises(MarketDataError):
        validate_ohlcv(_sample_frame(3), "3m")


def test_validate_close_only_mode_does_not_require_ohlc():
    df = _sample_frame(8)[["timestamp", "close", "volume"]].copy()
    clean, report = validate_ohlcv(df, "1d", has_ohlc=False, now=datetime(2021, 6, 1))
    assert len(clean) == 8
    assert clean["open"].isna().all() and clean["close"].notna().all()
    assert report.dropped_invalid == 0


# ---------------------------------------------------------------------------
# Engine: failover, cache, stale cache
# ---------------------------------------------------------------------------
def test_primary_provider_served_as_live_and_cached_next_time(isolated_artifacts):
    frame = _sample_frame(20)
    primary = FakeProvider("primary", frame=frame)
    backup = FakeProvider("backup", frame=frame)
    engine = MarketDataEngine(providers=[primary, backup])
    md = engine.get_ohlcv("1d")
    assert md.status == "live" and md.provider == "primary"
    assert primary.ohlcv_calls == 1 and backup.ohlcv_calls == 0
    assert md.rows == 20
    # Second call within the TTL is served from cache without touching any provider.
    md2 = engine.get_ohlcv("1d")
    assert md2.status == "cached" and md2.provider == "primary"
    assert primary.ohlcv_calls == 1 and backup.ohlcv_calls == 0
    # refresh=True forces a network fetch.
    md3 = engine.get_ohlcv("1d", refresh=True)
    assert md3.status == "live" and primary.ohlcv_calls == 2


def test_failover_to_backup_is_labelled_fallback(isolated_artifacts):
    frame = _sample_frame(20, start="2021-02-01")
    primary = FakeProvider("primary", error=MarketDataError("HTTP 503"))
    backup = FakeProvider("backup", frame=frame)
    engine = MarketDataEngine(providers=[primary, backup])
    md = engine.get_ohlcv("1d")
    assert md.status == "fallback"
    assert md.provider == "backup"
    assert md.rows == 20 and len(md.frame) == 20
    # The primary failure is surfaced as a warning, never hidden.
    assert any("primary" in w and "HTTP 503" in w for w in md.warnings)


def test_unsupported_interval_is_skipped_during_failover(isolated_artifacts):
    frame = _sample_frame(10, start="2021-01-01")
    hourly_only = FakeProvider("hourly", frame=frame)
    hourly_only.supported_intervals = ("1h",)
    daily = FakeProvider("daily", frame=frame)
    engine = MarketDataEngine(providers=[hourly_only, daily])
    md = engine.get_ohlcv("1d")
    assert md.provider == "daily" and md.status == "fallback"
    assert hourly_only.ohlcv_calls == 0


def test_worse_than_empty_provider_output_is_rejected(isolated_artifacts):
    """A provider returning only invalid rows is treated as a failure, not as data."""
    bad = _sample_frame(10)
    bad["close"] = -1.0
    primary = FakeProvider("primary", frame=bad)
    good = FakeProvider("backup", frame=_sample_frame(10, start="2021-03-01"))
    engine = MarketDataEngine(providers=[primary, good])
    md = engine.get_ohlcv("1d")
    assert md.provider == "backup" and md.status == "fallback"
    assert (md.frame["close"] > 0).all()


def test_stale_cache_is_served_and_explicitly_labelled(isolated_artifacts):
    frame = _sample_frame(15)
    settings = replace(get_settings(), cache_ttl_daily_minutes=0)
    good = FakeProvider("good", frame=frame)
    md = MarketDataEngine(settings=settings, providers=[good]).get_ohlcv("1d", refresh=True)
    assert md.status == "live"
    time.sleep(1.05)  # ensure the cache is older than the (zero) TTL
    failing = FakeProvider("down", error=MarketDataError("connection refused"))
    md2 = MarketDataEngine(settings=settings, providers=[failing]).get_ohlcv("1d")
    assert md2.status == "stale_cache"
    assert md2.rows == 15
    assert any("All providers failed" in w for w in md2.warnings)
    assert any("connection refused" in w for w in md2.warnings)


def test_no_cache_and_all_providers_down_raises_unavailable(isolated_artifacts):
    failing = FakeProvider("down", error=MarketDataError("timeout"))
    engine = MarketDataEngine(providers=[failing])
    with pytest.raises(MarketDataUnavailable) as excinfo:
        engine.get_ohlcv("1d")
    assert "down" in str(excinfo.value) and "timeout" in str(excinfo.value)
    assert engine.cache_info("1d") is None


def test_corrupt_cache_is_ignored_not_fatal(isolated_artifacts):
    frame = _sample_frame(12)
    engine = MarketDataEngine(providers=[FakeProvider("p", frame=frame)])
    engine.get_ohlcv("1d")
    csv_path, _ = engine._cache_paths("1d")
    csv_path.write_text("not,a,valid\ncache", encoding="utf-8")
    fresh = FakeProvider("p2", frame=_sample_frame(12, start="2021-04-01"))
    md = MarketDataEngine(providers=[fresh]).get_ohlcv("1d")
    assert md.status == "live" and md.provider == "p2" and md.rows == 12


def test_cache_info_reports_freshness(isolated_artifacts):
    frame = _sample_frame(12)
    engine = MarketDataEngine(providers=[FakeProvider("p", frame=frame)])
    assert engine.cache_info("1d") is None
    engine.get_ohlcv("1d")
    info = engine.cache_info("1d")
    assert info["exists"] and info["rows"] == 12 and info["fresh"] is True
    assert info["provider"] == "p"


def test_unsupported_interval_raises_before_any_provider_call(isolated_artifacts):
    engine = MarketDataEngine(providers=[FakeProvider("p", frame=_sample_frame(5))])
    with pytest.raises(MarketDataError):
        engine.get_ohlcv("3m")


# ---------------------------------------------------------------------------
# Spot ticker failover
# ---------------------------------------------------------------------------
def test_ticker_failover_and_cache(isolated_artifacts):
    dead = FakeProvider("dead", ticker_error=MarketDataError("502"))
    alive = FakeProvider("alive", ticker=_ticker("alive"))
    engine = MarketDataEngine(providers=[dead, alive])
    t = engine.get_ticker()
    assert t.price == 50000.0 and t.provider == "alive" and t.status == "fallback"
    assert any("dead" in w for w in t.warnings)
    # Cached within the 60 s TTL -> no extra provider calls.
    t2 = engine.get_ticker()
    assert t2.status == "cached" and alive.ticker_calls == 1


def test_ticker_unavailable_without_cache(isolated_artifacts):
    dead = FakeProvider("dead", ticker_error=MarketDataError("502"))
    with pytest.raises(MarketDataUnavailable):
        MarketDataEngine(providers=[dead]).get_ticker()
