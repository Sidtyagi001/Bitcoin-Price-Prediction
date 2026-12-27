"""Market data engine: validation, caching, failover and provenance.

Design rules
------------
* Every frame is validated before use (schema, types, ordering, duplicates,
  non-positive prices, incomplete bars, timestamp gaps).
* Missing bars are **reported**, never filled with invented values.
* Failover walks the configured provider list in priority order. The first
  provider that succeeds wins; the response records which provider served the
  data and whether it was a fallback.
* When every provider fails, a stale cache may be served but it is explicitly
  labelled ``stale_cache`` together with the failure reasons.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config.logging_setup import get_logger
from config.settings import Settings, ensure_directories, get_settings
from market.base import (
    INTERVAL_MINUTES,
    OHLCV_COLUMNS,
    SUPPORTED_INTERVALS,
    MarketData,
    MarketDataError,
    MarketDataProvider,
    MarketDataUnavailable,
    SpotTicker,
    utc_now,
    utc_now_iso,
)
from market.providers import BinanceProvider, CoinbaseProvider, CoinGeckoProvider, KrakenProvider

log = get_logger("market.engine")

PROVIDER_CLASSES = {
    "binance": BinanceProvider,
    "kraken": KrakenProvider,
    "coinbase": CoinbaseProvider,
    "coingecko": CoinGeckoProvider,
}

SPOT_CACHE_TTL_SECONDS = 60


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@dataclass
class ValidationReport:
    rows_in: int = 0
    rows_out: int = 0
    dropped_invalid: int = 0
    dropped_duplicates: int = 0
    dropped_incomplete: int = 0
    missing_bars: int = 0
    expected_bars: int = 0
    warnings: List[str] = field(default_factory=list)


def validate_ohlcv(
    df: pd.DataFrame,
    interval: str,
    *,
    has_ohlc: bool = True,
    drop_incomplete: bool = True,
    now: Optional[datetime] = None,
) -> Tuple[pd.DataFrame, ValidationReport]:
    """Validate and normalise an OHLCV frame. Never fabricates rows."""
    if interval not in INTERVAL_MINUTES:
        raise MarketDataError(f"unsupported interval '{interval}'")
    report = ValidationReport(rows_in=0 if df is None else len(df))
    if df is None or df.empty:
        report.warnings.append("provider returned an empty frame")
        return pd.DataFrame(columns=OHLCV_COLUMNS), report

    work = df.copy()
    for col in OHLCV_COLUMNS:
        if col not in work.columns:
            work[col] = float("nan")
    work = work[OHLCV_COLUMNS]
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce", utc=False).dt.tz_localize(None)
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    before = len(work)
    work = work[work["timestamp"].notna() & work["close"].notna()]
    work = work[work["close"] > 0]
    if has_ohlc:
        work = work[work[["open", "high", "low"]].notna().all(axis=1)]
        work = work[(work[["open", "high", "low"]] > 0).all(axis=1)]
        work = work[(work["high"] >= work["low"])]
    report.dropped_invalid = before - len(work)

    before = len(work)
    work = work.sort_values("timestamp").drop_duplicates(subset="timestamp", keep="last")
    report.dropped_duplicates = before - len(work)
    work = work.reset_index(drop=True)

    # Normalise bar timestamps: daily bars -> midnight UTC, others unchanged.
    if interval == "1d":
        work["timestamp"] = work["timestamp"].dt.normalize()

    # Drop the in-progress bar (a bar is complete only once its period ended).
    if drop_incomplete and len(work) > 0:
        now = now or datetime.now(timezone.utc).replace(tzinfo=None)
        bar_len = timedelta(minutes=INTERVAL_MINUTES[interval])
        complete = work["timestamp"] + bar_len <= now
        dropped = int((~complete).sum())
        if dropped:
            work = work[complete].reset_index(drop=True)
            report.dropped_incomplete = dropped

    # Gap detection (reported, not filled).
    if len(work) > 1:
        bar_len = timedelta(minutes=INTERVAL_MINUTES[interval])
        span = int(round((work["timestamp"].iloc[-1] - work["timestamp"].iloc[0]) / bar_len)) + 1
        report.expected_bars = span
        report.missing_bars = max(0, span - len(work))
        if report.missing_bars:
            report.warnings.append(
                f"{report.missing_bars} expected {interval} bars are missing inside the requested range (left as gaps)"
            )
    report.rows_out = len(work)
    return work, report


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------
@dataclass
class _CacheEntry:
    frame: pd.DataFrame
    provider: str
    provider_label: str
    fetched_at: datetime
    fetched_at_iso: str
    has_ohlc: bool
    missing_bars: int
    expected_bars: int
    warnings: List[str]


def _slug(symbol: str) -> str:
    return symbol.upper().replace("/", "").replace("-", "")


class MarketDataEngine:
    """High-level gateway to market data used by training, tracking and the UI."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        providers: Optional[List[MarketDataProvider]] = None,
        session: Any = None,
    ) -> None:
        self.settings = settings or get_settings()
        ensure_directories()
        if providers is not None:
            self.providers = providers
        else:
            self.providers = []
            for key in self.settings.providers:
                cls = PROVIDER_CLASSES.get(key)
                if cls is None:
                    log.warning("Unknown provider '%s' in MARKET_PROVIDERS - ignored", key)
                    continue
                self.providers.append(cls(session=session) if session is not None else cls())
        self.symbol = self.settings.symbol
        self.cache_dir: Path = self.settings.cache_dir

    # ---- metadata --------------------------------------------------------
    def provider_info(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": p.name,
                "label": p.label,
                "description": p.description,
                "intervals": list(p.supported_intervals),
                "provides_ohlc": p.provides_ohlc,
                "priority": i + 1,
            }
            for i, p in enumerate(self.providers)
        ]

    def _ttl_seconds(self, interval: str) -> int:
        if interval == "1d":
            return self.settings.cache_ttl_daily_minutes * 60
        return self.settings.cache_ttl_intraday_minutes * 60

    # ---- cache io --------------------------------------------------------
    def _cache_paths(self, interval: str) -> Tuple[Path, Path]:
        stem = f"ohlcv_{_slug(self.symbol)}_{interval}"
        return self.cache_dir / f"{stem}.csv", self.cache_dir / f"{stem}.json"

    def _read_cache(self, interval: str) -> Optional[_CacheEntry]:
        csv_path, meta_path = self._cache_paths(interval)
        if not (csv_path.exists() and meta_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            frame = pd.read_csv(csv_path, parse_dates=["timestamp"])
            if frame.empty or list(frame.columns) != OHLCV_COLUMNS:
                return None
            fetched_at = datetime.strptime(meta["fetched_at"], "%Y-%m-%dT%H:%M:%SZ")
            return _CacheEntry(
                frame=frame,
                provider=meta.get("provider", "unknown"),
                provider_label=meta.get("provider_label", meta.get("provider", "unknown")),
                fetched_at=fetched_at,
                fetched_at_iso=meta["fetched_at"],
                has_ohlc=bool(meta.get("has_ohlc", True)),
                missing_bars=int(meta.get("missing_bars", 0)),
                expected_bars=int(meta.get("expected_bars", 0)),
                warnings=list(meta.get("warnings", [])),
            )
        except Exception as exc:  # corrupt cache must never crash the app
            log.warning("Ignoring unreadable cache for %s: %s", interval, exc)
            return None

    def _write_cache(self, interval: str, md: MarketData) -> None:
        if md.status not in ("live", "fallback"):
            return
        csv_path, meta_path = self._cache_paths(interval)
        try:
            tmp_csv = csv_path.with_suffix(".csv.tmp")
            tmp_meta = meta_path.with_suffix(".json.tmp")
            md.frame.to_csv(tmp_csv, index=False)
            tmp_meta.write_text(
                json.dumps(
                    {
                        "symbol": md.symbol,
                        "interval": md.interval,
                        "provider": md.provider,
                        "provider_label": md.provider_label,
                        "fetched_at": md.fetched_at,
                        "has_ohlc": md.has_ohlc,
                        "missing_bars": md.missing_bars,
                        "expected_bars": md.expected_bars,
                        "warnings": md.warnings,
                        "rows": md.rows,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp_csv.replace(csv_path)
            tmp_meta.replace(meta_path)
        except OSError as exc:
            log.warning("Could not write cache for %s: %s", interval, exc)

    def cache_info(self, interval: str) -> Optional[Dict[str, Any]]:
        """Return cache metadata without network access (for the Data Center)."""
        entry = self._read_cache(interval)
        if entry is None:
            return None
        age = (utc_now().replace(tzinfo=None) - entry.fetched_at).total_seconds()
        return {
            "exists": True,
            "provider": entry.provider,
            "provider_label": entry.provider_label,
            "fetched_at": entry.fetched_at_iso,
            "age_seconds": age,
            "fresh": age <= self._ttl_seconds(interval),
            "rows": len(entry.frame),
            "first_bar": entry.frame["timestamp"].iloc[0].strftime("%Y-%m-%d"),
            "last_bar": entry.frame["timestamp"].iloc[-1].strftime("%Y-%m-%d %H:%M"),
            "has_ohlc": entry.has_ohlc,
            "missing_bars": entry.missing_bars,
        }

    # ---- OHLCV -----------------------------------------------------------
    def get_ohlcv(
        self,
        interval: str = "1d",
        *,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: Optional[int] = None,
        refresh: bool = False,
        allow_stale: bool = True,
        drop_incomplete: bool = True,
    ) -> MarketData:
        """Return validated OHLCV data with caching, failover and provenance."""
        if interval not in SUPPORTED_INTERVALS:
            raise MarketDataError(f"Unsupported interval '{interval}'. Choose from {SUPPORTED_INTERVALS}")

        cached = self._read_cache(interval)
        if cached is not None and start is not None and len(cached.frame):
            if cached.frame["timestamp"].iloc[0].to_pydatetime() > start + timedelta(minutes=INTERVAL_MINUTES[interval]):
                cached = None  # cache does not cover the requested history
        if cached is not None and end is not None and len(cached.frame):
            if cached.frame["timestamp"].iloc[-1].to_pydatetime() < end - timedelta(minutes=2 * INTERVAL_MINUTES[interval]):
                cached = None  # cache does not reach the requested end

        if cached is not None and not refresh:
            age = (utc_now().replace(tzinfo=None) - cached.fetched_at).total_seconds()
            if age <= self._ttl_seconds(interval):
                return self._serve(cached, status="cached", latency_ms=0.0, warnings=[], limit=limit)

        errors: List[str] = []
        for idx, provider in enumerate(self.providers):
            if interval not in provider.supported_intervals:
                errors.append(f"{provider.name}: interval {interval} not supported")
                continue
            t0 = time.perf_counter()
            try:
                raw = provider.fetch_ohlcv(self.symbol, interval, start=start, end=end)
                clean, report = validate_ohlcv(
                    raw, interval, has_ohlc=provider.provides_ohlc, drop_incomplete=drop_incomplete
                )
                if clean.empty:
                    raise MarketDataError("no complete bars returned")
                latency = (time.perf_counter() - t0) * 1000.0
                status = "live" if idx == 0 else "fallback"
                warnings = list(report.warnings) + errors
                md = MarketData(
                    frame=clean,
                    symbol=self.symbol,
                    interval=interval,
                    provider=provider.name,
                    provider_label=provider.label,
                    fetched_at=utc_now_iso(),
                    status=status,
                    latency_ms=round(latency, 1),
                    warnings=warnings,
                    missing_bars=report.missing_bars,
                    expected_bars=report.expected_bars,
                    has_ohlc=provider.provides_ohlc,
                )
                self._write_cache(interval, md)
                log.info(
                    "OHLCV %s %s: %d bars from %s (%s, %.0f ms)%s",
                    self.symbol, interval, md.rows, provider.name, status, latency,
                    f" after failures: {errors}" if errors else "",
                )
                return self._slice(md, limit)
            except MarketDataError as exc:
                errors.append(f"{provider.name}: {exc}")
                log.warning("Provider %s failed for %s %s: %s", provider.name, self.symbol, interval, exc)

        if cached is not None and allow_stale:
            warnings = errors + [
                f"All providers failed - serving stale cache fetched at {cached.fetched_at_iso} "
                f"({(utc_now().replace(tzinfo=None) - cached.fetched_at).total_seconds() / 60:.0f} minutes old)."
            ]
            md = self._serve(cached, status="stale_cache", latency_ms=0.0, warnings=warnings, limit=limit)
            log.warning("Serving stale cache for %s %s: %s", self.symbol, interval, errors)
            return md

        raise MarketDataUnavailable(
            f"No market data available for {self.symbol} {interval}. " + "; ".join(errors)
        )

    def get_history(self, interval: str = "1d", *, refresh: bool = False, allow_stale: bool = True) -> MarketData:
        """Full history since ``settings.history_start`` (the modelling dataset)."""
        start = datetime.strptime(self.settings.history_start, "%Y-%m-%d")
        return self.get_ohlcv(interval, start=start, refresh=refresh, allow_stale=allow_stale)

    def _serve(self, entry: _CacheEntry, *, status: str, latency_ms: float, warnings: List[str], limit: Optional[int]) -> MarketData:
        md = MarketData(
            frame=entry.frame.copy(),
            symbol=self.symbol,
            interval=interval_of(entry),
            provider=entry.provider,
            provider_label=entry.provider_label,
            fetched_at=entry.fetched_at_iso,
            status=status,
            latency_ms=latency_ms,
            warnings=warnings + entry.warnings,
            missing_bars=entry.missing_bars,
            expected_bars=entry.expected_bars,
            has_ohlc=entry.has_ohlc,
        )
        return self._slice(md, limit)

    @staticmethod
    def _slice(md: MarketData, limit: Optional[int]) -> MarketData:
        if limit is not None and len(md.frame) > limit:
            md.frame = md.frame.tail(int(limit)).reset_index(drop=True)
        return md

    # ---- spot ticker -----------------------------------------------------
    def _spot_cache_path(self) -> Path:
        return self.cache_dir / f"spot_{_slug(self.symbol)}.json"

    def get_ticker(self, refresh: bool = False) -> SpotTicker:
        """Latest spot price with short-lived cache and failover."""
        path = self._spot_cache_path()
        cached: Optional[Dict[str, Any]] = None
        if path.exists():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                cached = None
        if cached and not refresh:
            try:
                fetched = datetime.strptime(cached["fetched_at"], "%Y-%m-%dT%H:%M:%SZ")
                if (utc_now().replace(tzinfo=None) - fetched).total_seconds() <= SPOT_CACHE_TTL_SECONDS:
                    return self._ticker_from_cache(cached, status="cached")
            except Exception:
                pass

        errors: List[str] = []
        for idx, provider in enumerate(self.providers):
            try:
                ticker = provider.fetch_ticker(self.symbol)
                if not (ticker.price > 0):
                    raise MarketDataError("non-positive price")
                ticker.status = "live" if idx == 0 else "fallback"
                ticker.warnings = errors[:]
                self._write_spot_cache(ticker)
                return ticker
            except MarketDataError as exc:
                errors.append(f"{provider.name}: {exc}")
                log.warning("Ticker provider %s failed: %s", provider.name, exc)

        if cached:
            ticker = self._ticker_from_cache(cached, status="stale_cache")
            ticker.warnings = errors + [f"All ticker providers failed - serving stale cache from {ticker.fetched_at}."]
            return ticker
        raise MarketDataUnavailable("No spot price available. " + "; ".join(errors))

    def _write_spot_cache(self, t: SpotTicker) -> None:
        try:
            self._spot_cache_path().write_text(
                json.dumps(
                    {
                        "symbol": t.symbol,
                        "price": t.price,
                        "change_24h_pct": t.change_24h_pct,
                        "volume_24h": t.volume_24h,
                        "quote_volume_24h": t.quote_volume_24h,
                        "high_24h": t.high_24h,
                        "low_24h": t.low_24h,
                        "provider": t.provider,
                        "provider_label": t.provider_label,
                        "fetched_at": t.fetched_at,
                    }
                ),
                encoding="utf-8",
            )
        except OSError as exc:
            log.warning("Could not write spot cache: %s", exc)

    def _ticker_from_cache(self, c: Dict[str, Any], status: str) -> SpotTicker:
        warnings = []
        if status == "stale_cache":
            warnings.append(f"Serving stale cached price fetched at {c['fetched_at']}.")
        return SpotTicker(
            symbol=c["symbol"],
            price=float(c["price"]),
            change_24h_pct=c.get("change_24h_pct"),
            volume_24h=c.get("volume_24h"),
            quote_volume_24h=c.get("quote_volume_24h"),
            high_24h=c.get("high_24h"),
            low_24h=c.get("low_24h"),
            provider=c.get("provider", "unknown"),
            provider_label=c.get("provider_label", "unknown"),
            fetched_at=c["fetched_at"],
            status=status,
            warnings=warnings,
        )


def interval_of(entry: _CacheEntry) -> str:
    """Infer interval from cached frame spacing (falls back to 1d)."""
    try:
        if len(entry.frame) > 1:
            delta = (entry.frame["timestamp"].iloc[-1] - entry.frame["timestamp"].iloc[-2]).total_seconds() / 60
            for name, minutes in INTERVAL_MINUTES.items():
                if abs(delta - minutes) < 1:
                    return name
    except Exception:
        pass
    return "1d"
