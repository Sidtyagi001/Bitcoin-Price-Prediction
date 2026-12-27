"""Concrete market data providers (public, documented, key-free endpoints).

Providers are intentionally thin: HTTP + response parsing + normalisation to
the canonical schema in :mod:`market.base`. Validation, caching and failover
live in :mod:`market.engine`.

Endpoints used (all public):
  * Binance  - ``https://api.binance.com/api/v3/klines`` and ``/ticker/24hr``
  * Kraken   - ``https://api.kraken.com/0/public/OHLC`` and ``/Ticker``
  * Coinbase - ``https://api.exchange.coinbase.com/products/BTC-USD/candles``
  * CoinGecko- ``https://api.coingecko.com/api/v3/coins/bitcoin/market_chart``
               and ``/simple/price``
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from config.logging_setup import get_logger
from config.settings import get_settings
from market.base import (
    INTERVAL_MINUTES,
    OHLCV_COLUMNS,
    MarketDataError,
    MarketDataProvider,
    SpotTicker,
    utc_now_iso,
)

log = get_logger("market.providers")

USER_AGENT = "bitcoin-ai-platform/2.0 (research; public market data)"


def _to_utc_naive(ts_seconds: float) -> datetime:
    return datetime.fromtimestamp(float(ts_seconds), tz=timezone.utc).replace(tzinfo=None)


class _HttpProvider(MarketDataProvider):
    """Shared HTTP plumbing with consistent error wrapping."""

    base_url: str = ""
    #: whether the provider returns real open/high/low values
    provides_ohlc: bool = True

    def __init__(self, session: Optional[requests.Session] = None, timeout: Optional[int] = None) -> None:
        settings = get_settings()
        self.timeout = timeout or settings.http_timeout
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    def _get_json(self, url: str, params: Optional[Dict[str, Any]] = None) -> Any:
        try:
            resp = self.session.get(url, params=params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise MarketDataError(f"{self.name}: network error ({exc.__class__.__name__})") from exc
        if resp.status_code == 429:
            raise MarketDataError(f"{self.name}: rate limited (HTTP 429)")
        if resp.status_code >= 400:
            raise MarketDataError(f"{self.name}: HTTP {resp.status_code}")
        try:
            return resp.json()
        except ValueError as exc:
            raise MarketDataError(f"{self.name}: invalid JSON response") from exc

    @staticmethod
    def _frame(rows: List[list], has_ohlc: bool = True) -> pd.DataFrame:
        cols = OHLCV_COLUMNS if has_ohlc else ["timestamp", "close", "volume"]
        df = pd.DataFrame(rows, columns=cols)
        # Timestamps arrive as naive UTC datetimes; keep them as datetimes.
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_localize(None)
        for c in cols:
            if c != "timestamp":
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if not has_ohlc:
            df["open"] = float("nan")
            df["high"] = float("nan")
            df["low"] = float("nan")
        return df[OHLCV_COLUMNS]


# ---------------------------------------------------------------------------
# Binance
# ---------------------------------------------------------------------------
class BinanceProvider(_HttpProvider):
    name = "binance"
    label = "Binance Spot (public REST)"
    base_url = "https://api.binance.com"
    description = (
        "Daily/intraday OHLCV klines for the BTCUSDT spot pair. USDT is a USD-pegged "
        "stablecoin, so BTCUSDT is used as the BTC/USD proxy. Public endpoint, no API key."
    )
    _symbols = {"BTC/USD": "BTCUSDT", "BTC/USDT": "BTCUSDT"}
    _intervals = {"1h": "1h", "4h": "4h", "1d": "1d", "1w": "1w"}

    def _pair(self, symbol: str) -> str:
        try:
            return self._symbols[symbol.upper()]
        except KeyError as exc:
            raise MarketDataError(f"binance: unsupported symbol {symbol}") from exc

    def fetch_ohlcv(self, symbol, interval, start=None, end=None, limit=None) -> pd.DataFrame:
        if interval not in self.supported_intervals:
            raise MarketDataError(f"binance: unsupported interval {interval}")
        pair = self._pair(symbol)
        step_ms = INTERVAL_MINUTES[interval] * 60_000
        start_ms = int(start.replace(tzinfo=timezone.utc).timestamp() * 1000) if start else None
        end_ms = int(end.replace(tzinfo=timezone.utc).timestamp() * 1000) if end else None
        page = 1000 if limit is None else int(min(limit, 1000))
        rows: List[list] = []
        url = f"{self.base_url}/api/v3/klines"
        for _ in range(60):  # hard safety cap: 60k bars
            params: Dict[str, Any] = {"symbol": pair, "interval": self._intervals[interval], "limit": page}
            if start_ms is not None:
                params["startTime"] = start_ms
            if end_ms is not None:
                params["endTime"] = end_ms
            batch = self._get_json(url, params)
            if not isinstance(batch, list):
                raise MarketDataError("binance: unexpected klines payload")
            if not batch:
                break
            rows.extend(
                [
                    _to_utc_naive(k[0] / 1000.0),
                    float(k[1]),
                    float(k[2]),
                    float(k[3]),
                    float(k[4]),
                    float(k[5]),
                ]
                for k in batch
            )
            if len(batch) < page:
                break
            next_start = int(batch[-1][0]) + step_ms
            if end_ms is not None and next_start > end_ms:
                break
            start_ms = next_start
            if len(rows) >= 60_000:
                break
        return self._frame(rows)

    def fetch_ticker(self, symbol: str) -> SpotTicker:
        pair = self._pair(symbol)
        data = self._get_json(f"{self.base_url}/api/v3/ticker/24hr", {"symbol": pair})
        if not isinstance(data, dict) or "lastPrice" not in data:
            raise MarketDataError("binance: unexpected ticker payload")

        def _f(key: str) -> Optional[float]:
            try:
                return float(data[key])
            except (KeyError, TypeError, ValueError):
                return None

        return SpotTicker(
            symbol=symbol,
            price=float(data["lastPrice"]),
            change_24h_pct=_f("priceChangePercent"),
            volume_24h=_f("volume"),
            quote_volume_24h=_f("quoteVolume"),
            high_24h=_f("highPrice"),
            low_24h=_f("lowPrice"),
            provider=self.name,
            provider_label=self.label,
            fetched_at=utc_now_iso(),
        )


# ---------------------------------------------------------------------------
# Kraken
# ---------------------------------------------------------------------------
class KrakenProvider(_HttpProvider):
    name = "kraken"
    label = "Kraken Spot (public REST)"
    base_url = "https://api.kraken.com"
    description = (
        "OHLCV candles for the XBTUSD pair from Kraken's public market data API. "
        "No API key required."
    )
    _pairs = {"BTC/USD": "XBTUSD", "BTC/USDT": "XBTUSD"}
    _intervals = {"1h": 60, "4h": 240, "1d": 1440, "1w": 10080}

    def _pair(self, symbol: str) -> str:
        try:
            return self._pairs[symbol.upper()]
        except KeyError as exc:
            raise MarketDataError(f"kraken: unsupported symbol {symbol}") from exc

    def fetch_ohlcv(self, symbol, interval, start=None, end=None, limit=None) -> pd.DataFrame:
        if interval not in self.supported_intervals:
            raise MarketDataError(f"kraken: unsupported interval {interval}")
        pair = self._pair(symbol)
        since = int(start.replace(tzinfo=timezone.utc).timestamp()) if start else 0
        end_ts = int(end.replace(tzinfo=timezone.utc).timestamp()) if end else int(time.time())
        rows: List[list] = []
        url = f"{self.base_url}/0/public/OHLC"
        cursor = since
        for _ in range(80):
            payload = self._get_json(url, {"pair": pair, "interval": self._intervals[interval], "since": cursor})
            if not isinstance(payload, dict) or payload.get("error"):
                raise MarketDataError(f"kraken: {'; '.join(payload.get('error', ['bad payload']))}")
            result = payload.get("result", {})
            keys = [k for k in result if k != "last"]
            if not keys:
                break
            batch = result[keys[0]]
            if not batch:
                break
            for k in batch:
                ts = int(k[0])
                if ts > end_ts:
                    continue
                rows.append([_to_utc_naive(ts), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[6])])
            last = int(result.get("last", 0))
            if len(batch) < 2 or last <= cursor or last > end_ts:
                break
            cursor = last
            time.sleep(0.35)  # Kraken public rate limit (~1 req/s)
        if limit is not None and len(rows) > limit:
            rows = rows[-int(limit):]
        return self._frame(rows)

    def fetch_ticker(self, symbol: str) -> SpotTicker:
        pair = self._pair(symbol)
        payload = self._get_json(f"{self.base_url}/0/public/Ticker", {"pair": pair})
        if not isinstance(payload, dict) or payload.get("error"):
            raise MarketDataError("kraken: unexpected ticker payload")
        result = payload["result"]
        key = next(k for k in result if k != "last")

        def _f(v: Any) -> Optional[float]:
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        t = result[key]
        return SpotTicker(
            symbol=symbol,
            price=_f(t["c"][0]) or float("nan"),
            change_24h_pct=None,  # Kraken ticker has no true rolling 24h change field
            volume_24h=_f(t["v"][1]),
            quote_volume_24h=None,
            high_24h=_f(t["h"][1]),
            low_24h=_f(t["l"][1]),
            provider=self.name,
            provider_label=self.label,
            fetched_at=utc_now_iso(),
        )


# ---------------------------------------------------------------------------
# Coinbase
# ---------------------------------------------------------------------------
class CoinbaseProvider(_HttpProvider):
    name = "coinbase"
    label = "Coinbase Exchange (public REST)"
    base_url = "https://api.exchange.coinbase.com"
    description = (
        "OHLCV candles for the BTC-USD product from Coinbase Exchange public market data. "
        "Supports hourly and daily candles (max 300 candles per request, paginated)."
    )
    _pairs = {"BTC/USD": "BTC-USD", "BTC/USDT": "BTC-USD"}
    _intervals = {"1h": 3600, "1d": 86400}
    supported_intervals = ("1h", "1d")

    def _pair(self, symbol: str) -> str:
        try:
            return self._pairs[symbol.upper()]
        except KeyError as exc:
            raise MarketDataError(f"coinbase: unsupported symbol {symbol}") from exc

    def fetch_ohlcv(self, symbol, interval, start=None, end=None, limit=None) -> pd.DataFrame:
        if interval not in self.supported_intervals:
            raise MarketDataError(f"coinbase: unsupported interval {interval}")
        pair = self._pair(symbol)
        gran = self._intervals[interval]
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        end_dt = (end or now)
        start_dt = start or (end_dt - timedelta(seconds=gran * 299))
        rows: List[list] = []
        cur = start_dt
        url = f"{self.base_url}/products/{pair}/candles"
        for _ in range(80):
            if cur >= end_dt:
                break
            chunk_end = min(cur + timedelta(seconds=gran * 300), end_dt)
            batch = self._get_json(
                url,
                {"granularity": gran, "start": cur.replace(tzinfo=timezone.utc).isoformat(), "end": chunk_end.replace(tzinfo=timezone.utc).isoformat()},
            )
            if not isinstance(batch, list):
                raise MarketDataError("coinbase: unexpected candles payload")
            for k in batch:  # [time, low, high, open, close, volume]
                rows.append([_to_utc_naive(k[0]), float(k[3]), float(k[2]), float(k[1]), float(k[4]), float(k[5])])
            cur = chunk_end
            time.sleep(0.12)
        rows.sort(key=lambda r: r[0])
        if limit is not None and len(rows) > limit:
            rows = rows[-int(limit):]
        return self._frame(rows)

    def fetch_ticker(self, symbol: str) -> SpotTicker:
        pair = self._pair(symbol)
        data = self._get_json(f"https://api.coinbase.com/v2/prices/{pair}/spot")
        try:
            price = float(data["data"]["amount"])
        except (KeyError, TypeError, ValueError) as exc:
            raise MarketDataError("coinbase: unexpected spot payload") from exc
        return SpotTicker(
            symbol=symbol,
            price=price,
            change_24h_pct=None,
            volume_24h=None,
            quote_volume_24h=None,
            high_24h=None,
            low_24h=None,
            provider=self.name,
            provider_label=self.label,
            fetched_at=utc_now_iso(),
        )


# ---------------------------------------------------------------------------
# CoinGecko (last-resort fallback: daily close/volume only, no OHLC)
# ---------------------------------------------------------------------------
class CoinGeckoProvider(_HttpProvider):
    name = "coingecko"
    label = "CoinGecko (public API)"
    base_url = "https://api.coingecko.com/api/v3"
    description = (
        "Last-resort fallback. Daily market-chart data provides close price and volume only; "
        "open/high/low are NOT provided and are stored as missing (never fabricated)."
    )
    provides_ohlc = False
    supported_intervals = ("1d",)
    _ids = {"BTC/USD": "bitcoin", "BTC/USDT": "bitcoin"}

    def _coin(self, symbol: str) -> str:
        try:
            return self._ids[symbol.upper()]
        except KeyError as exc:
            raise MarketDataError(f"coingecko: unsupported symbol {symbol}") from exc

    def _headers(self) -> Dict[str, str]:
        key = get_settings().coingecko_api_key
        return {"x-cg-demo-api-key": key} if key else {}

    def _get(self, path: str, params: Dict[str, Any]) -> Any:
        try:
            resp = self.session.get(f"{self.base_url}{path}", params=params, headers=self._headers(), timeout=self.timeout)
        except requests.RequestException as exc:
            raise MarketDataError(f"coingecko: network error ({exc.__class__.__name__})") from exc
        if resp.status_code >= 400:
            raise MarketDataError(f"coingecko: HTTP {resp.status_code}")
        try:
            return resp.json()
        except ValueError as exc:
            raise MarketDataError("coingecko: invalid JSON response") from exc

    def fetch_ohlcv(self, symbol, interval, start=None, end=None, limit=None) -> pd.DataFrame:
        if interval != "1d":
            raise MarketDataError(f"coingecko: unsupported interval {interval} (only 1d close/volume)")
        coin = self._coin(symbol)
        payload = self._get(f"/coins/{coin}/market_chart", {"vs_currency": "usd", "days": "max", "interval": "daily"})
        prices = payload.get("prices") or []
        volumes = payload.get("total_volumes") or []
        if not prices:
            raise MarketDataError("coingecko: empty market chart")
        vol_by_day = {pd.Timestamp(_to_utc_naive(ts / 1000.0)).normalize(): float(v) for ts, v in volumes}
        rows = []
        seen = set()
        for ts, price in prices:
            day = pd.Timestamp(_to_utc_naive(ts / 1000.0)).normalize()
            if day in seen:
                continue
            seen.add(day)
            if start is not None and day < pd.Timestamp(start):
                continue
            if end is not None and day > pd.Timestamp(end):
                continue
            rows.append([day.to_pydatetime(), float(price), vol_by_day.get(day, float("nan"))])
        if limit is not None and len(rows) > limit:
            rows = rows[-int(limit):]
        return self._frame(rows, has_ohlc=False)

    def fetch_ticker(self, symbol: str) -> SpotTicker:
        coin = self._coin(symbol)
        payload = self._get(
            "/simple/price",
            {"ids": coin, "vs_currencies": "usd", "include_24hr_vol": "true", "include_24hr_change": "true"},
        )
        try:
            d = payload[coin]
            return SpotTicker(
                symbol=symbol,
                price=float(d["usd"]),
                change_24h_pct=float(d["usd_24h_change"]) if d.get("usd_24h_change") is not None else None,
                volume_24h=None,
                quote_volume_24h=float(d["usd_24h_vol"]) if d.get("usd_24h_vol") is not None else None,
                high_24h=None,
                low_24h=None,
                provider=self.name,
                provider_label=self.label,
                fetched_at=utc_now_iso(),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise MarketDataError("coingecko: unexpected price payload") from exc
