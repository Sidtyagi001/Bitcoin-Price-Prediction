"""Market data abstractions: canonical schema, provider protocol, data classes."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

# Canonical OHLCV schema returned by every provider.
OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]

# Intervals supported by the platform and their length in minutes.
INTERVAL_MINUTES: Dict[str, int] = {"1h": 60, "4h": 240, "1d": 1440, "1w": 10080}
SUPPORTED_INTERVALS = tuple(INTERVAL_MINUTES)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


class MarketDataError(Exception):
    """Raised when market data cannot be retrieved or validated."""


class MarketDataUnavailable(MarketDataError):
    """Raised when every provider failed and no cache is available."""


@dataclass
class MarketData:
    """A validated OHLCV frame plus full provenance information.

    ``status`` is one of:
      * ``live``         - fetched from a provider during this call
      * ``cached``       - served from a cache that is still within its TTL
      * ``stale_cache``  - providers failed (or were not asked) and the cache
                           is older than the TTL; served with a warning
      * ``fallback``     - live data served by a lower-priority provider
                           because higher-priority providers failed
    """

    frame: pd.DataFrame
    symbol: str
    interval: str
    provider: str
    provider_label: str
    fetched_at: str
    status: str
    latency_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)
    missing_bars: int = 0
    expected_bars: int = 0
    has_ohlc: bool = True

    @property
    def is_live(self) -> bool:
        return self.status in ("live", "fallback")

    @property
    def last_bar_time(self) -> pd.Timestamp:
        return pd.Timestamp(self.frame["timestamp"].iloc[-1])

    @property
    def rows(self) -> int:
        return int(len(self.frame))


@dataclass
class SpotTicker:
    """Latest spot price snapshot."""

    symbol: str
    price: float
    change_24h_pct: Optional[float]
    volume_24h: Optional[float]
    quote_volume_24h: Optional[float]
    high_24h: Optional[float]
    low_24h: Optional[float]
    provider: str
    provider_label: str
    fetched_at: str
    status: str = "live"
    warnings: List[str] = field(default_factory=list)


class MarketDataProvider(ABC):
    """Interface implemented by every market data provider."""

    name: str = "base"
    label: str = "Base provider"
    #: intervals this provider can serve (canonical names)
    supported_intervals: tuple = SUPPORTED_INTERVALS
    #: human readable description of the data and its provenance
    description: str = ""

    @abstractmethod
    def fetch_ohlcv(
        self,
        symbol: str,
        interval: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Return a DataFrame with :data:`OHLCV_COLUMNS` sorted ascending."""

    @abstractmethod
    def fetch_ticker(self, symbol: str) -> SpotTicker:
        """Return the latest spot price snapshot for ``symbol``."""
