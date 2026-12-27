"""Market data integration: providers, validation, caching and failover."""
from market.base import (
    INTERVAL_MINUTES,
    OHLCV_COLUMNS,
    SUPPORTED_INTERVALS,
    MarketData,
    MarketDataError,
    MarketDataProvider,
    MarketDataUnavailable,
    SpotTicker,
)
from market.engine import MarketDataEngine, validate_ohlcv

__all__ = [
    "INTERVAL_MINUTES",
    "OHLCV_COLUMNS",
    "SUPPORTED_INTERVALS",
    "MarketData",
    "MarketDataEngine",
    "MarketDataError",
    "MarketDataProvider",
    "MarketDataUnavailable",
    "SpotTicker",
    "validate_ohlcv",
]
