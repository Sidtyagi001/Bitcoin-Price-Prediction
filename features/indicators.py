"""Causal technical indicators.

Every function is a pure transformation of a chronological ``pandas`` Series
(or OHLC Series). The value at row ``t`` depends only on rows ``<= t`` - never
on future data - which is what makes them safe for forecasting features.

Wilder-style indicators (RSI, ATR) use ``ewm(alpha=1/window, adjust=False)``,
matching the standard recursive definition.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 365  # crypto trades every day


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average."""
    return series.rolling(window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder smoothing), values 0-100."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    out = out.where(avg_loss != 0.0, 100.0)  # only gains -> RSI 100
    out = out.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)  # flat -> 50
    return out


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line, signal line and histogram."""
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame(
        {"macd": macd_line, "macd_signal": signal_line, "macd_hist": macd_line - signal_line}
    )


def bollinger(close: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands: middle/upper/lower bands, bandwidth and %B."""
    mid = sma(close, window)
    std = close.rolling(window, min_periods=window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower) / mid
    pct_b = (close - lower) / (upper - lower).replace(0.0, np.nan)
    return pd.DataFrame({"bb_mid": mid, "bb_upper": upper, "bb_lower": lower, "bb_width": width, "bb_pct_b": pct_b})


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True Range: max(H-L, |H-prevC|, |L-prevC|)."""
    prev_close = close.shift(1)
    return pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average True Range (Wilder smoothing)."""
    return true_range(high, low, close).ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


def rolling_volatility(log_returns: pd.Series, window: int, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> pd.Series:
    """Annualised rolling standard deviation of log returns."""
    return log_returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(periods_per_year)


def momentum(close: pd.Series, window: int) -> pd.Series:
    """Simple price momentum: close / close[t-window] - 1."""
    return close / close.shift(window) - 1.0


def volume_sma_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """Log ratio of current volume to its moving average."""
    return np.log((volume + 1.0) / (sma(volume, window) + 1.0))


def volume_zscore(volume: pd.Series, window: int = 20) -> pd.Series:
    """Rolling z-score of volume."""
    mean = sma(volume, window)
    std = volume.rolling(window, min_periods=window).std(ddof=0).replace(0.0, np.nan)
    return (volume - mean) / std


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume."""
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def obv_slope(close: pd.Series, volume: pd.Series, window: int = 10) -> pd.Series:
    """Scale-free OBV trend: OBV change over ``window`` bars / total volume."""
    o = obv(close, volume)
    denom = volume.rolling(window, min_periods=window).sum().replace(0.0, np.nan)
    return o.diff(window) / denom
