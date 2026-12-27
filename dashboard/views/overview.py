"""1. Market Overview - live snapshot, trend regime, price history, forecast teaser."""
from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from dashboard.ui import (
    esc,
    fmt_compact,
    fmt_num,
    fmt_pct,
    fmt_time,
    fmt_usd,
    kpi,
    meta_grid,
    mini_table,
    note,
    page_header,
    pill_html,
    section,
    status_pill_html,
)
from features import indicators as ind
from services import dashboard_service as svc
from visualization import charts


def _snapshot_from_daily(md):
    from services.dashboard_service import OverviewSnapshot

    close = md.frame["close"].astype(float).reset_index(drop=True)
    last = float(close.iloc[-1])

    def _pct(days: int) -> Optional[float]:
        if len(close) > days and close.iloc[-1 - days] > 0:
            return float(close.iloc[-1] / close.iloc[-1 - days] - 1.0) * 100.0
        return None

    vol_scale = float(md.frame["volume"].iloc[-1]) if "volume" in md.frame else None
    s20 = close.rolling(20).mean().iloc[-1]
    s50 = close.rolling(50).mean().iloc[-1]
    if pd.notna(s20) and pd.notna(s50):
        if last > s20 > s50:
            label, detail = "Bullish", "Price above rising 20-day and 50-day moving averages"
        elif last < s20 < s50:
            label, detail = "Bearish", "Price below falling 20-day and 50-day moving averages"
        else:
            label, detail = "Neutral", "Price and moving averages are mixed (no clear trend)"
    else:
        label, detail = "Insufficient history", "Not enough daily bars to classify the trend"
    return OverviewSnapshot(
        price=last,
        change_24h_pct=_pct(1),
        volume_24h=vol_scale,
        quote_volume_24h=None,
        high_24h=float(md.frame["high"].iloc[-1]) if "high" in md.frame and md.frame["high"].notna().all() else None,
        low_24h=float(md.frame["low"].iloc[-1]) if "low" in md.frame and md.frame["low"].notna().all() else None,
        trend_label=label,
        trend_detail=detail,
        last_bar=pd.Timestamp(md.frame["timestamp"].iloc[-1]).strftime("%Y-%m-%d"),
        change_7d_pct=_pct(7),
        change_30d_pct=_pct(30),
        provider=md.provider,
        provider_label=md.provider_label,
        fetched_at=md.fetched_at,
        status=md.status,
        warnings=list(md.warnings),
    )


def _trend_tone(label: str) -> str:
    return {"Bullish": "green", "Bearish": "red"}.get(label, "cyan")


def render() -> None:
    page_header(
        "Market Overview",
        "Live Bitcoin snapshot, trend regime and historical price action - sourced from public exchange APIs with explicit provenance.",
    )

    md = None
    ticker = None
    error_msg = None
    try:
        md = svc.load_window("1d", 420)
    except Exception as exc:  # MarketDataUnavailable or unexpected
        error_msg = str(exc)
    try:
        ticker = svc.load_ticker()
    except Exception as exc:
        if error_msg is None:
            error_msg = str(exc)

    if md is None and ticker is None:
        note(f"<b>Market data is unavailable.</b> {esc(error_msg)}. Check your network connection and try refreshing from the Data Center.", "danger")
        return

    daily: pd.DataFrame = md.frame if md is not None else pd.DataFrame()
    snap = svc.build_overview(ticker, daily) if (ticker is not None and md is not None) else _snapshot_from_daily(md)
    if ticker is None and md is not None:
        note("Live ticker endpoint is unavailable right now - figures below are derived from the latest cached daily candles.", "warn")

    # ---------------- KPI row 1 ----------------
    c1, c2, c3, c4, c5 = st.columns(5)
    kpi(c1, "BTC / USD", fmt_usd(snap.price), delta=snap.change_24h_pct, sub="24h change" if snap.change_24h_pct is not None else "24h change n/a", tone="")
    kpi(c2, "24h Trading Volume", f"{fmt_compact(snap.volume_24h)} BTC", sub=("≈ " + fmt_usd(snap.quote_volume_24h, 0) if snap.quote_volume_24h else "base volume"), tone="cyan")
    hi = fmt_usd(snap.high_24h) if snap.high_24h else "n/a"
    lo = fmt_usd(snap.low_24h) if snap.low_24h else "n/a"
    kpi(c3, "24h High / Low", f"{hi} / {lo}", small=True, sub="rolling 24-hour range", tone="violet")
    kpi(c4, "7-Day Change", fmt_pct(snap.change_7d_pct), delta=snap.change_7d_pct, sub="close vs 7 days ago", tone="green" if (snap.change_7d_pct or 0) >= 0 else "red")
    kpi(c5, "30-Day Change", fmt_pct(snap.change_30d_pct), delta=snap.change_30d_pct, sub="close vs 30 days ago", tone="green" if (snap.change_30d_pct or 0) >= 0 else "red")

    # ---------------- KPI row 2 ----------------
    close = daily["close"].astype(float).reset_index(drop=True)
    rsi14 = float(ind.rsi(close, 14).iloc[-1]) if len(close) > 20 else float("nan")
    vol30 = float(ind.rolling_volatility(_log_ret(close), 30).iloc[-1]) if len(close) > 35 else float("nan")
    lookback = close.tail(365)
    drawdown = float((close.iloc[-1] / lookback.max() - 1.0) * 100.0) if len(lookback) else float("nan")

    r1, r2, r3, r4 = st.columns(4)
    trend_kind = {"Bullish": "bullish", "Bearish": "bearish"}.get(snap.trend_label, "cached")
    r1.markdown(
        f'<div class="kpi {_trend_tone(snap.trend_label)}"><div class="label">Market Trend Regime</div>'
        f'<div style="margin-top:8px">{pill_html(snap.trend_label, trend_kind, big=True)}</div>'
        f'<div class="foot"><span class="sub">{esc(snap.trend_detail)}</span></div></div>',
        unsafe_allow_html=True,
    )
    kpi(r2, "RSI (14, daily)", fmt_num(rsi14, 1), sub="70+ overbought · 30- oversold", tone="cyan")
    kpi(r3, "30D Realised Volatility", fmt_pct(vol30 * 100.0, 1, signed=False) if vol30 == vol30 else "n/a", sub="annualised, log returns", tone="violet")
    kpi(r4, "Drawdown from 1Y High", fmt_pct(drawdown, 1), sub=f"1Y high {fmt_usd(float(lookback.max()))}", tone="red" if drawdown < -20 else "cyan")

    # ---------------- Provenance strip ----------------
    section("Data provenance", "transparent sourcing")
    pill = status_pill_html(snap.status)
    st.markdown(
        f'<div class="note"><span style="margin-right:10px">{pill}</span> '
        f'<b>Source:</b> {esc(snap.provider_label)} &nbsp;·&nbsp; <b>Ticker fetched:</b> {esc(fmt_time(snap.fetched_at))} &nbsp;·&nbsp; '
        f'<b>Last completed daily bar:</b> {esc(snap.last_bar)}</div>',
        unsafe_allow_html=True,
    )
    for w in snap.warnings:
        note(esc(w), "warn")

    # ---------------- Price history ----------------
    section("Price history", "close price, USD")
    range_choice = st.segmented_control("Range", ["90D", "180D", "365D", "All"], default="365D", key="overview_range", label_visibility="collapsed") or "365D"
    days = {"90D": 90, "180D": 180, "365D": 365, "All": 1300}[range_choice]
    hist = daily.tail(days)
    with st.container(border=True):
        st.plotly_chart(charts.price_area_chart(hist, height=360), width="stretch", config={"displayModeBar": False})

    # ---------------- Bottom: structure + forecast teaser ----------------
    left, right = st.columns([1.15, 1])
    with left:
        section("Market structure", "daily timeframe")
        with st.container(border=True):
            rows = []
            if len(close) >= 60:
                s20 = float(ind.sma(close, 20).iloc[-1])
                s50 = float(ind.sma(close, 50).iloc[-1])
                m = ind.macd(close, 12, 26, 9)
                bb = ind.bollinger(close, 20, 2.0)
                atr_pct = float((ind.atr(daily["high"].astype(float), daily["low"].astype(float), daily["close"].astype(float), 14).iloc[-1] / close.iloc[-1]) * 100.0) if md.has_ohlc else float("nan")
                last = float(close.iloc[-1])
                rows = [
                    ("Price vs SMA 20", fmt_pct((last / s20 - 1) * 100.0), "up" if last >= s20 else "down"),
                    ("Price vs SMA 50", fmt_pct((last / s50 - 1) * 100.0), "up" if last >= s50 else "down"),
                    ("MACD histogram", fmt_num(float(m["macd_hist"].iloc[-1]), 2), "up" if float(m["macd_hist"].iloc[-1]) >= 0 else "down"),
                    ("Bollinger %B (20, 2σ)", fmt_num(float(bb["bb_pct_b"].iloc[-1]), 3), ""),
                    ("ATR (14) as % of price", fmt_pct(atr_pct, 2, signed=False) if atr_pct == atr_pct else "n/a (no OHLC)", ""),
                    ("30D realised volatility", fmt_pct(vol30 * 100.0, 1, signed=False) if vol30 == vol30 else "n/a", ""),
                ]
            if rows:
                mini_table(["Indicator", "Value"], [[esc(a), f'<span class="mono {c}">{esc(b)}</span>'] for a, b, c in rows])
            else:
                note("Not enough daily history to compute market structure indicators.", "warn")

    with right:
        section("Latest AI forecasts", "from the newest training run")
        manifest = svc.load_manifest()
        with st.container(border=True):
            if not manifest:
                note("No trained models found yet. Generate them with <code>python -m forecasting.train</code> and refresh this page.", "warn")
            else:
                recs = [r for r in manifest["models"] if r.get("latest")]
                if recs:
                    first_model = recs[0]["model"]
                    subset = sorted([r for r in recs if r["model"] == first_model], key=lambda r: r["horizon"])
                    rows = []
                    for r in subset:
                        lt = r["latest"]
                        chg = lt["expected_change_pct"]
                        cls = "up" if chg > 0 else "down"
                        rows.append(
                            [
                                f'<span class="mono">+{r["horizon"]}d</span>',
                                esc(lt["target_date"]),
                                f'<span class="mono">{esc(fmt_usd(lt["predicted_price"]))}</span>',
                                f'<span class="mono {cls}">{esc(fmt_pct(chg))}</span>',
                            ]
                        )
                    mini_table(["Horizon", "Target date", f"{subset[0]['label']} forecast", "Expected"], rows)
                    note(
                        f"Model <b>{esc(subset[0]['label'])}</b> · run <span class='inline-code'>{esc(manifest['run_id'])}</span> · origin close "
                        f"<b>{esc(fmt_usd(subset[0]['latest']['origin_close']))}</b> on {esc(subset[0]['latest']['origin_date'])}. "
                        "Single-model point estimates are shown here as a teaser - open the <b>AI Prediction Center</b> for intervals, model choices and uncertainty.",
                        "info",
                    )
                else:
                    note("The newest run has no latest forecasts stored.", "warn")

    note(
        "<b>Not financial advice.</b> Bitcoin is highly volatile. Forecasts are statistical estimates with wide, calibrated uncertainty - see the "
        "AI Prediction Center and the Limitations section of the README.",
        "warn",
    )


def _log_ret(close: pd.Series) -> pd.Series:
    import numpy as np

    return pd.Series(np.log(close / close.shift(1)))
