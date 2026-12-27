"""2. Market Analysis - candlesticks, volume, overlays and a technical indicator dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.ui import (
    esc,
    fmt_num,
    fmt_pct,
    fmt_time,
    fmt_usd,
    kpi,
    meta_grid,
    mini_table,
    note,
    page_header,
    section,
    status_pill_html,
)
from features import indicators as ind
from services import dashboard_service as svc
from visualization import charts

OVERLAY_OPTIONS = ["SMA 20", "SMA 50", "EMA 12", "EMA 26", "Bollinger Bands"]


def render() -> None:
    page_header(
        "Market Analysis",
        "Interactive candlesticks, volume and technical indicators across multiple timeframes. All indicators are causal - they only use data up to each bar.",
    )

    c1, c2, c3, c4 = st.columns([2.0, 1.0, 2.6, 0.9], vertical_alignment="bottom")
    interval = c1.segmented_control("Interval", ["1h", "4h", "1d", "1w"], default="1d", key="ma_interval") or "1d"
    bars = c2.selectbox("Lookback (bars)", [90, 180, 365, 730], index=1, key="ma_bars")
    overlays = c3.multiselect("Chart overlays", OVERLAY_OPTIONS, default=["SMA 20", "SMA 50", "Bollinger Bands"], key="ma_overlays")
    refresh_clicked = c4.button("Refresh data", type="primary", width="stretch", key="ma_refresh")

    force = bool(st.session_state.pop("force_data_refresh", False))
    if refresh_clicked:
        svc.load_window.clear()
        svc.load_ticker.clear()
        st.session_state["force_data_refresh"] = True
        st.rerun()

    try:
        md = svc.load_window(interval, int(bars), force)
    except Exception as exc:
        note(f"<b>Market data is unavailable.</b> {esc(exc)}", "danger")
        return

    df = md.frame
    last = df.iloc[-1]
    first_close = float(df["close"].iloc[0])
    period_change = (float(last["close"]) / first_close - 1.0) * 100.0 if first_close else float("nan")

    k1, k2, k3, k4, k5 = st.columns(5)
    kpi(k1, "Last Close", fmt_usd(float(last["close"])), delta=period_change, sub=f"change over {len(df)} bars ({interval})", tone="")
    has_ohlc = md.has_ohlc and all(c in df.columns and df[c].notna().any() for c in ("open", "high", "low"))
    if has_ohlc:
        kpi(k2, "Period High", fmt_usd(float(df["high"].max())), sub="highest traded price in window", tone="green")
        kpi(k3, "Period Low", fmt_usd(float(df["low"].min())), sub="lowest traded price in window", tone="red")
    else:
        kpi(k2, "Period High", fmt_usd(float(df["close"].max())), sub="highest close (no OHLC from provider)", tone="green")
        kpi(k3, "Period Low", fmt_usd(float(df["close"].min())), sub="lowest close (no OHLC from provider)", tone="red")
    vol_sum = float(df["volume"].sum()) if "volume" in df.columns and df["volume"].notna().any() else None
    kpi(k4, f"Volume ({len(df)} bars)", f"{vol_sum:,.0f} BTC" if vol_sum is not None else "n/a", sub="sum of bar volume", tone="cyan")
    kpi(k5, "Last Bar (UTC)", pd.Timestamp(last["timestamp"]).strftime("%b %d, %H:%M"), sub=f"source: {md.provider}", tone="violet", small=True)

    pills = status_pill_html(md.status)
    st.markdown(
        f'<div class="note"><span style="margin-right:10px">{pills}</span><b>Source:</b> {esc(md.provider_label)} &nbsp;·&nbsp; '
        f'<b>Fetched:</b> {esc(fmt_time(md.fetched_at))} &nbsp;·&nbsp; <b>Latency:</b> {md.latency_ms:.0f} ms &nbsp;·&nbsp; '
        f'<b>Rows:</b> {md.rows:,} &nbsp;·&nbsp; <b>Missing bars in range:</b> {md.missing_bars}</div>',
        unsafe_allow_html=True,
    )
    for w in md.warnings[:4]:
        note(esc(w), "warn")

    tab_candles, tab_tech = st.tabs(["Candlestick Studio", "Technical Dashboard"])

    with tab_candles:
        sma_w = [int(x.split()[1]) for x in overlays if x.startswith("SMA")]
        ema_w = [int(x.split()[1]) for x in overlays if x.startswith("EMA")]
        bb = (20, 2.0) if "Bollinger Bands" in overlays else None
        with st.container(border=True):
            st.plotly_chart(
                charts.candlestick_chart(df, sma_windows=sma_w, ema_windows=ema_w, bollinger=bb, height=540, show_volume=True),
                width="stretch",
                config={"displaylogo": False, "scrollZoom": True},
            )
        if not has_ohlc:
            note("This data provider does not supply open/high/low values, so a close-price area chart is shown instead of candlesticks.", "warn")

        section("Oscillator close-up", "RSI and MACD on the selected timeframe")
        with st.container(border=True):
            st.plotly_chart(charts.rsi_macd_chart(df, height=430, lookback=min(len(df), 180)), width="stretch", config={"displaylogo": False})

    with tab_tech:
        with st.container(border=True):
            st.plotly_chart(
                charts.technical_chart(df, height=780, lookback=min(len(df), int(bars))),
                width="stretch",
                config={"displaylogo": False, "scrollZoom": True},
            )
        section("Indicator snapshot", "latest values")
        close = df["close"].astype(float)
        rsi14 = ind.rsi(close, 14)
        macd_df = ind.macd(close, 12, 26, 9)
        bb_df = ind.bollinger(close, 20, 2.0)
        items = [
            ("RSI (14)", fmt_num(float(rsi14.iloc[-1]), 1)),
            ("MACD line", fmt_num(float(macd_df["macd"].iloc[-1]), 2)),
            ("MACD signal", fmt_num(float(macd_df["macd_signal"].iloc[-1]), 2)),
            ("MACD histogram", fmt_num(float(macd_df["macd_hist"].iloc[-1]), 2)),
            ("Bollinger upper (20, 2σ)", fmt_usd(float(bb_df["bb_upper"].iloc[-1]))),
            ("Bollinger lower (20, 2σ)", fmt_usd(float(bb_df["bb_lower"].iloc[-1]))),
            ("Bollinger bandwidth", fmt_pct(float(bb_df["bb_width"].iloc[-1]) * 100.0, 2, signed=False)),
            ("SMA 20", fmt_usd(float(ind.sma(close, 20).iloc[-1]))),
            ("SMA 50", fmt_usd(float(ind.sma(close, 50).iloc[-1]))),
            ("EMA 12", fmt_usd(float(ind.ema(close, 12).iloc[-1]))),
            ("EMA 26", fmt_usd(float(ind.ema(close, 26).iloc[-1]))),
            ("Momentum (20 bars)", fmt_pct(float(ind.momentum(close, 20).iloc[-1]) * 100.0)),
        ]
        if has_ohlc:
            atr14 = float(ind.atr(df["high"].astype(float), df["low"].astype(float), close, 14).iloc[-1])
            items.append(("ATR (14)", fmt_usd(atr14)))
            items.append(("ATR % of price", fmt_pct(atr14 / float(close.iloc[-1]) * 100.0, 2, signed=False)))
        else:
            items.append(("ATR (14)", "n/a (no OHLC)"))
        items.append(("20-bar realised volatility (annualised)", fmt_pct(float(ind.rolling_volatility(np.log(close / close.shift(1)), 20).iloc[-1]) * 100.0, 1, signed=False)))
        items.append(("60-bar realised volatility (annualised)", fmt_pct(float(ind.rolling_volatility(np.log(close / close.shift(1)), 60).iloc[-1]) * 100.0, 1, signed=False)))
        meta_grid(items)
        note(
            "How to read this: RSI above 70 is conventionally 'overbought' and below 30 'oversold'; MACD histogram sign shows momentum direction; "
            "Bollinger %B locates price inside the bands; ATR measures typical bar range. None of these is a standalone trading signal.",
            "info",
        )
