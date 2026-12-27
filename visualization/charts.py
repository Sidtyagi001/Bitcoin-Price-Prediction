"""Plotly chart builders used by the dashboard.

Every function returns a ``plotly.graph_objects.Figure`` and never raises on
empty input - it returns a muted placeholder instead.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from features import indicators as ind
from visualization.theme import COLORS, SERIES_COLORS, apply_layout, empty_figure, register_theme

register_theme()


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# ---------------------------------------------------------------------------
# Price charts
# ---------------------------------------------------------------------------
def price_area_chart(df: pd.DataFrame, *, height: int = 340, title: Optional[str] = None, color: Optional[str] = None) -> go.Figure:
    """Simple gradient area of closing prices (used in Market Overview)."""
    if df is None or df.empty:
        return empty_figure("No price history available", height)
    x, y = df["timestamp"], df["close"]
    up = float(y.iloc[-1]) >= float(y.iloc[0])
    line_color = color or (COLORS["up"] if up else COLORS["down"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x, y=y, mode="lines", name="BTC close", line=dict(color=line_color, width=2.2),
            fill="tozeroy", fillcolor=_hex_to_rgba(line_color, 0.10),
            hovertemplate="%{x|%b %d, %Y}<br><b>$%{y:,.0f}</b><extra></extra>",
        )
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", rangemode="tozero" if (y.min() > 0.6 * y.max()) else "normal")
    return apply_layout(fig, height=height, title=title, legend=False, hovermode="x unified")


def candlestick_chart(
    df: pd.DataFrame,
    *,
    sma_windows: Sequence[int] = (),
    ema_windows: Sequence[int] = (),
    bollinger: Optional[tuple] = None,
    height: int = 470,
    title: Optional[str] = None,
    show_volume: bool = True,
) -> go.Figure:
    """Candlestick chart with optional SMA/EMA/Bollinger overlays and volume panel."""
    if df is None or df.empty:
        return empty_figure("No OHLCV data available", height)
    df = df.sort_values("timestamp")
    if not all(c in df.columns and df[c].notna().any() for c in ("open", "high", "low")):
        return price_area_chart(df, height=height, title=title or "Close price (provider does not supply OHLC)")
    has_vol = show_volume and "volume" in df.columns and df["volume"].notna().any()
    if has_vol:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.78, 0.22])
        candle_row, vol_row = 1, 2
    else:
        fig = go.Figure()
        candle_row, vol_row = None, None
        fig = make_subplots(rows=1, cols=1)
        candle_row = 1

    fig.add_trace(
        go.Candlestick(
            x=df["timestamp"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="OHLC",
            increasing=dict(line=dict(color=COLORS["up"], width=1), fillcolor=COLORS["up"]),
            decreasing=dict(line=dict(color=COLORS["down"], width=1), fillcolor=COLORS["down"]),
            showlegend=False,
        ),
        row=candle_row, col=1,
    )
    for w in sma_windows:
        fig.add_trace(go.Scatter(x=df["timestamp"], y=ind.sma(df["close"], int(w)), mode="lines", name=f"SMA {w}", line=dict(width=1.4, color=COLORS["cyan"])), row=candle_row, col=1)
    for i, w in enumerate(ema_windows):
        fig.add_trace(go.Scatter(x=df["timestamp"], y=ind.ema(df["close"], int(w)), mode="lines", name=f"EMA {w}", line=dict(width=1.4, color=COLORS["violet"] if i == 0 else COLORS["accent_soft"])), row=candle_row, col=1)
    if bollinger:
        bb = ind.bollinger(df["close"], int(bollinger[0]), float(bollinger[1]))
        fig.add_trace(go.Scatter(x=df["timestamp"], y=bb["bb_upper"], mode="lines", name=f"BB upper ({bollinger[0]}, {bollinger[1]}σ)", line=dict(width=1, color=COLORS["muted"], dash="dot")), row=candle_row, col=1)
        fig.add_trace(go.Scatter(x=df["timestamp"], y=bb["bb_lower"], mode="lines", name="BB lower", line=dict(width=1, color=COLORS["muted"], dash="dot"), fill="tonexty", fillcolor=_hex_to_rgba(COLORS["muted"], 0.07)), row=candle_row, col=1)
        fig.add_trace(go.Scatter(x=df["timestamp"], y=bb["bb_mid"], mode="lines", name="BB mid", line=dict(width=1, color=COLORS["muted"])), row=candle_row, col=1)
    if has_vol:
        colors = np.where(df["close"] >= df["open"], _hex_to_rgba(COLORS["up"], 0.55), _hex_to_rgba(COLORS["down"], 0.55))
        fig.add_trace(go.Bar(x=df["timestamp"], y=df["volume"], name="Volume", marker=dict(color=colors), showlegend=False, hovertemplate="Vol %{y:,.0f}<extra></extra>"), row=vol_row, col=1)
        fig.update_yaxes(title_text="", tickformat=",.0f", row=vol_row, col=1)
        fig.update_yaxes(title_text="Price (USD)", tickprefix="$", tickformat=",.0f", row=candle_row, col=1)
    else:
        fig.update_yaxes(title_text="Price (USD)", tickprefix="$", tickformat=",.0f", row=candle_row, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified", bargap=0.15)
    return apply_layout(fig, height=height, title=title, legend=True)


def forecast_chart(history: pd.DataFrame, forecasts: Sequence, *, lookback: int = 120, height: int = 430, title: Optional[str] = None) -> go.Figure:
    """Recent price history plus forecast points with empirical prediction intervals."""
    if history is None or history.empty:
        return empty_figure("No history available for the forecast chart", height)
    hist = history.sort_values("timestamp").tail(lookback)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=hist["timestamp"], y=hist["close"], mode="lines", name="Actual close", line=dict(color=COLORS["text"], width=2),
                   hovertemplate="%{x|%b %d, %Y}<br>Close $%{y:,.0f}<extra></extra>")
    )
    if forecasts:
        anchor_x = hist["timestamp"].iloc[-1]
        anchor_y = float(hist["close"].iloc[-1])
        forecasts_sorted = sorted(forecasts, key=lambda f: int(f.horizon))
        xs = [anchor_x] + [pd.Timestamp(f.target_date) for f in forecasts_sorted]
        ys = [anchor_y] + [float(f.predicted_price) for f in forecasts_sorted]
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys, mode="lines+markers+text", name="Forecast",
                line=dict(color=COLORS["accent"], width=2.2, dash="dot"), marker=dict(size=9, color=COLORS["accent"], line=dict(color=COLORS["bg"], width=1.5)),
                text=[""] + [f"+{f.horizon}d" for f in forecasts_sorted], textposition="top center", textfont=dict(color=COLORS["accent_soft"], size=11),
                customdata=[None] + [f"{f.interval_low:,.0f} – {f.interval_high:,.0f}" for f in forecasts_sorted],
                hovertemplate="%{x|%b %d, %Y}<br>Forecast $%{y:,.0f}<br>80% interval: %{customdata}<extra></extra>",
            )
        )
        for f, color in zip(forecasts_sorted, [SERIES_COLORS[0], SERIES_COLORS[2], SERIES_COLORS[5], SERIES_COLORS[1]]):
            fig.add_trace(
                go.Scatter(
                    x=[pd.Timestamp(f.target_date), pd.Timestamp(f.target_date)],
                    y=[float(f.interval_low), float(f.interval_high)], mode="lines", name=f"80% interval (+{f.horizon}d)",
                    line=dict(color=_hex_to_rgba(COLORS["accent"], 0.55), width=5), hoverinfo="skip", showlegend=False,
                )
            )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_layout(hovermode="x unified")
    return apply_layout(fig, height=height, title=title, legend=True)


# ---------------------------------------------------------------------------
# Technical analysis chart
# ---------------------------------------------------------------------------
def technical_chart(df: pd.DataFrame, *, height: int = 760, title: Optional[str] = None, lookback: int = 180) -> go.Figure:
    """4-panel chart: candles + SMA/EMA/Bollinger, volume, RSI(14), MACD(12,26,9)."""
    if df is None or df.empty:
        return empty_figure("No data available", height)
    d = df.sort_values("timestamp").tail(lookback).reset_index(drop=True)
    has_ohlc = all(c in d.columns and d[c].notna().any() for c in ("open", "high", "low"))
    x = d["timestamp"]
    close = d["close"]
    sma20, sma50 = ind.sma(close, 20), ind.sma(close, 50)
    ema12, ema26 = ind.ema(close, 12), ind.ema(close, 26)
    bb = ind.bollinger(close, 20, 2.0)
    rsi14 = ind.rsi(close, 14)
    macd_df = ind.macd(close, 12, 26, 9)

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035,
        row_heights=[0.50, 0.14, 0.16, 0.20],
        subplot_titles=("Price · SMA 20/50 · EMA 12/26 · Bollinger(20, 2σ)" if has_ohlc else "Close · SMA 20/50 · EMA 12/26 · Bollinger(20, 2σ)", "Volume", "RSI (14)", "MACD (12, 26, 9)"),
    )
    if has_ohlc:
        fig.add_trace(go.Candlestick(x=x, open=d["open"], high=d["high"], low=d["low"], close=close, name="OHLC", showlegend=False,
                                     increasing=dict(line=dict(color=COLORS["up"], width=1), fillcolor=COLORS["up"]),
                                     decreasing=dict(line=dict(color=COLORS["down"], width=1), fillcolor=COLORS["down"])), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=x, y=close, name="Close", line=dict(color=COLORS["text"], width=2), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=bb["bb_upper"], name="BB upper", line=dict(color=COLORS["muted"], width=1, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=bb["bb_lower"], name="BB lower", line=dict(color=COLORS["muted"], width=1, dash="dot"), fill="tonexty", fillcolor=_hex_to_rgba(COLORS["muted"], 0.06)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=sma20, name="SMA 20", line=dict(color=COLORS["cyan"], width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=sma50, name="SMA 50", line=dict(color=COLORS["accent"], width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=ema12, name="EMA 12", line=dict(color=COLORS["violet"], width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=ema26, name="EMA 26", line=dict(color=COLORS["accent_soft"], width=1.3)), row=1, col=1)
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", row=1, col=1)

    if "volume" in d.columns and d["volume"].notna().any():
        bar_colors = [COLORS["up"] if c >= o else COLORS["down"] for c, o in zip(d["close"], d["open"] if has_ohlc else d["close"].shift(1).fillna(d["close"]))]
        fig.add_trace(go.Bar(x=x, y=d["volume"], name="Volume", marker=dict(color=[_hex_to_rgba(c, 0.6) for c in bar_colors]), showlegend=False), row=2, col=1)
    fig.update_yaxes(tickformat=",.0f", row=2, col=1)

    fig.add_trace(go.Scatter(x=x, y=rsi14, name="RSI 14", line=dict(color=COLORS["cyan"], width=1.6), showlegend=False), row=3, col=1)
    fig.add_hline(y=70, line=dict(color=COLORS["down"], width=1, dash="dash"), row=3, col=1)
    fig.add_hline(y=30, line=dict(color=COLORS["up"], width=1, dash="dash"), row=3, col=1)
    fig.update_yaxes(range=[0, 100], tickvals=[30, 50, 70], row=3, col=1)

    hist_colors = [COLORS["up"] if v >= 0 else COLORS["down"] for v in macd_df["macd_hist"].fillna(0)]
    fig.add_trace(go.Bar(x=x, y=macd_df["macd_hist"], name="MACD hist", marker=dict(color=[_hex_to_rgba(c, 0.55) for c in hist_colors]), showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=x, y=macd_df["macd"], name="MACD", line=dict(color=COLORS["cyan"], width=1.5), showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=x, y=macd_df["macd_signal"], name="Signal", line=dict(color=COLORS["accent"], width=1.5), showlegend=False), row=4, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified", bargap=0.2)
    for i, ann in enumerate(fig.layout.annotations):
        ann.font = dict(size=12, color=COLORS["muted"])
        ann.x = 0.005
        ann.xanchor = "left"
    return apply_layout(fig, height=height, title=title, legend=True, margin=dict(l=10, r=10, t=60, b=10))


def rsi_macd_chart(df: pd.DataFrame, *, height: int = 420, title: Optional[str] = None, lookback: int = 180) -> go.Figure:
    """Two-panel RSI + MACD close-up."""
    if df is None or df.empty:
        return empty_figure("No data available", height)
    d = df.sort_values("timestamp").tail(lookback)
    x, close = d["timestamp"], d["close"]
    rsi14 = ind.rsi(close, 14)
    m = ind.macd(close, 12, 26, 9)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.45, 0.55], subplot_titles=("RSI (14)", "MACD (12, 26, 9)"))
    fig.add_trace(go.Scatter(x=x, y=rsi14, name="RSI 14", line=dict(color=COLORS["cyan"], width=1.8), fill="tozeroy", fillcolor=_hex_to_rgba(COLORS["cyan"], 0.05), showlegend=False), row=1, col=1)
    fig.add_hline(y=70, line=dict(color=COLORS["down"], width=1, dash="dash"), row=1, col=1)
    fig.add_hline(y=30, line=dict(color=COLORS["up"], width=1, dash="dash"), row=1, col=1)
    fig.update_yaxes(range=[0, 100], tickvals=[30, 50, 70], row=1, col=1)
    hist_colors = [COLORS["up"] if v >= 0 else COLORS["down"] for v in m["macd_hist"].fillna(0)]
    fig.add_trace(go.Bar(x=x, y=m["macd_hist"], name="Histogram", marker=dict(color=[_hex_to_rgba(c, 0.55) for c in hist_colors]), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=m["macd"], name="MACD", line=dict(color=COLORS["cyan"], width=1.6)), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=m["macd_signal"], name="Signal", line=dict(color=COLORS["accent"], width=1.6)), row=2, col=1)
    for ann in fig.layout.annotations:
        ann.font = dict(size=12, color=COLORS["muted"])
        ann.x = 0.005
        ann.xanchor = "left"
    fig.update_layout(hovermode="x unified", bargap=0.2)
    return apply_layout(fig, height=height, title=title, legend=True, margin=dict(l=10, r=10, t=56, b=10))


# ---------------------------------------------------------------------------
# Model laboratory charts
# ---------------------------------------------------------------------------
def model_comparison_chart(rows: List[Dict], *, metric: str = "rmse", height: int = 400, title: Optional[str] = None) -> go.Figure:
    """Horizontal bars comparing a metric across models and baselines for the selected horizon."""
    rows = [r for r in rows if r.get(metric) is not None]
    if not rows:
        return empty_figure("No backtest results yet - run the backtest engine first", height)
    rows = sorted(rows, key=lambda r: r[metric], reverse=True)
    labels = [("◂ " if r.get("is_baseline") else "") + r["label"].replace("Baseline: ", "") for r in rows]
    values = [r[metric] for r in rows]
    colors = [_hex_to_rgba(COLORS["baseline"], 0.75) if r.get("is_baseline") else COLORS["cyan"] for r in rows]
    best_idx = min(range(len(rows)), key=lambda i: values[i])
    colors = [COLORS["accent"] if i == best_idx else c for i, c in enumerate(colors)]
    suffix = "%" if metric == "mape" else ""
    fmt = ",.2f" if metric in ("mape", "directional_accuracy") else ",.0f"
    text = [f"{v * 100:.1f}%" if metric == "directional_accuracy" else f"{v:{fmt}}{suffix}" for v in values]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker=dict(color=colors, cornerradius=4), text=text, textposition="outside", textfont=dict(color=COLORS["muted"], size=11), cliponaxis=False, hovertemplate="%{y}<br>%{x:,.4f}<extra></extra>"))
    fig.update_xaxes(showgrid=True, rangemode="tozero")
    fig.update_yaxes(showgrid=False, tickfont=dict(color=COLORS["text"], size=12))
    bottom = 70 if len(rows) > 9 else 30
    return apply_layout(fig, height=height, title=title, legend=False, margin=dict(l=10, r=70, t=44 if title else 14, b=bottom))


def feature_importance_chart(importance: Dict[str, float], *, height: int = 420, title: Optional[str] = None, top: int = 15) -> go.Figure:
    """Horizontal importance bars for one model."""
    if not importance:
        return empty_figure("Feature importance is not defined for this model type (kernel / sequence models)", height)
    items = list(importance.items())[:top][::-1]
    names = [k for k, _ in items]
    vals = [v * 100 for _, v in items]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker=dict(color=COLORS["accent"], cornerradius=4), text=[f"{v:.1f}%" for v in vals], textposition="outside", cliponaxis=False, textfont=dict(color=COLORS["muted"], size=11), hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    fig.update_xaxes(title_text="Share of importance (%)", rangemode="tozero")
    fig.update_yaxes(showgrid=False, tickfont=dict(color=COLORS["text"], size=11))
    bottom = 70 if len(items) > 9 else 30
    return apply_layout(fig, height=height, title=title, legend=False, margin=dict(l=10, r=50, t=44 if title else 14, b=bottom))


# ---------------------------------------------------------------------------
# Backtesting charts
# ---------------------------------------------------------------------------
def actual_vs_predicted_chart(preds: pd.DataFrame, *, height: int = 400, title: Optional[str] = None) -> go.Figure:
    """Actual close vs predicted price over time for one backtest series."""
    if preds is None or preds.empty:
        return empty_figure("No predictions to display", height)
    d = preds.sort_values("origin_date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["target_date"], y=d["actual_close"], mode="lines", name="Actual close", line=dict(color=COLORS["text"], width=1.8)))
    fig.add_trace(go.Scatter(x=d["target_date"], y=d["predicted_price"], mode="lines", name="Predicted", line=dict(color=COLORS["accent"], width=1.8)))
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_layout(hovermode="x unified")
    return apply_layout(fig, height=height, title=title, legend=True)


def error_over_time_chart(preds: pd.DataFrame, *, height: int = 300, title: Optional[str] = None) -> go.Figure:
    """Absolute percentage error per forecast origin."""
    if preds is None or preds.empty:
        return empty_figure("No predictions to display", height)
    d = preds.sort_values("origin_date")
    fig = go.Figure(go.Scatter(x=d["origin_date"], y=d["abs_pct_error"], mode="markers", name="Abs % error", marker=dict(color=_hex_to_rgba(COLORS["cyan"], 0.65), size=5), hovertemplate="%{x|%b %d, %Y}<br>APE %{y:.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["origin_date"], y=d["abs_pct_error"].rolling(30, min_periods=5).mean(), mode="lines", name="30-origin rolling mean", line=dict(color=COLORS["accent"], width=2), hovertemplate="Rolling APE %{y:.2f}%<extra></extra>"))
    fig.update_yaxes(title_text="Absolute % error", ticksuffix="%")
    fig.update_layout(hovermode="x unified")
    return apply_layout(fig, height=height, title=title, legend=True)


def error_distribution_chart(preds_by_model: Dict[str, pd.DataFrame], *, height: int = 340, title: Optional[str] = None) -> go.Figure:
    """Overlaid histograms of percentage errors for model comparison."""
    if not preds_by_model:
        return empty_figure("No predictions to display", height)
    fig = go.Figure()
    for i, (label, d) in enumerate(preds_by_model.items()):
        if d is None or d.empty:
            continue
        pct_signed = d["error"] / d["actual_close"] * 100.0
        fig.add_trace(go.Histogram(x=pct_signed, name=label, opacity=0.55, marker=dict(color=SERIES_COLORS[i % len(SERIES_COLORS)]), nbinsx=40, histnorm="probability"))
    fig.update_layout(barmode="overlay", bargap=0.05, hovermode="closest")
    fig.update_xaxes(title_text="Signed error (% of actual price)", ticksuffix="%")
    fig.update_yaxes(title_text="Share of forecasts")
    return apply_layout(fig, height=height, title=title, legend=True)


def tracker_chart(resolved: pd.DataFrame, *, height: int = 360, title: Optional[str] = None) -> go.Figure:
    """Predicted vs actual price for resolved ledger entries (each point is one forecast)."""
    if resolved is None or resolved.empty:
        return empty_figure("No resolved predictions yet - forecasts appear here once their target date passes", height)
    d = resolved.sort_values("target_date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["target_date"], y=d["actual_price"], mode="markers+lines", name="Actual price", marker=dict(color=COLORS["text"], size=7), line=dict(color=_hex_to_rgba(COLORS["text"], 0.35), width=1)))
    fig.add_trace(go.Scatter(x=d["target_date"], y=d["predicted_price"], mode="markers", name="Predicted price", marker=dict(color=COLORS["accent"], size=9, symbol="diamond", line=dict(color=COLORS["bg"], width=1)), customdata=d[["model", "horizon", "pct_error"]].to_numpy(), hovertemplate="%{x|%b %d, %Y}<br>Predicted $%{y:,.0f}<br>%{customdata[0]} +%{customdata[1]}d<br>Error %{customdata[2]:.2f}%<extra></extra>"))
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_layout(hovermode="closest")
    return apply_layout(fig, height=height, title=title, legend=True)


def ledger_error_chart(resolved: pd.DataFrame, *, height: int = 300, title: Optional[str] = None) -> go.Figure:
    """Percentage error per ledger record grouped by model and horizon."""
    if resolved is None or resolved.empty:
        return empty_figure("No resolved predictions yet", height)
    d = resolved.copy().sort_values("resolved_at")
    d["series"] = d["model_label"].fillna(d["model"]) + " · +" + d["horizon"].astype(str) + "d"
    fig = go.Figure()
    for i, (series, g) in enumerate(d.groupby("series")):
        fig.add_trace(go.Bar(x=g["target_date"], y=g["pct_error"], name=series, marker=dict(color=SERIES_COLORS[i % len(SERIES_COLORS)]), hovertemplate="%{x}<br>" + series + "<br>APE %{y:.2f}%<extra></extra>"))
    fig.update_yaxes(title_text="Absolute % error", ticksuffix="%")
    fig.update_layout(barmode="group", hovermode="closest")
    return apply_layout(fig, height=height, title=title, legend=True)
