"""3. AI Prediction Center - multi-horizon forecasts, intervals, history."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config.registry import model_label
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
    pill_html,
    section,
    status_pill_html,
)
from forecasting import tracker
from forecasting.predictor import forecast_many
from services import dashboard_service as svc
from visualization import charts

TONES = ["", "cyan", "violet", "green"]


def _train_hint() -> None:
    note(
        "No trained models are available yet. Train the forecasting models first:<br>"
        "<code>python -m forecasting.train --horizons 1 7 30 --models all</code><br>"
        "Then reload this page (or press <b>R</b>).",
        "warn",
    )


def render() -> None:
    page_header(
        "AI Prediction Center",
        "Multi-horizon Bitcoin forecasts from the selected model, with empirical prediction intervals and a tamper-evident prediction history.",
    )
    manifest = svc.load_manifest()
    if not manifest:
        _train_hint()
        return

    model_names = []
    for r in manifest["models"]:
        if r["model"] not in model_names:
            model_names.append(r["model"])
    horizons_all = sorted({int(r["horizon"]) for r in manifest["models"]})

    c1, c2, c3, c4 = st.columns([1.5, 1.7, 1.1, 1.1], vertical_alignment="bottom")
    model = c1.selectbox("Model", model_names, format_func=model_label, key="pc_model")
    horizons = c2.multiselect("Forecast horizons (days)", horizons_all, default=horizons_all, key="pc_horizons")
    refresh_clicked = c3.button("Refresh data", type="secondary", width="stretch", key="pc_refresh")
    force = bool(st.session_state.pop("force_data_refresh", False))
    if refresh_clicked:
        svc.load_window.clear()
        svc.load_ticker.clear()
        st.session_state["force_data_refresh"] = True
        st.rerun()

    horizons = sorted(int(h) for h in horizons)
    if not horizons:
        note("Select at least one horizon to generate forecasts.", "warn")
        return

    try:
        md = svc.load_window("1d", 520, force)
    except Exception as exc:
        note(f"<b>Daily market data is unavailable.</b> {esc(exc)}", "danger")
        return

    try:
        forecasts = forecast_many(model, horizons, manifest=manifest, market_data=md)
    except Exception as exc:
        note(f"<b>Forecast generation failed.</b> {esc(exc)}", "danger")
        return
    if not forecasts:
        note("No trained artifacts match the selected model and horizons.", "warn")
        return

    # ---------------- record control ----------------
    r1, r2, _ = st.columns([1.3, 2.3, 1.0], vertical_alignment="center")
    if r1.button("Generate & record in ledger", type="primary", width="stretch", key="pc_record"):
        ids, new_count = [], 0
        for f in forecasts:
            rid, created = tracker.record_forecast(f)
            ids.append(rid)
            new_count += int(created)
        st.success(
            f"Recorded {len(forecasts)} forecast(s) in the append-only ledger ({new_count} new, {len(forecasts) - new_count} already present). "
            f"Ledger IDs: {', '.join('#' + str(i) for i in ids)}."
        )
    r2.markdown(
        f'<div class="note" style="margin:0">Model <b>{esc(model_label(model))}</b> · run <span class="inline-code">{esc(manifest["run_id"])}</span> · '
        f'data {esc(md.provider)} ({esc(md.status)}) until <b>{esc(md.frame["timestamp"].iloc[-1].strftime("%Y-%m-%d"))}</b></div>',
        unsafe_allow_html=True,
    )

    # ---------------- KPI cards ----------------
    section("Forecast summary", f"model: {model_label(model)}")
    cols = st.columns(len(forecasts))
    for i, (col, f) in enumerate(zip(cols, forecasts)):
        kpi(
            col,
            f"Bitcoin forecast · +{f.horizon} day{'s' if f.horizon > 1 else ''}",
            fmt_usd(f.predicted_price),
            delta=f.expected_change_pct,
            sub=f"80% interval {fmt_usd(f.interval_low)} – {fmt_usd(f.interval_high)}",
            tone=TONES[i % len(TONES)],
        )

    # ---------------- Chart + details ----------------
    left, right = st.columns([1.9, 1.0])
    with left:
        section("Actual vs predicted", "recent closes and the forecast path")
        with st.container(border=True):
            st.plotly_chart(charts.forecast_chart(md.frame, forecasts, lookback=120, height=440), width="stretch", config={"displaylogo": False})
    with right:
        section("Forecast metadata")
        with st.container(border=True):
            f0 = forecasts[0]
            meta_grid(
                [
                    ("Origin date (last complete bar)", f0.origin_date),
                    ("Origin close", fmt_usd(f0.origin_close)),
                    ("Model", f0.label),
                    ("Model version", f0.model_version),
                    ("Forecast generated (UTC)", fmt_time(f0.created_at)),
                    ("Input data until (UTC)", fmt_time(f0.data_fetched_at)),
                    ("Data source", f0.data_source),
                    ("Data status", f0.data_status),
                ]
            )
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            rows = []
            for f in forecasts:
                width = (f.interval_high - f.interval_low) / f.predicted_price * 100.0 if f.predicted_price else float("nan")
                rows.append(
                    [
                        f'<span class="mono">+{f.horizon}d</span>',
                        esc(f.target_date),
                        f'<span class="mono {("up" if f.expected_change_pct >= 0 else "down")}">{esc(fmt_usd(f.predicted_price))}</span>',
                        f'<span class="mono">{esc(fmt_pct(f.expected_change_pct))}</span>',
                        f'<span class="mono">{esc(fmt_usd(f.interval_low))} – {esc(fmt_usd(f.interval_high))}</span>',
                        f'<span class="mono">{esc(fmt_pct(width, 1, signed=False))}</span>',
                    ]
                )
            mini_table(["Horizon", "Target", "Forecast", "Expected", "80% interval", "Width"], rows)
            for w in f0.warnings:
                note(esc(w), "warn")

    note(
        "<b>How to read the interval:</b> the 80% interval is the predicted price shifted by the 10th and 90th percentiles of the model's validation-split log-return residuals. "
        "It describes how wide this model's errors have historically been - roughly 8 in 10 comparable forecasts landed inside such a band. It is <b>not</b> a guarantee, and it does not "
        "cover regime changes, exchange outages or fat-tail events that never appeared in the validation window.",
        "info",
    )

    # ---------------- Model track record ----------------
    section("Model track record on held-out data", "chronological test split - never used for fitting")
    recs = sorted([r for r in manifest["models"] if r["model"] == model], key=lambda r: r["horizon"])
    if recs:
        rows = []
        for r in recs:
            m = r["metrics"]["test"]
            rows.append(
                [
                    f'<span class="mono">+{r["horizon"]}d</span>',
                    f'<span class="mono">{esc(fmt_usd(m["rmse"]))}</span>',
                    f'<span class="mono">{esc(fmt_usd(m["mae"]))}</span>',
                    f'<span class="mono">{esc(fmt_pct(m["mape"], 2, signed=False))}</span>',
                    f'<span class="mono">{esc(fmt_num(m["directional_accuracy"], 3))}</span>',
                    f'<span class="mono">{m["n"]}</span>',
                    esc(r["test_range"][0] + " → " + r["test_range"][1]) if r.get("test_range") else "n/a",
                ]
            )
        mini_table(["Horizon", "Test RMSE", "Test MAE", "Test MAPE", "Directional acc.", "n", "Test window"], rows)
    note("R² in price space is dominated by the price level and is easy to misread; compare RMSE and MAE against the naive baseline in the <b>Backtesting Laboratory</b> instead.", "info")

    # ---------------- Prediction history ----------------
    section("Prediction history", "recorded forecasts for this model")
    hist = tracker.get_predictions_for(model, horizons[0]) if len(horizons) == 1 else tracker.get_predictions()
    if hist is not None and not hist.empty:
        if len(horizons) > 1:
            hist = hist[hist["model"] == model]
        hist = hist.head(8)
        rows = []
        for _, r in hist.iterrows():
            status = r["status"]
            if status == "resolved":
                outcome = f'<span class="mono">{esc(fmt_usd(r["actual_price"]))}</span> · err <span class="mono">{esc(fmt_pct(r["pct_error"], 2, signed=False))}</span> · ' + (
                    '<span class="up">direction ✓</span>' if r["directional_correct"] else '<span class="down">direction ✗</span>'
                )
            else:
                outcome = '<span style="color:var(--muted)">waiting for target date</span>'
            rows.append(
                [
                    f'<span class="mono">#{int(r["id"])}</span>',
                    esc(fmt_time(r["created_at"])),
                    f'<span class="mono">+{int(r["horizon"])}d</span>',
                    f'<span class="mono">{esc(fmt_usd(r["predicted_price"]))}</span>',
                    esc(r["target_date"]),
                    status_pill_html(status),
                    outcome,
                ]
            )
        mini_table(["ID", "Created (UTC)", "Horizon", "Predicted", "Target date", "Status", "Outcome"], rows)
        note("Only forecasts recorded <b>before</b> their outcome was known can be resolved - the ledger is append-only and hash-chained. Open <b>Prediction vs Reality</b> for the full ledger.", "info")
    else:
        note("No forecasts have been recorded for this model yet. Press <b>Generate &amp; record in ledger</b> to store the forecasts shown above.", "info")
