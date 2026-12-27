"""7. Prediction vs Reality Tracker - the append-only, hash-chained forecast ledger."""
from __future__ import annotations

from typing import Any, Dict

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
    mini_table,
    note,
    page_header,
    pill_html,
    section,
    status_pill_html,
)
from services import dashboard_service as svc
from visualization import charts


def _refresh_views() -> None:
    svc.load_manifest.clear()
    st.rerun()


def render() -> None:
    page_header(
        "Prediction vs Reality Tracker",
        "Every recorded forecast is frozen at the moment it is made, hash-chained to the previous record, and later scored against what Bitcoin actually did.",
    )

    sumry: Dict[str, Any] = svc.tracker_summary()
    ok, broken = svc.tracker_verify()

    # ---------------- Action bar ----------------
    c1, c2, c3 = st.columns([1.35, 1.35, 2.6], vertical_alignment="center")
    if c1.button("Resolve pending forecasts", type="primary", width="stretch", key="tv_resolve"):
        with st.spinner("Checking target dates against the newest daily data..."):
            try:
                res = svc.tracker_resolve()
                st.success(
                    f"Resolved {res.get('resolved', 0)} forecast(s) · {res.get('pending', 0)} still pending · "
                    f"{res.get('waiting_for_data', 0)} waiting for the target bar. Data through {res.get('last_bar', 'n/a')} ({res.get('status', 'n/a')})."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Resolution failed: {exc}")
    if c2.button("Re-verify hash chain", type="secondary", width="stretch", key="tv_verify"):
        ok, broken = svc.tracker_verify()
        if ok:
            st.success(f"Hash chain intact across all {sumry['total']} record(s).")
        else:
            st.error(f"Hash chain broken at record(s): {', '.join('#' + str(i) for i in broken)}")
    chain_badge = (
        f'<span class="pill live">Chain intact</span>' if ok else f'<span class="pill stale">Chain broken at {len(broken)} row(s)</span>'
    )
    c3.markdown(
        f'<div class="note" style="margin:0">{chain_badge}&nbsp; Append-only ledger · <span class="inline-code">artifacts/ledger/predictions.db</span> · '
        f'SHA-256 chain over every forecast field</div>',
        unsafe_allow_html=True,
    )

    # ---------------- KPI row ----------------
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    kpi(k1, "Recorded Forecasts", f"{sumry['total']:,}", small=True, sub="all models and horizons", tone="")
    kpi(k2, "Pending", f"{sumry['pending']:,}", small=True, sub="target date in the future", tone="cyan")
    kpi(k3, "Resolved", f"{sumry['resolved']:,}", small=True, sub="actual outcome filled in", tone="green")
    kpi(k4, "Mean Abs Error", fmt_usd(sumry.get("mae")), small=True, sub="resolved forecasts only", tone="violet")
    kpi(k5, "Mean Abs % Error", fmt_pct(sumry.get("mape"), 2, signed=False) if sumry.get("mape") is not None else "n/a", small=True, sub="resolved forecasts only", tone="")
    kpi(k6, "Directional Accuracy", f"{sumry['directional_accuracy'] * 100:.1f}%" if sumry.get("directional_accuracy") is not None else "n/a", small=True, sub="up/down called correctly", tone="green" if (sumry.get("directional_accuracy") or 0) >= 0.5 else "red")

    df = svc.tracker_predictions()
    if df.empty:
        note(
            "The ledger is empty. Open the <b>AI Prediction Center</b>, choose a model and horizons, and press <b>Generate &amp; record in ledger</b>. "
            "Each recorded forecast stays pending until its target date's daily close is available, then <b>Resolve pending forecasts</b> scores it against reality.",
            "info",
        )
        return

    resolved = df[df["status"] == "resolved"].copy()
    if not resolved.empty:
        resolved["target_date"] = pd.to_datetime(resolved["target_date"])
        resolved["pct_error"] = pd.to_numeric(resolved["pct_error"], errors="coerce")

        section("Predicted vs actual", "each resolved record plotted on its target date")
        with st.container(border=True):
            st.plotly_chart(charts.tracker_chart(resolved, height=380), width="stretch", config={"displaylogo": False})

        section("Forecast error by record", "absolute percentage error of resolved forecasts")
        with st.container(border=True):
            st.plotly_chart(charts.ledger_error_chart(resolved, height=320), width="stretch", config={"displaylogo": False})

        left, right = st.columns([1.2, 1.0])
        with left:
            section("Track record by model", "resolved records")
            if sumry["by_model"]:
                rows = []
                for r in sumry["by_model"]:
                    rows.append(
                        [
                            f'<b>{esc(r["label"])}</b>',
                            f'<span class="mono">{r["resolved"]}</span>',
                            f'<span class="mono">{r["pending"]}</span>',
                            f'<span class="mono">{esc(fmt_usd(r["mae"]))}</span>',
                            f'<span class="mono">{esc(fmt_pct(r["mape"], 2, signed=False)) if r["mape"] is not None else "n/a"}</span>',
                            f'<span class="mono">{r["directional_accuracy"] * 100:.1f}%</span>',
                        ]
                    )
                mini_table(["Model", "Resolved", "Pending", "MAE", "MAPE", "Directional"], rows)
            else:
                note("No resolved records yet - metrics appear after the first target date passes.", "info")
        with right:
            section("Track record by horizon", "resolved records")
            if sumry["by_horizon"]:
                rows = [
                    [
                        f'<span class="mono">+{r["horizon"]}d</span>',
                        f'<span class="mono">{r["resolved"]}</span>',
                        f'<span class="mono">{esc(fmt_usd(r["mae"]))}</span>',
                        f'<span class="mono">{esc(fmt_pct(r["mape"], 2, signed=False)) if r["mape"] is not None else "n/a"}</span>',
                        f'<span class="mono">{r["directional_accuracy"] * 100:.1f}%</span>',
                    ]
                    for r in sorted(sumry["by_horizon"], key=lambda x: x["horizon"])
                ]
                mini_table(["Horizon", "Resolved", "MAE", "MAPE", "Directional"], rows)
            else:
                note("No resolved records yet.", "info")
    else:
        note(
            f"<b>{sumry['pending']} forecast(s) are pending.</b> None has reached its target date yet, so there is no outcome to compare against. "
            "Come back after the target date's daily close is available and press <b>Resolve pending forecasts</b>.",
            "info",
        )

    # ---------------- Full ledger ----------------
    section("Ledger explorer", "newest first · forecast fields are immutable once written")
    f1, f2, f3 = st.columns([1.1, 1.4, 1.4])
    status_choice = f1.selectbox("Status", ["All", "Pending", "Resolved"], index=0, key="tv_status")
    models_present = sorted(df["model"].unique().tolist())
    model_choice = f2.multiselect("Models", models_present, default=[], format_func=model_label, key="tv_models")
    horizons_present = sorted(int(h) for h in df["horizon"].unique())
    horizon_choice = f3.multiselect("Horizons", horizons_present, default=[], format_func=lambda h: f"+{h}d", key="tv_horizons")

    view = df.copy()
    if status_choice != "All":
        view = view[view["status"] == status_choice.lower()]
    if model_choice:
        view = view[view["model"].isin(model_choice)]
    if horizon_choice:
        view = view[view["horizon"].isin(horizon_choice)]

    rows = []
    for _, r in view.head(200).iterrows():
        status = r["status"]
        if status == "resolved":
            direction = '<span class="up">✓</span>' if r["directional_correct"] else '<span class="down">✗</span>'
            outcome = (
                f'<span class="mono">{esc(fmt_usd(r["actual_price"]))}</span> · '
                f'<span class="mono">{esc(fmt_pct(r["pct_error"], 2, signed=False))}</span> · dir {direction}'
            )
        else:
            outcome = '<span style="color:var(--muted)">awaiting target date</span>'
        rows.append(
            [
                f'<span class="mono">#{int(r["id"])}</span>',
                esc(fmt_time(r["created_at"])),
                esc(r["model_label"] or model_label(r["model"])),
                f'<span class="mono">+{int(r["horizon"])}d</span>',
                f'<span class="mono">{esc(r["origin_date"])}</span>',
                esc(r["target_date"]),
                f'<span class="mono">{esc(fmt_usd(r["origin_price"]))}</span>',
                f'<span class="mono">{esc(fmt_usd(r["predicted_price"]))}</span>',
                f'<span class="mono">{esc(fmt_usd(r["interval_low"]))} – {esc(fmt_usd(r["interval_high"]))}</span>',
                status_pill_html(status),
                outcome,
            ]
        )
    if rows:
        mini_table(
            ["ID", "Recorded (UTC)", "Model", "Horizon", "Origin", "Target", "Origin close", "Predicted", "80% interval", "Status", "Outcome"],
            rows,
        )
    else:
        note("No ledger records match the current filters.", "info")

    export = view.drop(columns=[c for c in ("prev_hash", "record_hash") if c in view.columns]).copy()
    st.download_button(
        "Export filtered ledger (CSV)",
        data=export.to_csv(index=False).encode("utf-8"),
        file_name="prediction_ledger.csv",
        mime="text/csv",
        key="tv_download",
    )

    note(
        "<b>Why this cannot be gamed after the fact.</b> Each row stores a SHA-256 hash of the previous row's hash plus the canonical JSON of its forecast fields. "
        "<code>prev_hash</code> links rows into a chain, so editing or deleting any historical forecast, origin price or model version breaks verification - and "
        "the <i>Chain intact</i> badge turns red. The only permitted write to an existing row is <b>resolution</b>: filling in the actual close, error and direction "
        "once the target date has passed. Forecasts are never re-generated for the same (model, version, horizon, origin). "
        "A small sample of resolved forecasts is statistically noisy - treat ledger metrics as a live audit trail, not proof of skill.",
        "info",
    )
