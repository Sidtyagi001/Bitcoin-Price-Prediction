"""5. Backtesting Laboratory - walk-forward results against naive baselines."""
from __future__ import annotations

from typing import Any, Dict, List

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
    pill_html,
    section,
)
from services import dashboard_service as svc
from visualization import charts

METRIC_OPTIONS = {
    "RMSE (USD)": "rmse",
    "MAE (USD)": "mae",
    "MAPE (%)": "mape",
    "Directional accuracy": "directional_accuracy",
}


def _fmt_metric(metric: str, m: Dict[str, Any]) -> str:
    v = m.get(metric)
    if v is None:
        return "n/a"
    if metric == "directional_accuracy":
        return f"{v * 100:.1f}%"
    if metric == "mape":
        return fmt_pct(v, 2, signed=False)
    return fmt_usd(v)


def _delta_vs_baseline(m: Dict[str, Any], base: Dict[str, Any], metric: str) -> str:
    a, b = m.get(metric), base.get(metric)
    if a is None or b is None or b == 0:
        return '<span style="color:var(--muted)">n/a</span>'
    rel = (a - b) / abs(b) * 100.0
    # For error metrics lower is better; for directional accuracy higher is better.
    better = (a < b) if metric != "directional_accuracy" else (a > b)
    cls = "up" if better else "down"
    sign = "+" if rel >= 0 else ""
    arrow = "▼" if a < b else ("▲" if a > b else "■")
    return f'<span class="mono {cls}">{arrow} {sign}{rel:.1f}%</span>'


def render() -> None:
    page_header(
        "Backtesting Laboratory",
        "Expanding-window walk-forward evaluation: models are refit through time, predict only forward, and are scored head-to-head against naive baselines.",
    )
    summary = svc.load_backtest_summary()
    if not summary or not summary.get("results"):
        note(
            "No backtest report found yet. Generate one with:<br><code>python -m evaluation.run_backtests</code><br>"
            "It refits every model through a rolling history and writes <code>artifacts/reports/backtest_summary.json</code>.",
            "warn",
        )
        return

    cfg = summary.get("config", {})
    data = summary.get("data", {})
    results: List[Dict[str, Any]] = summary["results"]
    horizons = sorted({int(r["horizon"]) for r in results})

    # ---------------- Run summary ----------------
    c1, c2, c3, c4, c5 = st.columns(5)
    kpi(c1, "Backtest Run", "walk-forward", small=True, sub=f"created {fmt_time(summary.get('created_at'))}", tone="")
    kpi(c2, "Series Evaluated", str(len(results)), small=True, sub=f"{len(horizons)} horizon(s) · {len({r['model'] for r in results})} models/baselines", tone="cyan")
    kpi(c3, "Training History", f"{int(data.get('rows', 0)):,} daily bars", small=True, sub=f"{data.get('first_bar', '?')} → {data.get('last_bar', '?')}", tone="violet")
    kpi(c4, "Protocol", f"first {cfg.get('initial_train_fraction', 0.55):.0%} train", small=True, sub=f"tabular refit every {cfg.get('refit_every', 30)} origins · deep every {cfg.get('deep_refit_every', 180)}", tone="green")
    kpi(c5, "Total Runtime", f"{float(summary.get('duration_s', 0)) / 60.0:.1f} min", small=True, sub="measured wall-clock on this machine", tone="")

    note(
        "<b>Protocol.</b> Every origin <i>t</i> uses features computed only from bars ≤ <i>t</i> and predicts the close at <i>t + h</i>. "
        "The training window expands through time, with an <b>embargo of h samples</b> so no training target overlaps the origin bar. "
        "Naive baselines (last price, drift, log-linear trend) see the same origins with no fitting. Early-stopping windows for deep models come from the tail of each training window, "
        "never from the future. This is the honest test of whether a model adds value over 'tomorrow equals today'.",
        "info",
    )

    # ---------------- Horizon + metric controls ----------------
    c1, c2, c3 = st.columns([1.4, 1.4, 2.0], vertical_alignment="bottom")
    h = c1.segmented_control("Horizon (days)", horizons, default=horizons[0], key="bt_h", format_func=lambda x: f"+{x}d") or horizons[0]
    h = int(h)
    metric_name = c2.selectbox("Comparison metric", list(METRIC_OPTIONS.keys()), index=0, key="bt_metric")
    metric = METRIC_OPTIONS[metric_name]

    rows = [r for r in results if int(r["horizon"]) == h]
    baseline = next((r for r in rows if r["model"] == "naive"), None)
    models_only = [r for r in rows if not r.get("is_baseline")]

    # ---------------- KPI cards: best model & baseline ----------------
    err_metric = metric if metric != "directional_accuracy" else "rmse"
    best_model = min(models_only, key=lambda r: r["metrics"].get(err_metric) or float("inf")) if models_only else None
    if baseline and best_model:
        k1, k2, k3, k4 = st.columns(4)
        kpi(k1, f"Naive baseline RMSE (+{h}d)", fmt_usd(baseline["metrics"]["rmse"]), sub=f"MAPE {fmt_pct(baseline['metrics']['mape'], 2, signed=False)} · dir {baseline['metrics']['directional_accuracy'] * 100:.1f}%", tone="cyan")
        kpi(k2, f"Best model · {best_model['label']}", fmt_usd(best_model["metrics"]["rmse"]), sub=f"MAPE {fmt_pct(best_model['metrics']['mape'], 2, signed=False)} · dir {best_model['metrics']['directional_accuracy'] * 100:.1f}%", tone="green")
        kpi(k3, "Best model vs naive (RMSE)", f"{(best_model['metrics']['rmse'] / baseline['metrics']['rmse'] - 1) * 100:+.1f}%", sub="negative = beats the naive baseline", tone="violet" if best_model["metrics"]["rmse"] < baseline["metrics"]["rmse"] else "red")
        kpi(k4, "Forecast origins scored", f"{int(best_model['n_predictions']):,}", sub=f"{best_model.get('first_origin', '?')} → {best_model.get('last_origin', '?')}", tone="")

    # ---------------- Comparison chart + table ----------------
    section("Model vs baseline comparison", f"+{h}d horizon · sorted by {metric_name}")
    chart_rows = [
        {
            "label": r["label"],
            "is_baseline": bool(r.get("is_baseline")),
            "rmse": r["metrics"].get("rmse"),
            "mae": r["metrics"].get("mae"),
            "mape": r["metrics"].get("mape"),
            "directional_accuracy": r["metrics"].get("directional_accuracy"),
        }
        for r in rows
    ]
    with st.container(border=True):
        st.plotly_chart(charts.model_comparison_chart(chart_rows, metric=metric, height=400, title=f"Walk-forward {metric_name} · +{h}d horizon (grey = baselines, orange = best)"), width="stretch", config={"displaylogo": False})

    table_rows = []
    for r in sorted(rows, key=lambda x: (x["metrics"].get(metric) is None, x["metrics"].get(metric) if x["metrics"].get(metric) is not None else 0.0), reverse=(metric == "directional_accuracy")):
        tag = pill_html("Baseline", "neutral") if r.get("is_baseline") else ""
        base_m = baseline["metrics"] if baseline else {}
        table_rows.append(
            [
                f'<b>{esc(r["label"])}</b> {tag}',
                f'<span class="mono">{esc(fmt_usd(r["metrics"]["rmse"]))}</span>',
                f'<span class="mono">{esc(fmt_usd(r["metrics"]["mae"]))}</span>',
                f'<span class="mono">{esc(fmt_pct(r["metrics"]["mape"], 2, signed=False))}</span>',
                f'<span class="mono">{r["metrics"]["directional_accuracy"] * 100:.1f}%</span>' if r["metrics"].get("directional_accuracy") is not None else "n/a",
                _delta_vs_baseline(r["metrics"], base_m, "rmse") if r["model"] != "naive" else '<span style="color:var(--muted)">reference</span>',
                f'<span class="mono">{int(r["n_predictions"]):,}</span>',
                f'<span class="mono">{int(r.get("n_refits", 0))}</span>',
                f'<span class="mono">{float(r.get("duration_s", 0)):.1f}s</span>',
            ]
        )
    mini_table(["Model", "RMSE", "MAE", "MAPE", "Directional", "RMSE vs naive", "Origins", "Refits", "Runtime"], table_rows)

    if baseline and models_only and all(r["metrics"]["rmse"] >= baseline["metrics"]["rmse"] for r in models_only):
        note(
            f"At +{h}d none of the models beat the naive baseline on RMSE in this run. That is a common and well-documented result for daily crypto forecasting - "
            "treat it as a finding, not a failure of the harness. The dashboard reports it rather than hiding it.",
            "warn",
        )
    else:
        note(
            "Where a model beats naive on RMSE, also check the <b>directional accuracy</b> column - a model can lower average price error while still being no better than a coin flip at calling direction.",
            "info",
        )

    # ---------------- Prediction drill-down ----------------
    section("Prediction drill-down", f"+{h}d horizon · actual close vs predicted price at each forecast target date")
    preds = svc.load_backtest_predictions(h)
    if preds is None or preds.empty:
        note("Prediction-level detail is not available for this horizon.", "warn")
    else:
        available = sorted(preds["label"].unique().tolist())
        # put the naive baseline last so the default is an actual model
        available = sorted(available, key=lambda s: (s.lower().startswith("baseline"), s))
        d1, d2 = st.columns([1.6, 2.0])
        sel_label = d1.selectbox("Model series", available, index=0, key="bt_series")
        sel = preds[preds["label"] == sel_label].sort_values("origin_date").reset_index(drop=True)
        overlay_labels = d2.multiselect(
            "Overlay models for error distribution",
            [a for a in available if a != sel_label],
            default=[a for a in available if a != sel_label and not a.lower().startswith("baseline")][:3],
            key="bt_overlay",
        )
        with st.container(border=True):
            st.plotly_chart(charts.actual_vs_predicted_chart(sel, height=400, title=f"{sel_label} · predicted vs actual close (+{h}d)"), width="stretch", config={"displaylogo": False})

        e1, e2 = st.columns([1.25, 1.0])
        with e1:
            with st.container(border=True):
                st.plotly_chart(charts.error_over_time_chart(sel, height=320, title=f"Absolute % error over forecast origins · {sel_label}"), width="stretch", config={"displaylogo": False})
        with e2:
            series = {sel_label: sel}
            for lab in overlay_labels:
                series[lab] = preds[preds["label"] == lab]
            with st.container(border=True):
                st.plotly_chart(charts.error_distribution_chart(series, height=320, title="Signed error distribution (% of actual)"), width="stretch", config={"displaylogo": False})

        # summary stats of the selected series
        better_dir = sel["correct_direction"].mean() if "correct_direction" in sel else None
        meta_grid(
            [
                ("Series", sel_label),
                ("Origins scored", f"{len(sel):,}"),
                ("Origin window", f"{sel['origin_date'].iloc[0].date()} → {sel['origin_date'].iloc[-1].date()}"),
                ("Target window", f"{sel['target_date'].iloc[0].date()} → {sel['target_date'].iloc[-1].date()}"),
                ("Median absolute % error", fmt_pct(float(sel["abs_pct_error"].median()), 2, signed=False)),
                ("90th pct absolute % error", fmt_pct(float(sel["abs_pct_error"].quantile(0.90)), 2, signed=False)),
                ("Worst absolute % error", fmt_pct(float(sel["abs_pct_error"].max()), 2, signed=False)),
                ("Directional accuracy", f"{better_dir * 100:.1f}%" if better_dir is not None and pd.notna(better_dir) else "n/a"),
            ]
        )
        st.download_button(
            "Download predictions CSV (this horizon)",
            data=preds.to_csv(index=False).encode("utf-8"),
            file_name=f"backtest_predictions_h{h}.csv",
            mime="text/csv",
            key="bt_download",
        )
        note(
            "Errors cluster in regime shifts (2020 crash, 2021 blow-off top, 2022 drawdown, 2024-25 rallies). A low <i>average</i> error can hide long stretches of "
            "systematic over- or under-prediction - use the rolling error chart above to see them.",
            "info",
        )

    # ---------------- Cross-horizon matrix ----------------
    section("All horizons", "RMSE by series and horizon (USD)")
    series_names = []
    for r in results:
        if r["label"] not in series_names:
            series_names.append(r["label"])
    pivot_rows = []
    for name in series_names:
        cells = [f"<b>{esc(name)}</b>"]
        for hz in horizons:
            rec = next((r for r in results if r["label"] == name and int(r["horizon"]) == hz), None)
            if rec is None:
                cells.append('<span style="color:var(--muted)">-</span>')
            else:
                cells.append(f'<span class="mono">{esc(fmt_usd(rec["metrics"]["rmse"]))}</span><br><span style="color:var(--dim);font-size:0.7rem">MAPE {esc(fmt_pct(rec["metrics"]["mape"], 2, signed=False))}</span>')
        pivot_rows.append(cells)
    mini_table(["Series"] + [f"+{hz}d" for hz in horizons], pivot_rows)
    note("A model that only 'works' at one horizon is usually fitting noise. Consistency across horizons - or a clear reason for the difference - is what matters.", "info")
