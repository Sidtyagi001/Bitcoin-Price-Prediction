"""4. AI Model Laboratory - leaderboard, per-model inspector, training runs."""
from __future__ import annotations

from typing import Any, Dict, List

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


def _metric_fmt(metric: str, m: Dict[str, Any]) -> str:
    if metric == "directional_accuracy":
        v = m.get("directional_accuracy")
        return f"{v * 100:.1f}%" if v is not None else "n/a"
    if metric == "mape":
        v = m.get("mape")
        return fmt_pct(v, 2, signed=False) if v is not None else "n/a"
    v = m.get(metric)
    return fmt_usd(v) if v is not None else "n/a"


def render() -> None:
    page_header(
        "AI Model Laboratory",
        "Transparent model scorecards from the newest training run: chronological train / validation / test splits, calibration residuals and feature attributions.",
    )
    manifest = svc.load_manifest()
    if not manifest:
        note(
            "No trained models found yet. Run <code>python -m forecasting.train --horizons 1 7 30 --models all</code> "
            "to create the model artifacts, then reload this page.",
            "warn",
        )
        return

    data = manifest.get("data", {})
    cfg = manifest.get("config", {})
    prep = manifest.get("preprocessing", {})
    recs: List[Dict[str, Any]] = manifest.get("models", [])
    horizons = sorted({int(r["horizon"]) for r in recs})
    model_names: List[str] = []
    for r in recs:
        if r["model"] not in model_names:
            model_names.append(r["model"])

    # ---------------- Run summary ----------------
    c1, c2, c3, c4, c5 = st.columns(5)
    kpi(c1, "Training Run", manifest["run_id"], small=True, sub=f"created {fmt_time(manifest.get('created_at'))}", tone="")
    kpi(c2, "Model × Horizon Artifacts", str(len(recs)), small=True, sub=f"{len(model_names)} model families · {len(horizons)} horizon(s)", tone="cyan")
    kpi(c3, "Training Data", f"{int(data.get('rows', 0)):,} daily bars", small=True, sub=f"{data.get('first_bar', '?')} → {data.get('last_bar', '?')}", tone="violet")
    provider_short = str(data.get("provider_label", data.get("provider", "n/a"))).split(" (")[0]
    kpi(c4, "Data Source", provider_short, small=True, sub=f"status: {data.get('status', 'n/a')} · {prep.get('has_ohlc') and 'OHLC' or 'close only'}", tone="green")
    splits = cfg.get("splits", {})
    kpi(c5, "Split", f"{splits.get('train', 0.7):.0%} / {splits.get('validation', 0.15):.0%} / {splits.get('test', 0.15):.0%}", small=True, sub="chronological, never shuffled", tone="")

    note(
        f"Target: <b>{esc(prep.get('target', 'forward log return'))}</b> · Prediction rule: <span class='inline-code'>{esc(prep.get('prediction_rule', ''))}</span> · "
        f"Every scorecard below is measured on the chronological <b>test</b> window, which was never used for fitting, early stopping or interval calibration. "
        "Models are trained twice: an evaluation model on the train split only (for the reported metrics), then the deployable model is refit on all available history.",
        "info",
    )

    # ---------------- Leaderboard ----------------
    section("Leaderboard", "held-out test split · lower RMSE/MAE/MAPE is better, higher directional accuracy is better")
    tc1, tc2 = st.columns([1.2, 1.2])
    with tc1:
        h = st.segmented_control("Horizon (days)", horizons, default=horizons[0], key="lab_h", format_func=lambda x: f"+{x}d") or horizons[0]
        h = int(h)
    with tc2:
        metric_name = st.selectbox("Comparison metric", list(METRIC_OPTIONS.keys()), index=0, key="lab_metric")
    metric = METRIC_OPTIONS[metric_name]

    rows = [r for r in recs if int(r["horizon"]) == h]
    rows_sorted = sorted(rows, key=lambda r: (r["metrics"]["test"].get(metric) is None, r["metrics"]["test"].get(metric) if r["metrics"]["test"].get(metric) is not None else 0.0), reverse=(metric == "directional_accuracy"))

    table_rows = []
    for i, r in enumerate(rows_sorted):
        m = r["metrics"]["test"]
        rank = f'<span class="mono" style="color:var(--accent-soft)">#{i + 1}</span>' if i == 0 else f'<span class="mono" style="color:var(--muted)">#{i + 1}</span>'
        r2 = m.get("r2")
        table_rows.append(
            [
                rank,
                f'<b>{esc(r["label"])}</b>',
                f'<span class="mono">{esc(fmt_usd(m["rmse"]))}</span>',
                f'<span class="mono">{esc(fmt_usd(m["mae"]))}</span>',
                f'<span class="mono">{esc(fmt_pct(m["mape"], 2, signed=False))}</span>',
                f'<span class="mono">{esc(fmt_num(r2, 3) if r2 is not None else "n/a")}</span>',
                f'<span class="mono">{m["directional_accuracy"] * 100:.1f}%</span>' if m.get("directional_accuracy") is not None else "n/a",
                f'<span class="mono">{m["n"]}</span>',
                f'<span class="mono">{float(r["timing"]["fit_train_s"]):.2f}s</span>',
            ]
        )
    mini_table(["Rank", "Model", "Test RMSE", "Test MAE", "Test MAPE", "R² (price level)", "Directional acc.", "n test", "Fit (train)"], table_rows)

    chart_rows = [
        {
            "label": r["label"],
            "is_baseline": False,
            "rmse": r["metrics"]["test"].get("rmse"),
            "mae": r["metrics"]["test"].get("mae"),
            "mape": r["metrics"]["test"].get("mape"),
            "directional_accuracy": r["metrics"]["test"].get("directional_accuracy"),
        }
        for r in rows_sorted
    ]
    with st.container(border=True):
        st.plotly_chart(charts.model_comparison_chart(chart_rows, metric=metric, height=380, title=f"Test {metric_name} · +{h}d horizon"), width="stretch", config={"displaylogo": False})

    best = rows_sorted[0] if rows_sorted else None
    if best:
        note(
            f"Best test RMSE at +{h}d in this run: <b>{esc(best['label'])}</b> ({esc(fmt_usd(best['metrics']['test']['rmse']))}). "
            "These scores are in-sample to the model-selection process you are looking at - the <b>Backtesting Laboratory</b> shows how the same models behave "
            "when refit repeatedly through time against naive baselines.",
            "info",
        )

    # ---------------- Model inspector ----------------
    section("Model inspector", "parameters, split windows, metrics and attributions")
    ic1, ic2 = st.columns([1.6, 1.0])
    chosen_model = ic1.selectbox("Model", [r["model"] for r in rows_sorted], format_func=model_label, key="lab_model") if rows_sorted else None
    rec = next((r for r in rows_sorted if r["model"] == chosen_model), None)
    if rec is not None:
        params = rec.get("params", {})
        ic2.markdown(
            f'<div class="note" style="margin-top:22px">Kind: <b>{esc(rec["kind"])}</b> · artifact: <span class="inline-code">{esc(rec["artifact"])}</span> · '
            f'kind-specific params: <span class="inline-code">{esc(", ".join(f"{k}={v}" for k, v in params.items() if k not in ("label", "kind", "seed")) or "n/a")}</span></div>',
            unsafe_allow_html=True,
        )
        meta_grid(
            [
                ("Train window", f"{rec['train_range'][0]} → {rec['train_range'][1]} (n={rec['n_train']})"),
                ("Validation window", f"{rec['validation_range'][0]} → {rec['validation_range'][1]} (n={rec['n_validation']})"),
                ("Test window", f"{rec['test_range'][0]} → {rec['test_range'][1]} (n={rec['n_test']})"),
                ("Fit time (train)", f"{rec['timing']['fit_train_s']:.2f}s · full refit {rec['timing']['fit_full_s']:.2f}s"),
                ("Inference speed", f"{rec['timing']['predict_ms_per_row']:.3f} ms/row"),
                ("Interval calibration", f"q10={rec['interval']['low_q']:+.4f} · q90={rec['interval']['high_q']:+.4f} (log-return residuals)"),
            ]
        )

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        left, right = st.columns([1.25, 1.0])
        with left:
            mrows = []
            for split_name, split_label in (("train", "Train (in-sample)"), ("validation", "Validation"), ("test", "Test (held-out)")):
                m = rec["metrics"][split_name]
                mrows.append(
                    [
                        f'<b>{split_label}</b>',
                        f'<span class="mono">{esc(fmt_usd(m["rmse"]))}</span>',
                        f'<span class="mono">{esc(fmt_usd(m["mae"]))}</span>',
                        f'<span class="mono">{esc(fmt_pct(m["mape"], 2, signed=False))}</span>',
                        f'<span class="mono">{esc(fmt_num(m["r2"], 3) if m["r2"] is not None else "n/a")}</span>',
                        f'<span class="mono">{m["directional_accuracy"] * 100:.1f}%</span>' if m.get("directional_accuracy") is not None else "n/a",
                        f'<span class="mono">{m["n"]}</span>',
                    ]
                )
            mini_table(["Split", "RMSE", "MAE", "MAPE", "R²", "Directional acc.", "n"], mrows)
            lt = rec.get("latest") or {}
            if lt:
                chg = lt.get("expected_change_pct", 0.0)
                note(
                    f"Latest forecast from this artifact: origin <b>{esc(lt.get('origin_date'))}</b> at <b>{esc(fmt_usd(lt.get('origin_close')))}</b> → "
                    f"<b>{esc(fmt_usd(lt.get('predicted_price')))}</b> by {esc(lt.get('target_date'))} "
                    f"(<span class='{'up' if chg >= 0 else 'down'}'>{esc(fmt_pct(chg))}</span>).",
                    "ok",
                )
        with right:
            fi = rec.get("feature_importance") or {}
            if rec.get("feature_importance_available") and fi:
                with st.container(border=True):
                    st.plotly_chart(charts.feature_importance_chart(fi, height=360, title="Feature importance (share, top 15)"), width="stretch", config={"displaylogo": False})
            else:
                note(
                    "Feature importance is not defined for this model family. Sequence models (LSTM, GRU, N-BEATS) consume the last "
                    f"{prep.get('sequence_length', 30)} daily log returns as a window and do not expose per-feature attributions.",
                    "info",
                )

    # ---------------- All horizons matrix ----------------
    section("Scorecard across horizons", "test-split metrics for every trained artifact")
    matrix_rows = []
    for r in sorted(recs, key=lambda x: (model_names.index(x["model"]), int(x["horizon"]))):
        m = r["metrics"]["test"]
        matrix_rows.append(
            [
                esc(r["label"]),
                f'<span class="mono">+{int(r["horizon"])}d</span>',
                f'<span class="mono">{esc(fmt_usd(m["rmse"]))}</span>',
                f'<span class="mono">{esc(fmt_pct(m["mape"], 2, signed=False))}</span>',
                f'<span class="mono">{m["directional_accuracy"] * 100:.1f}%</span>' if m.get("directional_accuracy") is not None else "n/a",
                f'<span class="mono">{float(r["timing"]["fit_train_s"]):.2f}s</span>',
                esc(r["test_range"][0] + " → " + r["test_range"][1]) if r.get("test_range") else "n/a",
            ]
        )
    mini_table(["Model", "Horizon", "Test RMSE", "Test MAPE", "Directional acc.", "Fit (train)", "Test window"], matrix_rows)

    # ---------------- Feature set + runs ----------------
    left, right = st.columns([1.2, 1.0])
    with left:
        section("Feature set used by tabular models", "all causal - value at bar t uses bars ≤ t only")
        feats = prep.get("feature_names", [])
        with st.container(border=True):
            chips = "".join(f'<span class="inline-code" style="display:inline-block;margin:3px 4px 3px 0">{esc(f)}</span>' for f in feats)
            st.markdown(chips or "<span style='color:var(--muted)'>No feature list stored in this manifest.</span>", unsafe_allow_html=True)
    with right:
        section("Training run history", "manifests stored under artifacts/models/")
        runs = svc.load_runs()
        with st.container(border=True):
            if runs:
                rrows = [
                    [
                        f'<span class="mono">{esc(r["run_id"])}</span>',
                        esc(fmt_time(r["created_at"])),
                        f'{r["n_artifacts"]} artifacts',
                        esc(", ".join(f"+{int(h)}d" for h in r["horizons"])),
                        esc(", ".join(model_label(m) for m in r["models"])[:90] + ("…" if len(", ".join(model_label(m) for m in r["models"])) > 90 else "")),
                    ]
                    for r in runs[:8]
                ]
                mini_table(["Run ID", "Created (UTC)", "Artifacts", "Horizons", "Models"], rrows)
            else:
                note("No runs recorded yet.", "warn")

    note(
        "<b>Reading R² honestly:</b> R² in price space is inflated because Bitcoin's price level dominates the variance - even the naive 'tomorrow equals today' "
        "baseline scores above 0.97. Judge predictive skill by RMSE and MAE against the naive baseline, and by directional accuracy, which hovers near a coin flip. "
        "See <code>docs/AUDIT.md</code> and the Backtesting Laboratory.",
        "warn",
    )
