"""6. Data Center - provenance, cache state, legacy dataset audit and raw data export."""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from dashboard.ui import (
    esc,
    fmt_compact,
    fmt_time,
    kpi,
    meta_grid,
    mini_table,
    note,
    page_header,
    section,
    status_pill_html,
)
from services import dashboard_service as svc

INTERVALS = ["1h", "4h", "1d", "1w"]


def _age(seconds: Optional[float]) -> str:
    if seconds is None:
        return "n/a"
    seconds = float(seconds)
    if seconds < 90:
        return f"{seconds:.0f}s ago"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min ago"
    if seconds < 172800:
        return f"{seconds / 3600:.1f} h ago"
    return f"{seconds / 86400:.1f} days ago"


def render() -> None:
    page_header(
        "Data Center",
        "Where every number comes from: live market data cache, provider fallbacks, validation rules, the original Kaggle-era dataset and generated artifacts.",
    )

    # ---------------- Cache state ----------------
    section("Market data cache", "artifacts/cache/ · validated, deduplicated, incomplete bars dropped")
    infos: Dict[str, Optional[Dict[str, Any]]] = {iv: svc.cache_info(iv) for iv in INTERVALS}
    rows = []
    for iv in INTERVALS:
        ci = infos[iv]
        if not ci:
            rows.append([f'<span class="mono">{iv}</span>', '<span style="color:var(--muted)">no cache yet</span>', "-", "-", "-", "-", "-", "-"])
            continue
        state = '<span class="pill live">Fresh</span>' if ci["fresh"] else '<span class="pill fallback">Stale</span>'
        rows.append(
            [
                f'<span class="mono">{iv}</span>',
                f'{state} <span style="color:var(--muted);font-size:0.74rem;margin-left:6px">{esc(_age(ci["age_seconds"]))}</span>',
                esc(ci["provider_label"]),
                f'<span class="mono">{int(ci["rows"]):,}</span>',
                f'<span class="mono">{esc(ci["first_bar"])}</span>',
                f'<span class="mono">{esc(ci["last_bar"])}</span>',
                f'<span class="mono">{int(ci["missing_bars"])}</span>',
                "OHLC" if ci["has_ohlc"] else "close/volume only",
            ]
        )
    mini_table(["Interval", "Cache state", "Provider", "Rows", "First bar", "Last bar", "Missing bars", "Granularity"], rows)

    b1, b2, _ = st.columns([1.2, 1.2, 2.4])
    if b1.button("Refresh daily history now", type="primary", width="stretch", key="dc_refresh_daily"):
        with st.spinner("Downloading latest daily candles from providers..."):
            try:
                md = svc.get_engine().get_ohlcv("1d", refresh=True, allow_stale=True)
                svc.load_window.clear()
                svc.load_ticker.clear()
                st.success(f"Daily cache refreshed from {md.provider_label}: {md.rows:,} bars, last complete bar {md.frame['timestamp'].iloc[-1].strftime('%Y-%m-%d')} ({md.status}).")
            except Exception as exc:
                st.error(f"Refresh failed: {exc}")
    if b2.button("Clear dashboard caches", type="secondary", width="stretch", key="dc_clear"):
        svc.load_window.clear()
        svc.load_ticker.clear()
        svc.cache_info.clear()
        svc.clear_artifact_caches()
        st.success("In-memory dashboard caches cleared. Reloading from disk cache.")

    note(
        "<b>Provider chain and validation rules.</b> Binance Spot public REST is primary (BTCUSDT as the BTC/USD proxy); Kraken, Coinbase and CoinGecko are "
        "fallbacks in that order. A bar is accepted only if it is complete (<span class='inline-code'>bar_open + interval ≤ now UTC</span>), has a positive close, "
        "high ≥ low, and the rows are deduplicated and sorted. Gaps are counted but never interpolated or forward-filled. If every provider fails, the last valid "
        "disk cache is served and clearly labelled <i>stale</i> - if no cache exists the page reports the data as unavailable rather than inventing values.",
        "info",
    )

    # ---------------- OHLCV preview / export ----------------
    section("Processed market data", "exactly what the models consume")
    c1, c2, c3 = st.columns([1.2, 1.2, 2.2], vertical_alignment="bottom")
    interval = c1.selectbox("Interval", ["1d", "4h", "1h"], index=0, key="dc_interval")
    bars = c2.selectbox("Bars", [60, 120, 250, 500], index=1, key="dc_bars")
    try:
        md = svc.load_window(interval, int(bars))
    except Exception as exc:
        note(f"<b>Market data is unavailable.</b> {esc(exc)}", "danger")
        md = None
    if md is not None:
        meta_grid(
            [
                ("Source", md.provider_label),
                ("Status", md.status),
                ("Rows used", f"{md.rows:,}"),
                ("Last complete bar", pd.Timestamp(md.frame["timestamp"].iloc[-1]).strftime("%Y-%m-%d %H:%M")),
                ("Fetched at (UTC)", fmt_time(md.fetched_at)),
                ("Missing bars in range", f"{md.missing_bars}"),
                ("Has OHLC", "yes" if md.has_ohlc else "no (close + volume)"),
                ("Warnings", "; ".join(md.warnings[:2]) if md.warnings else "none"),
            ]
        )
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        show = md.frame.tail(int(bars)).copy()
        show["timestamp"] = pd.to_datetime(show["timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
        st.dataframe(show, width="stretch", height=330, hide_index=True)
        st.download_button(
            f"Download {interval} OHLCV CSV ({len(show)} bars)",
            data=show.to_csv(index=False).encode("utf-8"),
            file_name=f"btcusd_{interval}_validated.csv",
            mime="text/csv",
            key="dc_download",
        )
        for w in md.warnings[:4]:
            note(esc(w), "warn")

    # ---------------- Legacy dataset ----------------
    section("Original repository dataset", "preserved unchanged for audit · data/raw/bitcoin_dataset.csv")
    try:
        legacy = svc.legacy_summary()
    except Exception as exc:
        legacy = None
        note(f"Legacy dataset summary unavailable: {esc(exc)}", "warn")
    if legacy is not None:
        if not legacy.exists:
            note("The original dataset file was not found at <code>data/raw/bitcoin_dataset.csv</code>.", "warn")
        else:
            k1, k2, k3, k4, k5 = st.columns(5)
            kpi(k1, "Rows × Columns", f"{legacy.rows:,} × {legacy.columns}", small=True, sub="daily records", tone="")
            kpi(k2, "Date Range", f"{legacy.first_date} → {legacy.last_date}", small=True, sub="as stored in the CSV", tone="cyan")
            kpi(k3, "Zero-price rows", f"{legacy.zero_price_rows:,}", small=True, sub=f"first non-zero price on {legacy.first_nonzero_price_date or 'n/a'}", tone="red" if legacy.zero_price_rows else "green")
            kpi(k4, "Missing cells", f"{legacy.missing_cells:,}", small=True, sub="across all columns", tone="violet" if legacy.missing_cells else "green")
            kpi(k5, "Fingerprint", "unchanged ✓" if legacy.fingerprint_unchanged else "modified", small=True, sub="sha256 of original dataset", tone="green" if legacy.fingerprint_unchanged else "red")
            if legacy.columns_with_missing:
                mrows = [[esc(k), f'<span class="mono">{int(v):,}</span>'] for k, v in legacy.columns_with_missing.items() if v]
                if mrows:
                    mini_table(["Column with missing values", "Missing cells"], mrows)
            note(
                "The original dataset is kept untouched as a historical artifact and is <b>not used for model training</b>. The audit in <code>docs/AUDIT.md</code> "
                "documents why: zero-price rows in early years, a market-cap column that is almost perfectly collinear with price, and no out-of-sample discipline "
                "in the original notebook. Models train only on live exchange OHLCV validated by the market data engine.",
                "info",
            )

    # ---------------- Generated artifacts ----------------
    section("Generated artifacts", "local files produced by training, backtests and the prediction ledger")
    manifest = svc.load_manifest()
    summary = svc.load_backtest_summary()
    tsum = svc.tracker_summary()
    runs = svc.load_runs()
    arows = [
        ["Model artifacts", "artifacts/models/", f"{len(runs)} training run(s)" + (f" · latest {manifest['run_id']} with {len(manifest['models'])} artifacts" if manifest else " · none yet"), "python -m forecasting.train"],
        ["Training metrics", "artifacts/reports/metrics_summary.csv", "present" if manifest else "missing", "written by training"],
        ["Backtest report", "artifacts/reports/backtest_summary.json", (f"{len(summary.get('results', []))} series · {fmt_time(summary.get('created_at'))}" if summary else "missing"), "python -m evaluation.run_backtests"],
        ["Prediction ledger", "artifacts/ledger/predictions.db", f"{tsum['total']} records ({tsum['pending']} pending, {tsum['resolved']} resolved)", "written from the Prediction Center"],
        ["Market data cache", "artifacts/cache/", f"{sum(1 for v in infos.values() if v)} interval cache(s) present", "written by the market data engine"],
    ]
    mini_table(["Artifact", "Location", "State", "Produced by"], [[f"<b>{esc(a)}</b>", f'<span class="mono">{esc(b)}</span>', esc(c), f'<span class="mono" style="color:var(--muted)">{esc(d)}</span>'] for a, b, c, d in arows])
    note(
        "<b>Reproducibility.</b> Runtime artifacts live under <code>artifacts/</code> and are excluded from version control by <code>.gitignore</code>; "
        "re-running the two commands above rebuilds them deterministically from the same cached data and seed.",
        "info",
    )
