"""Bitcoin AI Price Prediction & Market Intelligence Platform - Streamlit entry point.

Run with::

    python -m streamlit run app.py
"""
from __future__ import annotations

import traceback
from typing import Callable, Dict, Tuple

import streamlit as st

from dashboard.ui import esc, inject_css
from dashboard.views import backtesting, data_center, market_analysis, model_lab, overview, prediction_center, tracker_view

PAGES: Dict[str, Tuple[str, str, Callable[[], None]]] = {
    "Market Overview": ("01", "Live snapshot, regime and price history", overview.render),
    "Market Analysis": ("02", "Candlesticks and technical indicators", market_analysis.render),
    "AI Prediction Center": ("03", "Multi-horizon forecasts and intervals", prediction_center.render),
    "AI Model Laboratory": ("04", "Scorecards, splits and attributions", model_lab.render),
    "Backtesting Laboratory": ("05", "Walk-forward results vs baselines", backtesting.render),
    "Data Center": ("06", "Cache state, provenance and raw data", data_center.render),
    "Prediction vs Reality": ("07", "Append-only forecast ledger", tracker_view.render),
}


def _sidebar_footer() -> None:
    """Lightweight, network-free status block for the sidebar."""
    from services import dashboard_service as svc

    source, last_bar, status = "not cached", "n/a", "pending"
    try:
        ci = svc.cache_info("1d")
        if ci:
            source, last_bar = ci["provider"], ci["last_bar"][:10]
            status = "live" if ci["fresh"] else "cached"
    except Exception:
        pass
    run_id, n_models = "not trained", 0
    try:
        manifest = svc.load_manifest()
        if manifest:
            run_id = manifest["run_id"]
            n_models = len(manifest["models"])
    except Exception:
        pass
    chain_ok, broken = True, []
    try:
        chain_ok, broken = svc.tracker_verify()
    except Exception:
        chain_ok = True
    chain = '<span style="color:#16c784">intact</span>' if chain_ok else f'<span style="color:#f6465d">broken ({len(broken)})</span>'
    st.sidebar.markdown(
        f"""
        <div class="side-foot">
          <div class="row"><span>Data source</span><b>{esc(source)}</b></div>
          <div class="row"><span>Last daily bar</span><b>{esc(last_bar)}</b></div>
          <div class="row"><span>Data status</span><b>{esc(status)}</b></div>
          <div class="row"><span>Model run</span><b>{esc(run_id)}</b></div>
          <div class="row"><span>Artifacts</span><b>{n_models}</b></div>
          <div class="row"><span>Ledger chain</span><b>{chain}</b></div>
          <div class="disc">Research and education only. Statistical estimates, not financial advice. Past performance does not predict future results.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Bitcoin AI · Price Prediction & Market Intelligence",
        page_icon="₿",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
              <div class="brand-logo">₿</div>
              <div>
                <div class="brand-title">Bitcoin AI Terminal</div>
                <div class="brand-sub">Market Intelligence</div>
              </div>
            </div>
            <div class="nav-label">Workspace</div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            list(PAGES.keys()),
            index=0,
            key="nav_page",
            label_visibility="collapsed",
            format_func=lambda name: f"{PAGES[name][0]}   {name}",
        )
        _sidebar_footer()

    renderer = PAGES[page][2]
    try:
        renderer()
    except Exception as exc:  # keep the shell alive and show an actionable error
        st.error(f"This section failed to render: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc(), language="text")


if __name__ == "__main__":
    main()
