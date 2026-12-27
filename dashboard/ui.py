"""Shared UI primitives and the premium dark "financial terminal" stylesheet."""
from __future__ import annotations

import html
from typing import Any, Optional

import streamlit as st

STATUS_PILL = {
    "live": ("live", "Live"),
    "cached": ("cached", "Cached"),
    "fallback": ("fallback", "Fallback"),
    "stale_cache": ("stale", "Stale cache"),
    "pending": ("neutral", "Pending"),
    "resolved": ("live", "Resolved"),
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
  --bg: #060a13; --panel: #0d1424; --panel-2: #111a2e; --border: #1d2a45; --grid: #16213a;
  --text: #e8eef9; --muted: #8494b3; --dim: #5f6f8d;
  --accent: #f7931a; --accent-soft: #ffb65c; --cyan: #22d3ee; --violet: #8b7cf6;
  --up: #16c784; --down: #f6465d; --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

html, body, .stApp, [class*="css"] { font-family: 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }
.stApp {
  background:
    radial-gradient(1100px 520px at 12% -8%, rgba(247,147,26,0.10) 0%, transparent 55%),
    radial-gradient(900px 480px at 105% 0%, rgba(34,211,238,0.08) 0%, transparent 50%),
    linear-gradient(180deg, #070c17 0%, #05080f 100%);
  color: var(--text);
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 3.5rem; max-width: 1480px; }

/* ---------------- Sidebar ---------------- */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0a1120 0%, #070b14 100%);
  border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] > div { padding-top: 1.1rem; }
.brand { display: flex; align-items: center; gap: 12px; padding: 4px 6px 14px 6px; border-bottom: 1px solid var(--border); margin-bottom: 14px; }
.brand-logo {
  width: 42px; height: 42px; border-radius: 12px; display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #f7931a 0%, #ffb65c 100%); color: #0a0f1a; font-size: 22px; font-weight: 800;
  box-shadow: 0 6px 18px rgba(247,147,26,0.35);
}
.brand-title { font-size: 1.02rem; font-weight: 700; letter-spacing: -0.01em; color: #f4f7fd; line-height: 1.15; }
.brand-sub { font-size: 0.68rem; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); font-weight: 600; margin-top: 2px; }
.nav-label { font-size: 0.66rem; letter-spacing: 0.16em; text-transform: uppercase; color: var(--dim); font-weight: 700; margin: 4px 6px 6px 6px; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 2px; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
  display: flex; align-items: center; padding: 9px 12px; margin: 0; border-radius: 10px; cursor: pointer;
  border: 1px solid transparent; transition: background .15s ease, border-color .15s ease; width: 100%;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: rgba(255,255,255,0.04); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label p { font-size: 0.86rem; font-weight: 500; color: #a9b6d0; margin: 0; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background: linear-gradient(90deg, rgba(247,147,26,0.20) 0%, rgba(247,147,26,0.03) 100%);
  border-color: rgba(247,147,26,0.38);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p { color: var(--accent-soft); font-weight: 600; }
.side-foot { margin-top: 18px; padding: 12px 12px 10px 12px; border: 1px solid var(--border); border-radius: 12px; background: rgba(13,20,36,0.7); }
.side-foot .row { display: flex; justify-content: space-between; align-items: center; font-size: 0.72rem; color: var(--muted); margin-bottom: 5px; gap: 8px; }
.side-foot .row b { color: #c7d2e6; font-weight: 600; font-family: var(--mono); font-size: 0.7rem; }
.side-foot .disc { font-size: 0.66rem; color: var(--dim); line-height: 1.45; margin-top: 8px; border-top: 1px dashed var(--border); padding-top: 8px; }

/* ---------------- Typography ---------------- */
.page-title { font-size: 1.72rem; font-weight: 700; letter-spacing: -0.025em; color: #f5f8fd; margin: 0; line-height: 1.2; }
.page-sub { color: var(--muted); font-size: 0.9rem; margin: 4px 0 18px 0; line-height: 1.5; }
.section-label { display: flex; align-items: center; gap: 9px; font-size: 0.72rem; letter-spacing: 0.16em; text-transform: uppercase; color: #9fb0cc; font-weight: 700; margin: 22px 0 10px 0; }
.section-label::before { content: ''; width: 3px; height: 14px; border-radius: 2px; background: linear-gradient(180deg, #ffb65c, #f7931a); }
.section-label .hint { margin-left: auto; font-size: 0.68rem; letter-spacing: 0.04em; text-transform: none; font-weight: 500; color: var(--dim); }
.mono { font-family: var(--mono); }

/* ---------------- KPI cards ---------------- */
.kpi {
  position: relative; overflow: hidden; height: 100%; min-height: 104px;
  background: linear-gradient(160deg, #111b31 0%, #0b1322 100%);
  border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px 12px 16px;
  box-shadow: 0 10px 24px rgba(0,0,0,0.25);
}
.kpi::before { content: ''; position: absolute; left: 0; top: 0; right: 0; height: 2px; background: linear-gradient(90deg, var(--accent), rgba(247,147,26,0) 70%); opacity: .85; }
.kpi.cyan::before { background: linear-gradient(90deg, var(--cyan), rgba(34,211,238,0) 70%); }
.kpi.violet::before { background: linear-gradient(90deg, var(--violet), rgba(139,124,246,0) 70%); }
.kpi.green::before { background: linear-gradient(90deg, var(--up), rgba(22,199,132,0) 70%); }
.kpi.red::before { background: linear-gradient(90deg, var(--down), rgba(246,70,93,0) 70%); }
.kpi .label { font-size: 0.68rem; letter-spacing: 0.11em; text-transform: uppercase; color: var(--muted); font-weight: 700; }
.kpi .value { font-family: var(--mono); font-size: 1.5rem; font-weight: 700; color: #f4f7fd; line-height: 1.25; margin-top: 6px; letter-spacing: -0.02em; white-space: nowrap; }
.kpi .value.small { font-size: 1.18rem; }
.kpi .foot { display: flex; align-items: baseline; gap: 8px; margin-top: 5px; flex-wrap: wrap; }
.kpi .delta { font-size: 0.8rem; font-weight: 700; font-family: var(--mono); }
.kpi .delta.up { color: var(--up); } .kpi .delta.down { color: var(--down); } .kpi .delta.flat { color: var(--muted); }
.kpi .sub { font-size: 0.7rem; color: var(--dim); line-height: 1.35; }

/* ---------------- Pills & notes ---------------- */
.pill { display: inline-flex; align-items: center; gap: 6px; padding: 2px 9px; border-radius: 999px; font-size: 0.64rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; border: 1px solid; white-space: nowrap; }
.pill::before { content: ''; width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
.pill.live { color: var(--up); border-color: rgba(22,199,132,0.42); background: rgba(22,199,132,0.10); }
.pill.cached { color: var(--cyan); border-color: rgba(34,211,238,0.42); background: rgba(34,211,238,0.10); }
.pill.fallback { color: var(--accent-soft); border-color: rgba(247,147,26,0.45); background: rgba(247,147,26,0.10); }
.pill.stale { color: var(--down); border-color: rgba(246,70,93,0.45); background: rgba(246,70,93,0.10); }
.pill.neutral { color: var(--muted); border-color: var(--border); background: rgba(132,148,179,0.08); }
.pill.bullish { color: var(--up); border-color: rgba(22,199,132,0.42); background: rgba(22,199,132,0.10); }
.pill.bearish { color: var(--down); border-color: rgba(246,70,93,0.45); background: rgba(246,70,93,0.10); }
.pill.big { font-size: 0.72rem; padding: 4px 12px; }
.note { background: rgba(34,211,238,0.055); border: 1px solid rgba(34,211,238,0.20); border-radius: 12px; padding: 10px 14px; color: #b9c7df; font-size: 0.8rem; line-height: 1.55; margin: 6px 0 10px 0; }
.note b { color: #e6edf9; font-weight: 600; }
.note.warn { background: rgba(247,147,26,0.07); border-color: rgba(247,147,26,0.28); }
.note.danger { background: rgba(246,70,93,0.07); border-color: rgba(246,70,93,0.30); }
.note.ok { background: rgba(22,199,132,0.07); border-color: rgba(22,199,132,0.28); }
.note code, .inline-code { font-family: var(--mono); font-size: 0.76rem; background: rgba(255,255,255,0.06); padding: 1px 6px; border-radius: 5px; color: #ffd9a6; }

/* ---------------- Containers (st.container(border=True)) ---------------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(168deg, rgba(15,24,44,0.92) 0%, rgba(9,15,28,0.94) 100%);
  border: 1px solid var(--border) !important; border-radius: 16px;
}
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stVerticalBlockBorderWrapper"] { background: rgba(8,13,24,0.55); }

/* ---------------- Widgets ---------------- */
div[data-baseweb="select"] > div { background: #0d1526 !important; border-color: #24324f !important; border-radius: 10px !important; color: var(--text) !important; }
div[data-baseweb="select"] svg { color: var(--muted); }
div[data-baseweb="popover"] ul { background: #0d1526 !important; }
.stMultiSelect div[data-baseweb="select"] > div { background: #0d1526 !important; }
span[data-baseweb="tag"] { background: rgba(247,147,26,0.18) !important; color: #ffd9a6 !important; border-radius: 7px !important; }
div[data-testid="stSegmentedControl"] button { background: #0d1526; border-color: #24324f; color: #a9b6d0; border-radius: 9px !important; font-weight: 600; font-size: 0.8rem; }
div[data-testid="stSegmentedControl"] button[kind="segmented_controlActive"], div[data-testid="stSegmentedControl"] button[aria-pressed="true"] { background: rgba(247,147,26,0.18); border-color: rgba(247,147,26,0.5); color: #ffd9a6; }
.stButton > button, .stDownloadButton > button {
  background: linear-gradient(180deg, #f9a23a 0%, #e07b00 100%); color: #0a0f1a; border: none; border-radius: 10px;
  font-weight: 700; font-size: 0.84rem; padding: 0.48rem 1.05rem; box-shadow: 0 6px 16px rgba(247,147,26,0.22);
}
.stButton > button:hover, .stDownloadButton > button:hover { filter: brightness(1.07); color: #0a0f1a; }
.stButton > button[kind="secondary"], .stDownloadButton > button[kind="secondary"] { background: #101a2e; color: #d8e2f2; border: 1px solid #26344f; box-shadow: none; }
.stButton > button[kind="secondary"]:hover { border-color: rgba(247,147,26,0.5); color: #ffd9a6; }
.stButton > button:focus:not(:active) { border-color: rgba(247,147,26,0.6); color: #0a0f1a; }
.stCheckbox label p, .stToggle label p { color: #c3cfe3 !important; font-size: 0.84rem; }
label[data-testid="stWidgetLabel"] p { color: var(--muted) !important; font-size: 0.74rem !important; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--border); padding-bottom: 0; }
.stTabs [data-baseweb="tab"] { background: transparent; border-radius: 10px 10px 0 0; padding: 9px 16px; color: var(--muted); font-weight: 600; font-size: 0.86rem; }
.stTabs [aria-selected="true"] { color: #ffd9a6 !important; background: rgba(247,147,26,0.10); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); }
div[data-testid="stDataFrame"], div[data-testid="stTable"] { border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }
div[data-testid="stExpander"] details { background: rgba(13,20,36,0.75); border: 1px solid var(--border); border-radius: 12px; }
div[data-testid="stExpander"] summary p { color: #c7d2e6; font-weight: 600; font-size: 0.86rem; }
.stAlert { border-radius: 12px; }
div[data-testid="stPlotlyChart"] { border-radius: 12px; }
hr { border-color: var(--border); }

/* ---------------- Tracker / mini tables ---------------- */
.mini-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
.mini-table th { text-align: left; font-size: 0.66rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted); font-weight: 700; padding: 8px 10px; border-bottom: 1px solid var(--border); }
.mini-table td { padding: 9px 10px; border-bottom: 1px solid rgba(29,42,69,0.6); color: #d5deee; }
.mini-table td.mono { font-family: var(--mono); font-weight: 600; }
.mini-table tr:last-child td { border-bottom: none; }
.up { color: var(--up); } .down { color: var(--down); }
.feature-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }
.meta-item { background: rgba(8,13,24,0.55); border: 1px solid var(--border); border-radius: 12px; padding: 10px 12px; }
.meta-item .k { font-size: 0.64rem; letter-spacing: 0.11em; text-transform: uppercase; color: var(--muted); font-weight: 700; }
.meta-item .v { font-size: 0.86rem; color: #e6edf9; font-weight: 600; margin-top: 3px; font-family: var(--mono); word-break: break-word; }
.hero-strip { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 4px; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(value: Any) -> str:
    return html.escape(str(value))


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="page-title">{esc(title)}</div><div class="page-sub">{esc(subtitle)}</div>', unsafe_allow_html=True)


def section(title: str, hint: str = "") -> None:
    hint_html = f'<span class="hint">{esc(hint)}</span>' if hint else ""
    st.markdown(f'<div class="section-label">{esc(title)}{hint_html}</div>', unsafe_allow_html=True)


def pill_html(text: str, kind: str = "neutral", big: bool = False) -> str:
    cls = f"pill {kind}" + (" big" if big else "")
    return f'<span class="{cls}">{esc(text)}</span>'


def status_pill_html(status: str) -> str:
    kind, label = STATUS_PILL.get(status, ("neutral", status))
    return pill_html(label, kind)


def note(text: str, kind: str = "info") -> None:
    """Render a styled info/warn/danger/ok note. ``text`` may contain simple HTML."""
    st.markdown(f'<div class="note {kind}">{text}</div>', unsafe_allow_html=True)


def kpi(col, label: str, value: str, *, delta: Optional[float] = None, delta_suffix: str = "%", sub: str = "", tone: str = "", small: bool = False) -> None:
    """Render one KPI card into a Streamlit column."""
    delta_html = ""
    if delta is not None:
        cls = "up" if delta > 0 else ("down" if delta < 0 else "flat")
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "■")
        delta_html = f'<span class="delta {cls}">{arrow} {abs(delta):,.2f}{esc(delta_suffix)}</span>'
    sub_html = f'<span class="sub">{esc(sub)}</span>' if sub else ""
    value_cls = "value small" if small else "value"
    col.markdown(
        f'<div class="kpi {esc(tone)}"><div class="label">{esc(label)}</div>'
        f'<div class="{value_cls}">{esc(value)}</div>'
        f'<div class="foot">{delta_html}{sub_html}</div></div>',
        unsafe_allow_html=True,
    )


def meta_grid(items: list) -> None:
    """Render label/value tiles. ``items`` = [(key, value), ...]."""
    cells = "".join(
        f'<div class="meta-item"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>' for k, v in items
    )
    st.markdown(f'<div class="feature-grid">{cells}</div>', unsafe_allow_html=True)


def mini_table(headers: list, rows: list) -> None:
    """Render a compact HTML table. Cell values may be raw HTML."""
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    st.markdown(f'<table class="mini-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt_usd(v: Optional[float], digits: Optional[int] = None) -> str:
    if v is None:
        return "n/a"
    if digits is None:
        digits = 2 if abs(v) < 10 else 0
    return f"${v:,.{digits}f}"


def fmt_pct(v: Optional[float], digits: int = 2, signed: bool = True) -> str:
    if v is None:
        return "n/a"
    return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"


def fmt_num(v: Optional[float], digits: int = 2) -> str:
    if v is None:
        return "n/a"
    return f"{v:,.{digits}f}"


def fmt_compact(v: Optional[float]) -> str:
    if v is None:
        return "n/a"
    for unit, scale in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(v) >= scale:
            return f"{v / scale:,.2f}{unit}"
    return f"{v:,.0f}"


def fmt_time(iso: Optional[str]) -> str:
    if not iso:
        return "n/a"
    return str(iso).replace("T", " ").replace("Z", " UTC")
