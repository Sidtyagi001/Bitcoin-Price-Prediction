"""Visual identity: premium dark financial-terminal theme for Plotly charts."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

THEME_NAME = "bitcoin_terminal"

COLORS = {
    "bg": "#060a13",
    "panel": "#0d1424",
    "panel_alt": "#111a2e",
    "border": "#1d2a45",
    "grid": "#16213a",
    "text": "#e8eef9",
    "muted": "#8494b3",
    "accent": "#f7931a",      # bitcoin orange
    "accent_soft": "#ffb65c",
    "cyan": "#22d3ee",
    "violet": "#8b7cf6",
    "up": "#16c784",
    "down": "#f6465d",
    "baseline": "#64748b",
}

# Distinct hues for multi-model comparisons (orange/cyan are reserved for price & forecast).
SERIES_COLORS = ["#22d3ee", "#8b7cf6", "#f7931a", "#16c784", "#f6465d", "#eab308", "#ec4899", "#38bdf8", "#a3e635", "#fb923c"]

FONT_FAMILY = "Inter, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

_REGISTERED = False


def register_theme() -> str:
    """Register the custom Plotly template and make it the default."""
    global _REGISTERED
    if not _REGISTERED:
        axis = dict(
            showgrid=True,
            gridcolor=COLORS["grid"],
            gridwidth=1,
            zeroline=False,
            linecolor=COLORS["border"],
            tickfont=dict(color=COLORS["muted"], size=11),
            title_font=dict(color=COLORS["muted"], size=12),
            automargin=True,
        )
        template = go.layout.Template(
            layout=go.Layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family=FONT_FAMILY, color=COLORS["text"], size=12),
                colorway=SERIES_COLORS,
                title=dict(font=dict(size=15, color=COLORS["text"]), x=0.01, xanchor="left"),
                xaxis=axis,
                yaxis=axis,
                legend=dict(
                    bgcolor="rgba(0,0,0,0)",
                    font=dict(color=COLORS["muted"], size=11),
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                ),
                hoverlabel=dict(
                    bgcolor=COLORS["panel_alt"],
                    bordercolor=COLORS["border"],
                    font=dict(family=FONT_FAMILY, color=COLORS["text"], size=12),
                ),
                margin=dict(l=10, r=10, t=34, b=10),
            )
        )
        pio.templates[THEME_NAME] = template
        pio.templates.default = THEME_NAME
        _REGISTERED = True
    return THEME_NAME


def empty_figure(message: str = "No data available", height: int = 320) -> go.Figure:
    """Placeholder figure with a muted message (never a broken chart)."""
    register_theme()
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(color=COLORS["muted"], size=13), x=0.5, y=0.5, xref="paper", yref="paper")
    fig.update_layout(height=height, xaxis=dict(visible=False), yaxis=dict(visible=False), margin=dict(l=10, r=10, t=10, b=10))
    return fig


def apply_layout(fig: go.Figure, *, height: int = 380, title: str | None = None, legend: bool = True, **kwargs) -> go.Figure:
    """Apply consistent spacing/legend rules to a figure."""
    register_theme()
    layout = dict(height=height, showlegend=legend)
    if title:
        layout["title"] = dict(text=title, x=0.01, xanchor="left", font=dict(size=15))
    layout.update(kwargs)
    fig.update_layout(**layout)
    return fig
