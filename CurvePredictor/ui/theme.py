"""Shared visual theme for CurvePredictor.

Presentation only: nothing in here touches the model, data or ML code.

* ``apply_theme()``  injects the global CSS (call once from ``app.py``).
* A Plotly template named ``curve_dark`` is registered and made the default as
  soon as this module is imported, so every chart shares one look.
* ``page_header()`` and ``stepper()`` are small HTML components used by pages.
"""
from __future__ import annotations

from html import escape
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from streamlit.errors import StreamlitAPIException

# --------------------------------------------------------------------------
# Palette (keep in sync with .streamlit/config.toml and ui/style.css)
# --------------------------------------------------------------------------
BG = "#101820"
SURFACE = "#18232D"
SURFACE_2 = "#202E39"
BORDER = "#34434E"
TEXT = "#E8EDF0"
MUTED = "#A0ADB5"

ACCENT = "#78A9C8"   # interactive elements and the original algorithm
RISK = "#D97870"     # reserved for crash / risk values
AMBER = "#D6A45D"
VIOLET = "#A89BC4"
GREEN = "#7EAD91"
BLUE = "#78A9C8"

GRID = "rgba(160,173,181,0.16)"
MUTED_LINE = "rgba(160,173,181,0.28)"   # background lines (e.g. individual assets)
MUTED_BAR = "#596873"                   # non-highlighted bars

# Correlation heatmaps: negative = accent, neutral = surface, positive = risk.
DIVERGING = [[0.0, "#78A9C8"], [0.5, "#25333D"], [1.0, RISK]]

_FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"
_CSS_PATH = Path(__file__).with_name("style.css")
_ASSETS = Path(__file__).resolve().parents[1] / "assets"


# --------------------------------------------------------------------------
# Plotly template
# --------------------------------------------------------------------------
def _build_template() -> go.layout.Template:
    axis = dict(
        gridcolor=GRID,
        zerolinecolor="rgba(160,173,181,0.30)",
        linecolor="rgba(160,173,181,0.25)",
        tickfont=dict(color=MUTED),
        title=dict(font=dict(color=MUTED, size=12)),
        showline=False,
        ticks="",
        automargin=True,
    )
    template = go.layout.Template()
    template.layout = go.Layout(
        font=dict(family=_FONT, color=TEXT, size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[ACCENT, RISK, AMBER, VIOLET, GREEN, BLUE],
        title=dict(font=dict(size=16, color=TEXT), x=0.0, xanchor="left"),
        xaxis=axis,
        yaxis=axis,
        hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=BORDER, font=dict(color=TEXT)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        colorscale=dict(diverging=DIVERGING),
        margin=dict(l=24, r=24, t=64, b=28),
    )
    template.data.bar = [go.Bar(marker=dict(line=dict(width=0)))]
    template.data.histogram = [go.Histogram(marker=dict(line=dict(width=0)))]
    return template


def register_plotly_template() -> None:
    """Register the dark template and make it the Plotly default (idempotent)."""
    if "curve_dark" not in pio.templates:
        pio.templates["curve_dark"] = _build_template()
    pio.templates.default = "curve_dark"


register_plotly_template()


# --------------------------------------------------------------------------
# Global CSS and sidebar logo
# --------------------------------------------------------------------------
def apply_theme() -> None:
    """Inject the global stylesheet and set the sidebar logo."""
    css = _CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    logo, icon = _ASSETS / "logo.svg", _ASSETS / "icon.svg"
    if logo.exists():
        st.logo(str(logo), icon_image=str(icon) if icon.exists() else None, size="large")


# --------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------
def page_header(title: str, subtitle: str | None = None, eyebrow: str | None = None) -> None:
    """Consistent page title block: eyebrow label, big title, muted subtitle."""
    parts = ['<div class="cp-header">']
    if eyebrow:
        parts.append(f'<div class="cp-eyebrow">{escape(eyebrow)}</div>')
    parts.append(f'<h1 class="cp-title">{escape(title)}</h1>')
    if subtitle:
        parts.append(f'<p class="cp-sub">{escape(subtitle)}</p>')
    parts.append("</div>")
    st.html("".join(parts))


def stepper(labels: list[str], current: int) -> None:
    """Horizontal wizard progress. ``current`` is 1-based."""
    items = []
    for index, label in enumerate(labels, start=1):
        state = "done" if index < current else "active" if index == current else "todo"
        dot = "✓" if state == "done" else f"{index:02d}"
        bar = '<span class="bar"></span>' if index < len(labels) else ""
        items.append(
            f'<div class="cp-step {state}"><span class="dot">{dot}</span>'
            f'<span class="lbl">{escape(label)}</span>{bar}</div>'
        )
    st.html(f'<div class="cp-stepper">{"".join(items)}</div>')


def page_link(page: str, label: str, icon: str | None = None) -> None:
    """A link to another page of the app.

    Pages are registered by ``app.py``. When a page script runs on its own (for example in tests),
    a plain hint is shown instead of failing.
    """
    try:
        st.page_link(page, label=label, icon=icon)
    except StreamlitAPIException:
        st.caption(f"{label}: open it from the sidebar.")
