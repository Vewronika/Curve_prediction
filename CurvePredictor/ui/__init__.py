"""UI layer: theme, CSS and small presentational helpers."""
from .theme import (
    ACCENT,
    AMBER,
    BLUE,
    DIVERGING,
    GREEN,
    MUTED,
    MUTED_BAR,
    MUTED_LINE,
    RISK,
    TEXT,
    VIOLET,
    apply_theme,
    page_header,
    page_link,
    register_plotly_template,
    stepper,
)

__all__ = [
    "ACCENT", "AMBER", "BLUE", "DIVERGING", "GREEN", "MUTED", "MUTED_BAR",
    "MUTED_LINE", "RISK", "TEXT", "VIOLET",
    "apply_theme", "page_header", "page_link", "register_plotly_template", "stepper",
]
