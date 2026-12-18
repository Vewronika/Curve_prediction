"""Load the trained ML models once per Streamlit server (reloaded when the file changes)."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

import config
from application.model_comparison import load_trained_models


@st.cache_resource(show_spinner="Loading the trained models...", max_entries=2)
def _load(path: str, modified: float):
    return load_trained_models(path)


def cached_trained_models(path: str | Path | None = None):
    """The saved models, or None when none exist. Errors are raised to the caller."""
    path = Path(path or config.TRAINED_MODELS_PATH)
    if not path.exists():
        return None
    return _load(str(path), path.stat().st_mtime)
