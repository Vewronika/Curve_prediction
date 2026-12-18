"""Train the ML models and the meta-model on the research tables, and inspect how well they did."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import HISTORY_DIR, TRAINED_MODELS_PATH
from machine_learning.stacking import (
    DESCRIPTIONS,
    META,
    label,
    load_models,
    load_training_tables,
    save_models,
    train_models,
)
from train_models import available_tables
from ui import ACCENT, AMBER, MUTED_BAR, VIOLET, page_header

KIND_COLORS = {"algorithm": ACCENT, "ml": VIOLET, "meta": AMBER}
ALGORITHM = {"mode1", "mode2", "mode1plus", "mode2plus"}

page_header(
    "Model lab",
    "Train the machine-learning models on the research history and see how well every model did on unseen years.",
    eyebrow="Models · Train & inspect",
)


def _kind(key: str) -> str:
    return "algorithm" if key in ALGORITHM else "meta" if key == META else "ml"


# ---------------------------------------------------------------- how it works
with st.expander("How the models work", expanded=False):
    st.markdown(
        "**1. Training data.** The research history tables hold, for many past dates and many settings "
        "(N, k, K, B, daily or weekly), the market situation, the algorithm's probabilities and what really happened "
        "afterwards. They are built from the Ken French data library, so failed companies are included "
        "(no survivorship bias).\n\n"
        "**2. Models.**\n"
        + "\n".join(f"- **{label(k)}**: {DESCRIPTIONS[k]}" for k in
                    ["logistic", "random_forest", "gradient_boosting", "mlp", "recalibrated", "average_rate", META])
        + "\n\n**3. Honest testing (walk-forward).** Dates are split into five periods in time order. Each period is "
        "predicted only by models trained on earlier periods, with a gap so that no training outcome overlaps the "
        "test period. The meta-model learns from those out-of-sample predictions. The scores below are for the "
        "last 15% of dates, which no model saw during training.\n\n"
        "**4. Use in the app.** After testing, every model is refitted on all data and used on the Model comparison, "
        "Predictor Engine and Backtest pages. The inputs are scale-free (for example the barrier measured in units "
        "of volatility), so the models work for any N, K, B and k, with a warning outside the training range."
    )

# ---------------------------------------------------------------- trained models
st.subheader("Trained models")
path = Path(TRAINED_MODELS_PATH)
trained = None
if path.exists():
    try:
        trained = load_models(path)
    except Exception as exc:
        st.error(f"The saved models could not be read ({exc}). Train them again below.")
if trained is None:
    st.info("No trained models yet. Train them below; it takes a few minutes.")
else:
    meta = trained.metadata
    cols = st.columns(4)
    cols[0].metric("Training rows", f"{meta.get('training_rows', 0):,}",
                   help=f"Sampled from {meta.get('available_rows', 0):,} available rows.")
    cols[1].metric("History from", str(meta.get("first_date", "?"))[:4],
                   help=f"{meta.get('first_date', '?')} to {meta.get('last_date', '?')}")
    cols[2].metric("Test years from", str(meta.get("test_first_date", "?"))[:4],
                   help=f"Scores below are for dates from {meta.get('test_first_date', '?')}, never seen in training.")
    cols[3].metric("Crash frequency", f"{meta.get('crash_rate', 0):.1%}")
    rng = trained.trained_range
    st.caption(
        f"Tables: {', '.join(meta.get('tables', [])) or 'unknown'} · algorithm modes: "
        f"{', '.join(label(m) for m in trained.modes)} · N {rng['N'][0]:g}–{rng['N'][1]:g}, K {rng['K'][0]:g}–{rng['K'][1]:g}, "
        f"B {rng['B'][0]:g}% to {rng['B'][1]:g}%, intervals {', '.join(rng['intervals'])} · trained {meta.get('created', '?')}"
    )

    scores = trained.scores.copy()
    scores["kind"] = [_kind(k) for k in scores.index]
    st.markdown("**How good was each model on the test years?**")
    ordered = scores.sort_values("brier", ascending=False)
    figure = go.Figure(go.Bar(
        x=ordered["skill"], y=[label(k) for k in ordered.index], orientation="h",
        marker_color=[KIND_COLORS[k] for k in ordered["kind"]],
        text=[f"{v:+.3f}" for v in ordered["skill"]], textposition="outside", cliponaxis=False,
    ))
    figure.add_vline(x=0, line_color=MUTED_BAR)
    low, high = min(0.0, float(ordered["skill"].min())), max(0.0, float(ordered["skill"].max()))
    pad = 0.18 * max(high - low, 0.05)
    figure.update_layout(height=60 + 32 * len(ordered), margin=dict(l=24, r=60, t=20, b=28),
                         xaxis_range=[low - pad, high + pad],
                         xaxis_title="Skill vs. always saying the average (higher is better; 0 = no skill)")
    st.plotly_chart(figure, width="stretch", theme=None)

    table = pd.DataFrame({
        "Model": [label(k) for k in scores.index],
        "Average forecast": scores["mean_forecast"].map("{:.1%}".format),
        "Real frequency": scores["crash_rate"].map("{:.1%}".format),
        "Brier score": scores["brier"].map("{:.4f}".format),
        "Skill vs. average": scores["skill"].map("{:+.3f}".format),
        "Ranking (AUC)": scores["auc"].map("{:.3f}".format),
        "Timing within a setup (AUC)": scores["auc_within_setup"].map("{:.3f}".format),
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        "Ranking (AUC): does the model give higher probabilities to dates where the event happened, across all settings? "
        "Timing within a setup: the same, but only comparing dates of one setting with each other, so it shows "
        "whether the model knows *when* risk rises, not only *which settings* are risky. 0.5 is a coin flip."
    )

    if not trained.selector.empty:
        st.markdown("**Model selector: the best model for each kind of setup**")
        selector = trained.selector
        st.dataframe(pd.DataFrame({
            "Portfolio size": selector["size"],
            "Barrier": selector["barrier"],
            "Test dates": selector["rows"],
            "Real frequency": selector["crash_rate"].map("{:.1%}".format),
            "Best model": selector["best_model"].map(label),
            "Its Brier": selector["best_brier"].map("{:.4f}".format),
            "Meta-model Brier": selector["meta_brier"].map("{:.4f}".format),
        }), hide_index=True, width="stretch")
        st.caption(
            "Barrier depth is measured relative to volatility: a deep barrier is far away for these assets, a shallow "
            "one is close. Model comparison uses this table to point out the model that did best for setups like yours."
        )

# ---------------------------------------------------------------- training
st.subheader("Train the models")
tables = available_tables(HISTORY_DIR)
if not tables:
    st.info("No research history tables yet. Build them with `run_overnight_builds.ps1` (or `build_history_dataset.py`).")
    st.stop()


def _table_label(path: Path) -> str:
    try:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        modes = ", ".join(label(m) for m in meta.get("modes", []))
        return f"{path.stem} ({meta.get('rows', 0):,} rows; {modes})"
    except (OSError, ValueError):
        return path.stem


with st.form("train_models_form"):
    chosen = st.multiselect("History tables", tables, default=tables, format_func=_table_label,
                            help="Tables built with different algorithm modes are combined using the modes they share.")
    max_rows = st.select_slider("Rows used for training", options=[20000, 60000, 150000, 0], value=60000,
                                format_func=lambda v: "all rows" if v == 0 else f"{v:,}",
                                help="Rows are sampled evenly over all dates. More rows: better models, longer training.")
    start = st.form_submit_button("Train and save", type="primary")
st.caption("Training replaces the saved models. With 60,000 rows it takes about 2–5 minutes.")

if start:
    if not chosen:
        st.error("Choose at least one table.")
    else:
        try:
            with st.status("Training the models...", expanded=True) as status:
                frame = load_training_tables(chosen)
                result = train_models(frame, max_rows=max_rows or None, progress=status.write)
                save_models(result, TRAINED_MODELS_PATH)
                status.update(label="Training finished and saved.", state="complete", expanded=False)
            st.cache_resource.clear()
            st.rerun()
        except Exception as exc:
            st.error(f"Training failed: {exc}")
