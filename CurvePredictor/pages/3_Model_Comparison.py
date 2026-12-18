"""Every crash-probability model on the latest Predictor Engine input."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from application.model_comparison import compare_models
from application.trained_models import cached_trained_models
from machine_learning.stacking import label
from ui import ACCENT, AMBER, VIOLET, page_header, page_link

KIND_COLORS = {"algorithm": ACCENT, "ml": VIOLET, "meta": AMBER}
KIND_NAMES = {"algorithm": "Algorithm", "ml": "Machine learning", "meta": "Meta-model"}


def _percent(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    if 0 < value < 0.0001:
        return f"{value * 100:.1e}%"
    return f"{value * 100:.2f}%"


def _number(value) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.3f}"


page_header(
    "Model comparison",
    "Every model's crash probability for your latest Predictor Engine run, and how good each was on unseen years.",
    eyebrow="Models · Benchmark",
)

context = st.session_state.get("last_prediction_context")
if context is None:
    st.info("Run an analysis in Predictor Engine first. This page uses that run's prices and settings.")
    page_link("pages/1_Predictor_Engine.py", "Open Predictor Engine", icon=":material/query_stats:")
    st.stop()

st.subheader("Input from the latest Predictor Engine run")
summary = st.columns(4)
summary[0].metric("Assets (N)", context["asset_count"])
summary[1].metric("Crash count (k)", context["k_target"])
summary[2].metric("Prior / active windows", f"{context['k_prior']} / {context['k']}")
summary[3].metric("Barrier (B)", f"{context['b_percent']:g}%")
st.caption(
    f"Source: {context.get('data_source') or 'saved price panel'} · Interval: {context.get('frequency', '1d')} · "
    f"Target date: {context.get('target_date') or 'not specified'}"
)

try:
    trained = cached_trained_models()
except Exception as exc:  # an old or broken file must not break the page
    trained = None
    st.warning(f"The saved models could not be loaded ({exc}). Retrain them in Model Lab.")

try:
    with st.spinner("Running all models..."):
        comparison = compare_models(
            prices=context["prices"], k_prior=context["k_prior"], k=context["k"], k_target=context["k_target"],
            b_percent=context["b_percent"], frequency=context.get("frequency", "1d"), trained=trained,
        )
except Exception as exc:
    st.error(f"The comparison could not be completed: {exc}")
    st.stop()

table = comparison.table()
mode1 = table.loc[table["key"] == "mode1", "probability"].iloc[0]

st.subheader("Result")
with st.container(key="result_hero"):
    hero = st.columns(2)
    if comparison.final is not None:
        hero[0].metric("Combined estimate (meta-model)", _percent(comparison.final.probability),
                       help="A small neural network that combines all models below.")
    else:
        hero[0].metric("Combined estimate (meta-model)", "not trained")
    hero[1].metric("Original algorithm (Mode 1)", _percent(mode1))
recommendation = comparison.recommendation
if recommendation:
    best = recommendation["best_model"]
    best_probability = table.loc[table["key"] == best, "probability"]
    shown_probability = f" It says **{_percent(best_probability.iloc[0])}** for this run." if len(best_probability) else ""
    st.info(
        f"**Model selector:** for setups like this one ({recommendation['size']}, {recommendation['barrier']}), "
        f"the most accurate model on the test years was **{label(best)}** (Brier {recommendation['best_brier']:.3f}; "
        f"meta-model {recommendation['meta_brier']:.3f}; {int(recommendation['rows'])} test dates).{shown_probability}"
    )

for note in comparison.notes:
    st.warning(note)

st.subheader("All models")
chart = table.dropna(subset=["probability"]).iloc[::-1]
figure = go.Figure(go.Bar(
    x=chart["probability"] * 100, y=chart["label"], orientation="h",
    marker_color=[KIND_COLORS[k] for k in chart["kind"]],
    text=[_percent(p) for p in chart["probability"]], textposition="outside", cliponaxis=False,
    hovertemplate="%{y}: %{x:.3f}%<extra></extra>",
))
figure.update_layout(
    height=60 + 34 * len(chart), margin=dict(l=24, r=60, t=20, b=28), showlegend=False,
    xaxis=dict(title="Crash probability (%)", range=[0, max(5.0, float(chart["probability"].max()) * 118)]),
)
st.plotly_chart(figure, width="stretch", theme=None)
st.caption("Blue: the algorithm (4 modes). Violet: machine-learning models. Amber: the meta-model that combines them.")

shown = pd.DataFrame({
    "Model": table["label"],
    "Type": table["kind"].map(KIND_NAMES),
    "Crash probability": table["probability"].map(_percent),
    "Brier on test years": table["test_brier"].map(_number),
    "Skill vs. average": table["test_skill"].map(_number),
    "What it is": table["description"],
})
st.dataframe(shown, hide_index=True, width="stretch")

with st.expander("How to read this"):
    st.markdown(
        "- **Crash probability** is each model's estimate that at least k of the N assets fall to B within the next K steps.\n"
        "- **Brier on test years** is the average squared error of a model's probabilities on the most recent years "
        "of the research data, which no model saw during training. Lower is better.\n"
        "- **Skill vs. average** compares that with always saying the average crash frequency: above 0 beats it, "
        "below 0 is worse.\n"
        "- The algorithm modes are known to give probabilities that are too low. The ML models learn from what "
        "really happened, and the meta-model learns which model to trust in which situation.\n"
        "- One run cannot show which model is right. The **Backtest** page scores them over many past dates."
    )

if comparison.models_available:
    meta = comparison.metadata
    st.caption(
        f"ML models trained on {meta.get('training_rows', 0):,} rows from "
        f"{', '.join(meta.get('datasets', [])) or 'the research tables'} ({meta.get('first_date')} to "
        f"{meta.get('last_date')}); test years start {meta.get('test_first_date')}. Details in Model Lab."
    )
else:
    page_link("pages/4_Model_Lab.py", "Train the ML models in Model Lab", icon=":material/model_training:")
