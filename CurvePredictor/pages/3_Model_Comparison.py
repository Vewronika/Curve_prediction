"""Run selected model variants on the latest Predictor Engine price panel."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from application.model_comparison import (
    LOGISTIC_MODEL,
    MODE2_MODEL,
    RANDOM_FOREST_MODEL,
    DUMMY_MODEL,
    GRADIENT_BOOSTING_MODEL,
    MLP_MODEL,
    compare_models,
)
from ui import ACCENT, MUTED_BAR, page_header


page_header(
    "Model comparison",
    "Rerun the original algorithm alongside selected alternatives on the same saved input.",
    eyebrow="Models · Benchmark",
)

context = st.session_state.get("last_prediction_context")
if context is None:
    st.info(
        "Run an analysis in Predictor Engine first. This page uses that run’s exact price panel and settings for comparison."
    )
    st.stop()

st.subheader("Input from the latest Predictor Engine run")
summary_columns = st.columns(4)
summary_columns[0].metric("Assets (N)", context["asset_count"])
summary_columns[1].metric("Crash count (k)", context["k_target"])
summary_columns[2].metric("Prior / active windows", f"{context['k_prior']} / {context['k']}")
summary_columns[3].metric("Barrier (B)", f"{context['b_percent']:g}%")
st.caption(
    f"Source: {context.get('data_source') or 'Saved price panel'} · "
    f"Frequency: {context.get('frequency', 'unknown')} · "
    f"Price rows: {len(context['prices'])} · "
    f"Target date: {context.get('target_date') or 'not specified'}"
)

st.subheader("Choose additional models")
st.caption(
    "The original algorithm always runs as the reference. Select any additional models to run with it."
)
with st.form("model_comparison_form"):
    selected_models = st.multiselect(
        "Models to include",
        options=[
            MODE2_MODEL,
            DUMMY_MODEL,
            LOGISTIC_MODEL,
            RANDOM_FOREST_MODEL,
            GRADIENT_BOOSTING_MODEL,
            MLP_MODEL,
        ],
        default=[
            MODE2_MODEL,
            DUMMY_MODEL,
            LOGISTIC_MODEL,
            RANDOM_FOREST_MODEL,
            GRADIENT_BOOSTING_MODEL,
            MLP_MODEL,
        ],
        key="comparison_models",
        help="Choose multiple variants for the same saved input. Unsupported settings are reported in the results table.",
    )
    submitted = st.form_submit_button("Run comparison", type="primary")

if submitted:
    try:
        with st.spinner("Running the selected models on the saved price panel..."):
            run, rows = compare_models(
                prices=context["prices"],
                k_prior=context["k_prior"],
                k=context["k"],
                k_target=context["k_target"],
                b_percent=context["b_percent"],
                frequency=context.get("frequency", "1d"),
                selected_models=selected_models,
            )
        st.session_state.model_comparison_result = {
            "run_id": context["run_id"],
            "selected_models": list(selected_models),
            "rows": rows,
            "model_output": run.model_output,
        }
    except Exception as exc:
        st.session_state.pop("model_comparison_result", None)
        st.error(f"The comparison could not be completed: {exc}")

comparison = st.session_state.get("model_comparison_result")
if comparison is not None:
    if comparison.get("run_id") != context["run_id"]:
        st.info("The Predictor Engine input has changed. Run comparison again to refresh these results.")
    elif comparison.get("selected_models") != list(selected_models):
        st.info("Your model selection has changed. Run comparison again to apply it.")
    else:
        st.subheader("Results")
        chart_data = pd.DataFrame(comparison["rows"])
        chart_data["Probability"] = pd.to_numeric(chart_data["Probability"], errors="coerce")
        chart_data = chart_data.dropna(subset=["Probability"])
        if not chart_data.empty:
            bar_colors = [
                ACCENT if name == "Original algorithm" else MUTED_BAR
                for name in chart_data["Model"]
            ]
            comparison_figure = go.Figure(
                go.Bar(
                    x=chart_data["Model"],
                    y=chart_data["Probability"] * 100,
                    marker_color=bar_colors,
                    texttemplate="%{y:.3f}%",
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{x}<br>%{y:.4f}%<extra></extra>",
                )
            )
            comparison_figure.update_layout(
                title="Estimated crash probability by model",
                yaxis_title="Crash probability (%)",
                height=400,
                showlegend=False,
            )
            st.plotly_chart(comparison_figure, width="stretch", theme=None)
        table = pd.DataFrame(comparison["rows"])
        table["Probability"] = table["Probability"].map(
            lambda value: f"{value * 100:.4f}%" if pd.notna(value) else "—"
        )
        table = table.rename(columns={"Probability": "Crash probability"})
        st.dataframe(table, width="stretch", hide_index=True)
        st.caption(
        "The trained ML estimates are shown when the saved models support these settings. "
        "Dummy prior is a pooled training-set rate and ignores the current run’s features and settings."
        )

st.divider()
st.caption(
    "The ML models are exploratory prototypes. Their training universe uses current membership, "
    "and portfolio composition can differ from historical training data."
)
