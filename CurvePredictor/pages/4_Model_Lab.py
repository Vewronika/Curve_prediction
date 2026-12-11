"""Inspect the saved ML artifact and train the logistic prototype."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import ML_MODEL_PATHS
from data_acess.db_utils import fetch_all_dataset_names
from machine_learning.baseline import load_model_artifact
from train_ml import run_training
from ui import ACCENT, MUTED_BAR, page_header


page_header(
    "Model lab",
    "Inspect saved ML models or train a new classifier.",
    eyebrow="Models · Train & inspect",
)

model_labels = {
    "Dummy prior": "dummy_prior",
    "Gradient boosting": "gradient_boosting",
    "MLP neural network": "mlp",
    "Random forest": "random_forest",
    "Logistic regression": "logistic_regression",
}
trainable_models = {
    "MLP neural network": "mlp",
    "Gradient boosting": "gradient_boosting",
    "Random forest": "random_forest",
    "Logistic regression": "logistic_regression",
}
if "pending_model_lab_inspection" in st.session_state:
    st.session_state["model_lab_inspection_model"] = st.session_state.pop(
        "pending_model_lab_inspection"
    )
st.subheader("Saved models")
inspection_model = st.selectbox(
    "Model to inspect",
    list(model_labels),
    index=list(model_labels).index("Random forest"),
    key="model_lab_inspection_model",
)
inspection_path = Path(ML_MODEL_PATHS[model_labels[inspection_model]])
if inspection_path.exists():
    try:
        artifact = load_model_artifact(inspection_path)
        metadata = artifact.get("metadata", {})
        model_name = metadata.get("model_name", "Unknown model").replace("_", " ").title()
        status_columns = st.columns(4)
        status_columns[0].metric("Model", model_name)
        training_examples = metadata.get("training_examples")
        status_columns[1].metric(
            "Training examples",
            f"{training_examples:,}" if isinstance(training_examples, int) else "Unknown",
        )
        positive_rate = metadata.get("training_positive_rate")
        status_columns[2].metric(
            "Training positive rate",
            f"{positive_rate:.1%}" if isinstance(positive_rate, (int, float)) else "Unknown",
        )
        status_columns[3].metric("Portfolio size", metadata.get("asset_count", "Unknown"))

        with st.container(border=True):
            st.markdown("**Training data summary**")
            st.write(
                f"Universe: **{metadata.get('universe', 'Unknown')}** · "
                f"Membership: **{metadata.get('membership_type', 'Unknown')}** · "
                f"Requested history: **{metadata.get('years_requested', 'Unknown')} years**"
            )
            st.write(
                f"Price dates: **{metadata.get('first_price_date', 'Unknown')}** through "
                f"**{metadata.get('last_price_date', 'Unknown')}**"
            )
            windows = metadata.get("window_triples", [])
            st.write(f"(K_prior, K_active, horizon): **{windows or 'Not recorded'}**")
            st.write(f"B thresholds: **{metadata.get('b_percents', 'Not recorded')}**")
            st.write(f"Supported crash counts: **{metadata.get('supported_k_targets', 'Not recorded')}**")
            excluded = metadata.get("excluded_tickers", [])
            st.caption(f"Assets excluded for limited or incomplete history: {len(excluded)}")

        st.markdown("**Features used by this model**")
        st.dataframe(
            pd.DataFrame({"Feature": artifact["feature_columns"]}),
            width="stretch",
            hide_index=True,
        )
    except Exception as exc:
        st.error(f"The saved model artifact could not be read: {exc}")
else:
    st.info(f"No saved {inspection_model} model was found. Configure a training run below.")

st.subheader("Train a model")
st.write(
    "Training downloads historical prices for the selected universe, creates labeled examples, "
    "evaluates a chronological holdout against the dummy, logistic, random-forest, and "
    "gradient-boosting, and MLP benchmarks, "
    "then saves the selected model and refreshes the pooled dummy-prior artifact."
)
st.warning(
    "Training replaces the saved artifact for the selected model and the dummy-prior baseline when it completes. "
    "The holdout evaluation is preliminary and does not remove survivorship bias from current index membership."
)

try:
    universes = fetch_all_dataset_names()
except Exception as exc:
    universes = []
    st.error(f"Could not load market universes from the local database: {exc}")

if not universes:
    st.info("No market universes are available. Initialize the local database before training.")
else:
    default_universe = "Nasdaq 100" if "Nasdaq 100" in universes else universes[0]
    with st.form("model_lab_training_form"):
        training_model = st.selectbox(
            "Model to train",
            list(trainable_models),
            key="model_lab_training_model",
        )
        training_universe = st.selectbox(
            "Training universe",
            universes,
            index=universes.index(default_universe),
        )
        years = st.select_slider(
            "Historical data period (years)",
            options=[1, 3, 5, 10],
            value=10,
        )
        stride = st.select_slider(
            "Cutoff spacing (observations)",
            options=[1, 5, 10],
            value=5,
            help="A larger spacing creates fewer overlapping training examples and usually trains faster.",
        )
        train_requested = st.form_submit_button(
            f"Train and save {training_model}", type="primary"
        )

    if train_requested:
        try:
            model_name = trainable_models[training_model]
            artifact_path = ML_MODEL_PATHS[model_name]
            with st.status("Training model", expanded=True) as status:
                status.write("Fetching historical prices and building examples...")
                evaluation = run_training(
                    training_universe,
                    years=int(years),
                    stride=int(stride),
                    model_name=model_name,
                    model_output=artifact_path,
                )
                status.update(label="Training complete", state="complete", expanded=False)
            st.session_state.model_lab_metrics = evaluation.metrics.reset_index()
            st.session_state.model_lab_summary = {
                "train_last_cutoff": str(evaluation.train_last_cutoff),
                "test_first_cutoff": str(evaluation.test_first_cutoff),
                "gap_observations": evaluation.gap_observations,
            }
            st.session_state.pending_model_lab_inspection = training_model
            st.success(
                f"Saved {training_model} and refreshed the dummy-prior baseline."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Training failed: {exc}")

metrics = st.session_state.get("model_lab_metrics")
if metrics is not None:
    st.subheader("Latest chronological holdout evaluation")
    if {"model", "brier_score", "log_loss"}.issubset(metrics.columns):
        metric_columns = st.columns(2)
        for metric_column, (field, label) in zip(
            metric_columns, [("brier_score", "Brier score"), ("log_loss", "Log loss")]
        ):
            best_value = metrics[field].min()
            bar_colors = [ACCENT if value == best_value else MUTED_BAR for value in metrics[field]]
            metric_figure = go.Figure(
                go.Bar(
                    x=metrics["model"],
                    y=metrics[field],
                    marker_color=bar_colors,
                    texttemplate="%{y:.4f}",
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            metric_figure.update_layout(title=f"{label} (lower is better)", height=340, showlegend=False)
            metric_column.plotly_chart(metric_figure, width="stretch", theme=None)
    st.dataframe(metrics, width="stretch", hide_index=True)
    split_summary = st.session_state.get("model_lab_summary", {})
    st.caption(
        f"Training data ends at {split_summary.get('train_last_cutoff', 'unknown')}; "
        f"test data starts at {split_summary.get('test_first_cutoff', 'unknown')}; "
        f"gap: {split_summary.get('gap_observations', 'unknown')} observations. "
        "Lower Brier score and log loss indicate better probability estimates."
    )

st.divider()
st.markdown("**What the prototype learns**")
st.write(
    "Each training example uses only prices available at its historical cutoff. Its label is 1 when "
    "at least k_target assets cross the drift-adjusted B barrier during the future horizon, and 0 otherwise. "
    "The saved logistic model is refit on all generated examples after the chronological holdout is evaluated."
)
