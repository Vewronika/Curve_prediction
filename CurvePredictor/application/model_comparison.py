"""Run the available model variants against one saved Predictor Engine input."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import pandas as pd

from application.pipeline import PredictionRun, run_prediction
from config import ML_MODEL_PATHS
from machine_learning.baseline import load_model_artifact, predict_probability
from machine_learning.dataset import build_prediction_features


MODE2_MODEL = "Algorithm Mode 2"
DUMMY_MODEL = "Dummy prior"
LOGISTIC_MODEL = "Logistic regression"
RANDOM_FOREST_MODEL = "Random forest"
GRADIENT_BOOSTING_MODEL = "Gradient boosting"
MLP_MODEL = "MLP neural network"
SAVED_ML_MODELS = {
    DUMMY_MODEL: ML_MODEL_PATHS["dummy_prior"],
    LOGISTIC_MODEL: ML_MODEL_PATHS["logistic_regression"],
    RANDOM_FOREST_MODEL: ML_MODEL_PATHS["random_forest"],
    GRADIENT_BOOSTING_MODEL: ML_MODEL_PATHS["gradient_boosting"],
    MLP_MODEL: ML_MODEL_PATHS["mlp"],
}


def compare_models(
    *,
    prices: pd.DataFrame,
    k_prior: int,
    k: int,
    k_target: int,
    b_percent: float,
    frequency: str,
    selected_models: Iterable[str],
) -> tuple[PredictionRun, list[dict[str, object]]]:
    """Rerun the original algorithm and selected models on the same price panel."""
    selected = set(selected_models)
    run = run_prediction(
        data_mode="csv",
        custom_prices=prices,
        k_prior=k_prior,
        k=k,
        k_target=k_target,
        b_percent=b_percent,
        include_mode2=MODE2_MODEL in selected,
    )

    rows: list[dict[str, object]] = [
        _probability_row("Original algorithm", run.model_output, "Completed")
    ]
    if MODE2_MODEL in selected:
        if run.mode2_output is None:
            rows.append(_status_row(MODE2_MODEL, "No result returned"))
        else:
            rows.append(_probability_row(MODE2_MODEL, run.mode2_output, "Completed"))

    for model_name, model_path in SAVED_ML_MODELS.items():
        if model_name not in selected:
            continue
        rows.append(
            _run_saved_ml_model(
                model_name=model_name,
                prices=run.prices,
                k_prior=k_prior,
                k=k,
                k_target=k_target,
                b_percent=b_percent,
                frequency=frequency,
                model_path=model_path,
            )
        )

    return run, rows


def _run_saved_ml_model(
    *,
    model_name: str,
    prices: pd.DataFrame,
    k_prior: int,
    k: int,
    k_target: int,
    b_percent: float,
    frequency: str,
    model_path: str | Path,
) -> dict[str, object]:
    path = Path(model_path)
    if not path.exists():
        if model_name == DUMMY_MODEL:
            return _status_row(
                model_name,
                "Not saved yet; train either ML model in Model Lab to create it",
            )
        return _status_row(model_name, "No trained model artifact is saved")

    try:
        artifact = load_model_artifact(path)
        metadata = artifact.get("metadata", {})
        is_dummy = metadata.get("model_name") == "dummy_prior"
        reason = None if is_dummy else _incompatibility_reason(
            prices=prices,
            k_prior=k_prior,
            k=k,
            k_target=k_target,
            b_percent=b_percent,
            frequency=frequency,
            metadata=metadata,
        )
        if reason:
            return _status_row(model_name, reason)

        features = build_prediction_features(
            prices,
            k_prior=k_prior,
            k_active=k,
            horizon=k,
            k_target=k_target,
            b_percent=b_percent,
        )
        probability = predict_probability(
            artifact["model"], features, artifact["feature_columns"]
        )
        trained_tickers = set(metadata.get("tickers", []))
        same_portfolio = set(prices.columns) == trained_tickers
        note = "Completed"
        if is_dummy:
            note = "Pooled training-set prior; ignores input features and settings"
        if not same_portfolio:
            note += "; portfolio composition differs from training"
        return {
            "Model": model_name,
            "Probability": probability,
            "Status": note,
        }
    except Exception as exc:
        return _status_row(model_name, f"Could not run model: {exc}")


def _incompatibility_reason(
    *,
    prices: pd.DataFrame,
    k_prior: int,
    k: int,
    k_target: int,
    b_percent: float,
    frequency: str,
    metadata: dict,
) -> str | None:
    if frequency != "1d":
        return "This saved model supports daily data only"
    windows = [tuple(values) for values in metadata.get("window_triples", [])]
    if (k_prior, k, k) not in windows:
        return f"Unsupported windows; trained windows are {windows}"
    supported_barriers = metadata.get("b_percents", [])
    if not any(
        _same_number(b_percent, value) for value in supported_barriers
    ):
        return f"Unsupported B; trained barriers are {supported_barriers}"
    if k_target not in metadata.get("supported_k_targets", []):
        return (
            "Unsupported crash count; trained k values are "
            f"{metadata.get('supported_k_targets', [])}"
        )
    if prices.shape[1] != metadata.get("asset_count"):
        return (
            f"Unsupported portfolio size N={prices.shape[1]}; trained size is "
            f"N={metadata.get('asset_count')}"
        )
    return None


def _same_number(left: object, right: object) -> bool:
    try:
        return math.isclose(float(left), float(right))
    except (TypeError, ValueError, OverflowError):
        return False


def _probability_row(
    name: str, output: dict[str, object], status: str
) -> dict[str, object]:
    return {
        "Model": name,
        "Probability": float(output["crash_probability"]),
        "Status": status,
    }


def _status_row(name: str, status: str) -> dict[str, object]:
    return {"Model": name, "Probability": None, "Status": status}
