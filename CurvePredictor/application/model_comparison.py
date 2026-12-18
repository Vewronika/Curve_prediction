"""All crash-probability models side by side for one Predictor Engine input.

For the run's prices and settings this computes:

* the four algorithm modes (Mode 1 and 2, and the research versions 1+ and 2+),
  with the fast implementations (same results as ``method/algorithm.py``);
* the ML models and the meta-model trained on the research history tables
  (``train_models.py`` or the Model Lab page);
* the model that did best on the test years for similar setups (the "model
  selector"), and notes where the run lies outside the training range.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from config import TRAINED_MODELS_PATH
from data_acess import math_adapter
from machine_learning.features import model_features, outside_training_range, run_feature_row
from machine_learning.stacking import (
    ALGORITHM_MODES,
    BASE_MODELS,
    DESCRIPTIONS,
    META,
    TrainedModels,
    label,
    load_models,
    predict_frame,
    recommend,
)
from method import algorithm_fast, algorithm_plus

_RUNNERS = {
    "mode1": algorithm_fast.run_algorithm_fast,
    "mode2": algorithm_fast.run_algorithm_mode2_fast,
    "mode1plus": algorithm_plus.run_algorithm_mode1_plus,
    "mode2plus": algorithm_plus.run_algorithm_mode2_plus,
}


@dataclass
class ModelEstimate:
    key: str
    label: str
    kind: str                     # "algorithm", "ml" or "meta"
    probability: float | None
    description: str
    test_brier: float | None = None
    test_skill: float | None = None
    status: str = "Completed"


@dataclass
class Comparison:
    estimates: list[ModelEstimate]
    final: ModelEstimate | None = None          # the meta-model, when trained models exist
    recommendation: dict | None = None
    notes: list[str] = field(default_factory=list)
    models_available: bool = False
    metadata: dict = field(default_factory=dict)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([e.__dict__ for e in self.estimates])


def load_trained_models(path: str | Path = TRAINED_MODELS_PATH) -> TrainedModels | None:
    """The saved models, or None when none have been trained yet."""
    path = Path(path)
    if not path.exists():
        return None
    return load_models(path)


def algorithm_outputs(prices: pd.DataFrame, *, k_prior: int, k: int, k_target: int, b_percent: float,
                      modes=ALGORITHM_MODES) -> dict[str, dict]:
    """Full outputs of the requested algorithm modes for the run's prices."""
    prior_inputs, active_inputs, n_assets = math_adapter.df_to_math_inputs(prices, k_prior, k)
    outputs = {}
    for mode in modes:
        outputs[mode] = _RUNNERS[mode](prior_inputs, active_inputs, n_assets, k_prior, k, k_target, b_percent / 100.0)
    return outputs


def compare_models(
    *,
    prices: pd.DataFrame,
    k_prior: int,
    k: int,
    k_target: int,
    b_percent: float,
    frequency: str = "1d",
    trained: TrainedModels | None = None,
) -> Comparison:
    """Every available model's crash probability for one input."""
    outputs = algorithm_outputs(prices, k_prior=k_prior, k=k, k_target=k_target, b_percent=b_percent)
    scores = trained.scores if trained is not None else None

    def scored(key):
        if scores is None or key not in scores.index:
            return None, None
        return float(scores.loc[key, "brier"]), float(scores.loc[key, "skill"])

    estimates = []
    for mode, output in outputs.items():
        brier, skill = scored(mode)
        estimates.append(ModelEstimate(mode, label(mode), "algorithm", float(output["crash_probability"]),
                                       DESCRIPTIONS[mode], brier, skill))
    comparison = Comparison(estimates=estimates)
    if trained is None:
        comparison.notes.append(
            "No trained ML models yet. Train them in Model Lab (or run `python train_models.py`)."
        )
        return comparison

    row = run_feature_row(prices, k_prior=k_prior, k=k, k_target=k_target, b_percent=b_percent, interval=frequency)
    for mode in trained.modes:
        row[f"{mode}_probability"] = float(outputs[mode]["crash_probability"])
    predictions = predict_frame(trained, row).iloc[0]
    for key in [m for m in BASE_MODELS] + [META]:
        brier, skill = scored(key)
        kind = "meta" if key == META else "ml"
        estimates.append(ModelEstimate(key, label(key), kind, float(predictions[key]), DESCRIPTIONS[key], brier, skill))
    comparison.final = estimates[-1]
    comparison.models_available = True
    comparison.metadata = dict(trained.metadata)
    barrier_z = float(model_features(row)["barrier_z"].iloc[0])
    comparison.recommendation = recommend(trained, prices.shape[1], barrier_z)
    comparison.notes.extend(outside_training_range(
        {"N": prices.shape[1], "K": k, "K_prior": k_prior, "B": b_percent, "q": k_target / prices.shape[1],
         "interval": frequency},
        trained.trained_range,
    ))
    return comparison


__all__ = ["Comparison", "ModelEstimate", "algorithm_outputs", "compare_models", "load_trained_models"]
