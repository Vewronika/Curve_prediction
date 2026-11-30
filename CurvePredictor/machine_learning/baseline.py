"""Small, chronological probability baselines for CurvePredictor datasets."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass
class BaselineEvaluation:
    """Fitted baseline estimators and their held-out predictions/scores."""

    models: dict[str, object]
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    feature_columns: list[str]
    train_last_cutoff: object
    test_first_cutoff: object
    gap_observations: int


def chronological_holdout(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_fraction: float = 0.20,
    gap_observations: int | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Split by cutoff date, leaving a gap before the final test block.

    All configurations sharing a cutoff stay together. The gap defaults to
    the largest label horizon in X, preventing training labels from reaching
    into the held-out period when horizons are measured in observations.
    """
    _validate_xy(X, y)
    if isinstance(test_fraction, bool) or not isinstance(test_fraction, (int, float)):
        raise ValueError("test_fraction must be a number between 0 and 1.")
    if not math.isfinite(float(test_fraction)) or not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be a number between 0 and 1.")
    if "horizon" not in X.columns:
        raise ValueError("X must include a 'horizon' feature to set the leakage gap.")

    cutoffs = _cutoff_values(X.index)
    if gap_observations is None:
        gap = int(np.ceil(pd.to_numeric(X["horizon"]).max()))
    else:
        if isinstance(gap_observations, bool) or not isinstance(gap_observations, int) or gap_observations < 0:
            raise ValueError("gap_observations must be a whole number of at least 0.")
        gap = gap_observations

    test_count = max(1, int(math.ceil(len(cutoffs) * float(test_fraction))))
    test_start = len(cutoffs) - test_count
    train_end = test_start - gap
    if train_end < 1:
        raise ValueError("Not enough cutoff dates for the requested test period and gap.")

    train_dates = set(cutoffs[:train_end])
    test_dates = set(cutoffs[test_start:])
    train_mask = X.index.get_level_values("cutoff").isin(train_dates) if isinstance(X.index, pd.MultiIndex) else X.index.isin(train_dates)
    test_mask = X.index.get_level_values("cutoff").isin(test_dates) if isinstance(X.index, pd.MultiIndex) else X.index.isin(test_dates)
    return X.loc[train_mask], y.loc[train_mask], X.loc[test_mask], y.loc[test_mask]


def evaluate_baselines(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_fraction: float = 0.20,
    gap_observations: int | None = None,
    feature_columns: Sequence[str] | None = None,
) -> BaselineEvaluation:
    """Fit dummy, logistic regression, tree, boosting, and MLP benchmarks.

    Scikit-learn is imported only when this function is called so data-building
    tools remain usable without the ML dependency installed.
    """
    X_train, y_train, X_test, y_test = chronological_holdout(
        X,
        y,
        test_fraction=test_fraction,
        gap_observations=gap_observations,
    )
    columns = list(feature_columns) if feature_columns is not None else list(X.columns)
    if not columns or any(column not in X.columns for column in columns):
        raise ValueError("feature_columns must name one or more columns in X.")
    train_features = X_train[columns].astype(float)
    test_features = X_test[columns].astype(float)
    if not np.isfinite(train_features.to_numpy()).all() or not np.isfinite(test_features.to_numpy()).all():
        raise ValueError("Selected features must be finite numeric values.")
    if set(pd.unique(y_train)) != {0, 1}:
        raise ValueError("Training period must contain both crash and non-crash labels.")

    try:
        from sklearn.dummy import DummyClassifier
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
    except ImportError as exc:
        raise ImportError(
            "Baseline training requires scikit-learn. Install it in the project's Python environment."
        ) from exc

    models = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=200,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        ),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                solver="lbfgs",
                alpha=0.01,
                max_iter=500,
                random_state=42,
            ),
        ),
    }
    score_rows = []
    prediction_data: dict[str, object] = {"y_true": y_test.astype(int)}
    for name, model in models.items():
        model.fit(train_features, y_train.astype(int))
        probabilities = model.predict_proba(test_features)[:, 1]
        prediction_data[f"{name}_probability"] = probabilities
        score_rows.append(
            {
                "model": name,
                "brier_score": brier_score_loss(y_test, probabilities),
                "log_loss": log_loss(y_test, probabilities, labels=[0, 1]),
                "average_precision": (
                    average_precision_score(y_test, probabilities)
                    if y_test.nunique() == 2
                    else float("nan")
                ),
                "test_positive_rate": float(y_test.mean()),
            }
        )

    predictions = pd.DataFrame(prediction_data, index=y_test.index)
    all_cutoffs = _cutoff_values(X.index)
    test_cutoffs = _cutoff_values(X_test.index)
    train_cutoffs = _cutoff_values(X_train.index)
    return BaselineEvaluation(
        models=models,
        metrics=pd.DataFrame(score_rows).set_index("model"),
        predictions=predictions,
        feature_columns=columns,
        train_last_cutoff=train_cutoffs[-1],
        test_first_cutoff=test_cutoffs[0],
        gap_observations=max(0, all_cutoffs.index(test_cutoffs[0]) - all_cutoffs.index(train_cutoffs[-1]) - 1),
    )


def fit_deployment_model(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    model_name: str = "logistic_regression",
    feature_columns: Sequence[str] | None = None,
):
    """Fit a supported deployment classifier on all supplied training examples."""
    _validate_xy(X, y)
    columns = list(feature_columns) if feature_columns is not None else list(X.columns)
    if not columns or any(column not in X.columns for column in columns):
        raise ValueError("feature_columns must name one or more columns in X.")
    if set(pd.unique(y)) != {0, 1}:
        raise ValueError("Training data must contain both crash and non-crash labels.")
    features = X[columns].astype(float)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Selected features must be finite numeric values.")

    model = _make_deployment_estimator(model_name)
    model.fit(features, y.astype(int))
    return model, columns


def _make_deployment_estimator(model_name: str):
    if model_name == "dummy_prior":
        try:
            from sklearn.dummy import DummyClassifier
        except ImportError as exc:
            raise ImportError("Model fitting requires scikit-learn.") from exc
        return DummyClassifier(strategy="prior")
    if model_name == "logistic_regression":
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            raise ImportError("Model fitting requires scikit-learn.") from exc
        return make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
        )
    if model_name == "random_forest":
        try:
            from sklearn.ensemble import RandomForestClassifier
        except ImportError as exc:
            raise ImportError("Model fitting requires scikit-learn.") from exc
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        )
    if model_name == "gradient_boosting":
        try:
            from sklearn.ensemble import HistGradientBoostingClassifier
        except ImportError as exc:
            raise ImportError("Model fitting requires scikit-learn.") from exc
        return HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=200,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )
    if model_name == "mlp":
        try:
            from sklearn.neural_network import MLPClassifier
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            raise ImportError("Model fitting requires scikit-learn.") from exc
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                solver="lbfgs",
                alpha=0.01,
                max_iter=500,
                random_state=42,
            ),
        )
    raise ValueError(
        "model_name must be 'dummy_prior', 'logistic_regression', 'random_forest', "
        "'gradient_boosting', or 'mlp'."
    )


def save_model_artifact(model, feature_columns: Sequence[str], path: str | Path, metadata: dict | None = None) -> Path:
    """Save a fitted model and its feature schema with joblib."""
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("Saving a model requires joblib (included with scikit-learn).") from exc
    artifact_path = Path(path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": list(feature_columns),
            "metadata": metadata or {},
        },
        artifact_path,
    )
    return artifact_path


def load_model_artifact(path: str | Path) -> dict:
    """Load a locally generated CurvePredictor model artifact."""
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("Loading a model requires joblib (included with scikit-learn).") from exc
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or not {"model", "feature_columns"}.issubset(artifact):
        raise ValueError("The file is not a CurvePredictor ML model artifact.")
    return artifact


def predict_probability(model, X: pd.DataFrame, feature_columns: Sequence[str]) -> float:
    """Return the model's positive-class probability for one feature row."""
    if len(X) != 1 or any(column not in X.columns for column in feature_columns):
        raise ValueError("Prediction requires exactly one row with the saved feature columns.")
    features = X[list(feature_columns)].astype(float)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Prediction features must be finite numeric values.")
    return float(model.predict_proba(features)[0, 1])


def predict_from_artifact(path: str | Path, X: pd.DataFrame) -> float:
    """Load a saved artifact and predict using its stored feature schema."""
    artifact = load_model_artifact(path)
    return predict_probability(artifact["model"], X, artifact["feature_columns"])


def _validate_xy(X: pd.DataFrame, y: pd.Series) -> None:
    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("X must be a non-empty DataFrame.")
    if not isinstance(y, pd.Series) or y.empty or not X.index.equals(y.index):
        raise ValueError("y must be a non-empty Series aligned with X.")
    if y.isna().any() or not set(pd.unique(y)).issubset({0, 1}):
        raise ValueError("y must contain only binary labels 0 and 1, with no missing values.")


def _cutoff_values(index: pd.Index) -> list[object]:
    values = index.get_level_values("cutoff") if isinstance(index, pd.MultiIndex) else index
    unique = values.unique().sort_values()
    return list(unique)

