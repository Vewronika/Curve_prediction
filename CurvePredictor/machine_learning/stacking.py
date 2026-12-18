"""ML models and the meta-model on top of them, trained walk-forward in time.

Plain-language summary
----------------------
* **Base models** each give a crash probability for one history-table row:
  - four classic ML models learn from the market features
    (:data:`machine_learning.features.FEATURE_COLUMNS`);
  - the *recalibrated algorithm* learns how to correct the algorithm's own
    probabilities (Modes 1/2/1+/2+), which are known to be too low;
  - the *average rate* always says the training crash frequency (the
    yardstick every model must beat).
* The **meta-model** is a small neural network (MLP). Its inputs are the base
  models' probabilities, the algorithm's probabilities and a few context
  numbers (k/N, barrier size relative to volatility, ...). It learns which
  model to trust in which situation and returns one final probability.

Honest evaluation (walk-forward)
--------------------------------
The dates are split in time order into five blocks. Every model is always
trained on earlier dates and tested on later ones, never the reverse:

    block 0 (first 40% of dates)  only used for training
    blocks 1-4                    each predicted by base models trained on
                                  everything before it
    meta-model                    trained on the base models' block 1-3
                                  predictions, tested on block 4
    final scores                  block 4 (the last 15% of dates) for every model

A gap is left before each test block so that no training label (which looks
``horizon`` steps ahead) reaches into the test period. After evaluation all
models are refitted on all data for use in the app.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from machine_learning.features import (
    CONTEXT_COLUMNS,
    FEATURE_COLUMNS,
    RAW_COLUMNS,
    logit,
    model_features,
    setup_range,
)

ALGORITHM_MODES = ("mode1", "mode2", "mode1plus", "mode2plus")
BASE_MODELS = ("average_rate", "logistic", "random_forest", "gradient_boosting", "mlp", "recalibrated")
META = "meta"
LABELS = {
    "mode1": "Mode 1",
    "mode2": "Mode 2",
    "mode1plus": "Mode 1+",
    "mode2plus": "Mode 2+",
    "average_rate": "Average rate",
    "logistic": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "mlp": "Neural network (MLP)",
    "recalibrated": "Recalibrated algorithm",
    META: "Meta-model",
}
DESCRIPTIONS = {
    "mode1": "The original algorithm, one common volatility for all assets.",
    "mode2": "The original algorithm, a separate volatility per asset.",
    "mode1plus": "Mode 1 with total volatility, trend uncertainty and correlated crashes (research version).",
    "mode2plus": "Mode 2 with the same three corrections (research version).",
    "average_rate": "Always says how often the event happened in the training data. Every model should beat it.",
    "logistic": "A linear model on the market features.",
    "random_forest": "Many decision trees on the market features, averaged.",
    "gradient_boosting": "Decision trees built one after another, each correcting the last.",
    "mlp": "A neural network on the market features.",
    "recalibrated": "Learns how to correct the algorithm's own probabilities, which are usually too low.",
    META: "A small neural network that combines all models above and learns which to trust when.",
}
BLOCK_EDGES = (0.40, 0.55, 0.70, 0.85)  # share of dates before blocks 1, 2, 3, 4
KEY_COLUMNS = ["table", "dataset", "interval", "portfolio_id", "cutoff", "setup_id"]


def label(name: str) -> str:
    return LABELS.get(name, name)


# ---------------------------------------------------------------- estimators

def _make_estimator(name: str, seed: int):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "average_rate":
        return DummyClassifier(strategy="prior")
    if name in ("logistic", "recalibrated"):
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=150, min_samples_leaf=40, max_features=0.5, n_jobs=2, random_state=seed
        )
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=60,
            l2_regularization=1.0, random_state=seed,
        )
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, max_iter=200,
            early_stopping=True, n_iter_no_change=10, random_state=seed,
        ))
    if name == META:
        return make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(16, 8), alpha=1e-2, learning_rate_init=1e-3, max_iter=300,
            early_stopping=True, n_iter_no_change=15, random_state=seed,
        ))
    raise ValueError(f"Unknown model: {name}")


def _fit(estimator, X: np.ndarray, y: np.ndarray):
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        estimator.fit(X, y)
    return estimator


def _proba(estimator, X: np.ndarray) -> np.ndarray:
    return estimator.predict_proba(X)[:, 1]


# ---------------------------------------------------------------- inputs

@dataclass
class Inputs:
    features: pd.DataFrame        # market features
    algorithm: pd.DataFrame       # logits of the algorithm modes + context
    context: pd.DataFrame


def build_inputs(frame: pd.DataFrame, modes: Sequence[str]) -> Inputs:
    features = model_features(frame)
    context = features[CONTEXT_COLUMNS]
    algorithm = pd.DataFrame(
        {f"logit_{m}": logit(frame[f"{m}_probability"]) for m in modes}, index=frame.index
    )
    return Inputs(features, pd.concat([algorithm, context], axis=1), context)


def _base_input(name: str, inputs: Inputs) -> np.ndarray:
    if name == "recalibrated":
        return inputs.algorithm.to_numpy()
    return inputs.features.to_numpy()


def _meta_input(base_probabilities: pd.DataFrame, inputs: Inputs) -> np.ndarray:
    learned = [c for c in BASE_MODELS if c != "average_rate"]
    model_logits = np.column_stack([logit(base_probabilities[c]) for c in learned])
    return np.column_stack([model_logits, inputs.algorithm.to_numpy()])


# ---------------------------------------------------------------- scoring

def score_table(probabilities: pd.DataFrame, outcomes: pd.Series, setup_ids: pd.Series | None = None) -> pd.DataFrame:
    """Brier score, skill, AUC (pooled and within setups) for each probability column."""
    y = outcomes.to_numpy(dtype=float)
    rate = float(y.mean())
    brier_reference = float(np.mean((rate - y) ** 2))
    rows = []
    for column in probabilities.columns:
        p = np.clip(probabilities[column].to_numpy(dtype=float), 0.0, 1.0)
        brier = float(np.mean((p - y) ** 2))
        rows.append({
            "model": column,
            "mean_forecast": float(p.mean()),
            "crash_rate": rate,
            "brier": brier,
            "skill": 1.0 - brier / brier_reference if brier_reference > 0 else float("nan"),
            "auc": _auc(p, y),
            "auc_within_setup": _auc_within(p, y, setup_ids) if setup_ids is not None else float("nan"),
            "log_loss": float(-np.mean(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))),
        })
    return pd.DataFrame(rows).set_index("model")


def _auc(p: np.ndarray, y: np.ndarray) -> float:
    positives = y.astype(bool)
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(p)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _auc_within(p: np.ndarray, y: np.ndarray, groups: pd.Series) -> float:
    """Average AUC inside each setup: does the model know *when* risk is high?"""
    values, weights = [], []
    for _, index in pd.Series(range(len(p))).groupby(groups.to_numpy()).groups.items():
        index = np.asarray(list(index))
        auc = _auc(p[index], y[index])
        if not math.isnan(auc):
            values.append(auc)
            weights.append(len(index))
    return float(np.average(values, weights=weights)) if values else float("nan")


# ---------------------------------------------------------------- model selector

SIZE_BUCKETS = [(0, 10, "N up to 10"), (11, 30, "N 11 to 30"), (31, 10**9, "N over 30")]


def _size_bucket(n: pd.Series) -> pd.Series:
    out = pd.Series("", index=n.index, dtype=object)
    for low, high, name in SIZE_BUCKETS:
        out[(n >= low) & (n <= high)] = name
    return out


def _severity_bucket(barrier_z: pd.Series, thresholds: Sequence[float]) -> pd.Series:
    names = np.array(["deep barrier", "medium barrier", "shallow barrier"])
    return pd.Series(names[np.searchsorted(np.asarray(thresholds), barrier_z.to_numpy())], index=barrier_z.index)


def selector_table(probabilities: pd.DataFrame, outcomes: pd.Series, n: pd.Series, barrier_z: pd.Series,
                   thresholds: Sequence[float], minimum_rows: int = 150) -> pd.DataFrame:
    """Best model (lowest Brier on the test block) for each kind of setup."""
    groups = pd.DataFrame({"size": _size_bucket(n), "barrier": _severity_bucket(barrier_z, thresholds)})
    rows = []
    for (size, severity), index in groups.groupby(["size", "barrier"]).groups.items():
        if len(index) < minimum_rows:
            continue
        y = outcomes.loc[index].to_numpy(dtype=float)
        briers = {c: float(np.mean((probabilities.loc[index, c].to_numpy() - y) ** 2)) for c in probabilities.columns}
        best = min(briers, key=briers.get)
        rows.append({"size": size, "barrier": severity, "rows": len(index), "crash_rate": float(y.mean()),
                     "best_model": best, "best_brier": briers[best], "meta_brier": briers.get(META, float("nan"))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- training

@dataclass
class TrainedModels:
    """Everything the app needs: fitted models, scores and the model selector."""

    modes: list[str]
    base_models: dict
    meta_model: object
    scores: pd.DataFrame
    selector: pd.DataFrame
    severity_thresholds: list[float]
    trained_range: dict
    metadata: dict = field(default_factory=dict)
    holdout_predictions: pd.DataFrame | None = None  # block-4 predictions for every table row (for the Backtest)


def time_blocks(cutoffs: pd.Series, edges: Sequence[float] = BLOCK_EDGES) -> tuple[pd.Series, list[pd.Timestamp]]:
    """Block number (0-4) for each row, and the first date of blocks 1-4."""
    dates = np.sort(cutoffs.unique())
    starts = [pd.Timestamp(dates[min(int(len(dates) * e), len(dates) - 1)]) for e in edges]
    blocks = np.searchsorted(np.asarray(starts, dtype="datetime64[ns]"), cutoffs.to_numpy(dtype="datetime64[ns]"), side="right")
    return pd.Series(blocks, index=cutoffs.index), starts


def label_end_dates(frame: pd.DataFrame) -> pd.Series:
    """Last calendar day each row's label can look at (trading steps → calendar days, with margin)."""
    step_days = frame["step_days"].astype(float) if "step_days" in frame else 1.0
    days = np.ceil(frame["horizon"].astype(float) * step_days * 7.0 / 5.0) + 3
    return frame["cutoff"] + pd.to_timedelta(days, unit="D")


def usable_modes(frame: pd.DataFrame, modes: Sequence[str] | None = None) -> list[str]:
    candidates = modes or ALGORITHM_MODES
    return [m for m in candidates if f"{m}_probability" in frame.columns and frame[f"{m}_probability"].notna().mean() > 0.99]


def train_models(
    frame: pd.DataFrame,
    *,
    modes: Sequence[str] | None = None,
    max_rows: int | None = 60000,
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
) -> TrainedModels:
    """Walk-forward evaluation of every model, then a refit on all data."""
    say = progress or (lambda message: None)
    missing = [c for c in RAW_COLUMNS + ["cutoff", "crash"] if c not in frame.columns]
    if missing:
        raise ValueError(f"Training table is missing columns: {missing}")
    modes = usable_modes(frame, modes)
    if not modes:
        raise ValueError("The training table has no algorithm probabilities (mode1_probability, ...).")
    full = frame.dropna(subset=[f"{m}_probability" for m in modes]).reset_index(drop=True)
    full["cutoff"] = pd.to_datetime(full["cutoff"])
    blocks_all, starts = time_blocks(full["cutoff"])
    full["block"] = blocks_all
    full["label_end"] = label_end_dates(full)

    data = full
    if max_rows and len(full) > max_rows:
        data = full.sample(n=max_rows, random_state=seed).sort_values("cutoff").reset_index(drop=True)
    y = data["crash"].astype(int).to_numpy()
    if len(set(y)) < 2:
        raise ValueError("The training rows need both crash and non-crash outcomes.")
    inputs = build_inputs(data, modes)
    say(f"{len(data):,} training rows from {data['cutoff'].min():%Y-%m-%d} to {data['cutoff'].max():%Y-%m-%d}; "
        f"algorithm modes: {', '.join(label(m) for m in modes)}.")

    # 1. Base models, walk-forward: each block predicted by models trained on earlier dates.
    out_of_fold = pd.DataFrame(np.nan, index=data.index, columns=list(BASE_MODELS))
    last_fold_models: dict = {}
    for block in range(1, len(starts) + 1):
        train = (data["label_end"] < starts[block - 1]).to_numpy()
        test = (data["block"] == block).to_numpy()
        if not test.any():
            continue
        if len(set(y[train])) < 2:
            raise ValueError("An early training period has only one kind of outcome; add more history.")
        say(f"Walk-forward block {block} of {len(starts)}: training on {train.sum():,} rows before "
            f"{starts[block - 1]:%Y-%m-%d}, testing on {test.sum():,} rows.")
        for name in BASE_MODELS:
            X = _base_input(name, inputs)
            model = _fit(_make_estimator(name, seed), X[train], y[train])
            out_of_fold.loc[test, name] = _proba(model, X[test])
            if block == len(starts):
                last_fold_models[name] = model

    # 2. Meta-model: trained on blocks 1-3 of the base predictions, tested on block 4.
    final_block = len(starts)
    meta_train = ((data["block"] >= 1) & (data["block"] < final_block) & (data["label_end"] < starts[-1])).to_numpy()
    meta_test = (data["block"] == final_block).to_numpy()
    meta_X = _meta_input(out_of_fold.fillna(0.5), inputs)
    say(f"Meta-model: training on {meta_train.sum():,} out-of-sample predictions, testing on {meta_test.sum():,}.")
    holdout_meta = _fit(_make_estimator(META, seed), meta_X[meta_train], y[meta_train])

    # 3. Scores on the final block: algorithm modes, base models and the meta-model.
    test_probabilities = pd.DataFrame(index=data.index[meta_test])
    for m in modes:
        test_probabilities[m] = data.loc[meta_test, f"{m}_probability"].clip(0, 1).to_numpy()
    for name in BASE_MODELS:
        test_probabilities[name] = out_of_fold.loc[meta_test, name].to_numpy()
    test_probabilities[META] = _proba(holdout_meta, meta_X[meta_test])
    outcomes = pd.Series(y[meta_test], index=test_probabilities.index)
    setup_ids = data.loc[meta_test, "setup_id"] if "setup_id" in data else None
    scores = score_table(test_probabilities, outcomes, setup_ids)
    thresholds = list(np.quantile(inputs.context["barrier_z"], [1 / 3, 2 / 3]))
    selector = selector_table(test_probabilities, outcomes, data.loc[meta_test, "N"],
                              inputs.context.loc[meta_test, "barrier_z"], thresholds)

    # 4. Predictions for every row of the test block (not only the sampled ones), for the Backtest.
    holdout = _holdout_predictions(full, modes, starts, last_fold_models, holdout_meta)

    # 5. Refit everything on all data for use in the app.
    say("Refitting all models on all rows for use in the app...")
    base_models = {name: _fit(_make_estimator(name, seed), _base_input(name, inputs), y) for name in BASE_MODELS}
    meta_rows = (data["block"] >= 1).to_numpy()
    meta_model = _fit(_make_estimator(META, seed), meta_X[meta_rows], y[meta_rows])

    metadata = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "training_rows": int(len(data)),
        "available_rows": int(len(full)),
        "first_date": f"{data['cutoff'].min():%Y-%m-%d}",
        "last_date": f"{data['cutoff'].max():%Y-%m-%d}",
        "test_first_date": f"{starts[-1]:%Y-%m-%d}",
        "test_rows": int(meta_test.sum()),
        "crash_rate": float(y.mean()),
        "tables": sorted(map(str, data["table"].unique())) if "table" in data else [],
        "datasets": sorted(map(str, data["dataset"].unique())) if "dataset" in data else [],
        "block_starts": [f"{s:%Y-%m-%d}" for s in starts],
        "feature_columns": list(FEATURE_COLUMNS),
        "seed": seed,
    }
    say("Done.")
    return TrainedModels(
        modes=list(modes), base_models=base_models, meta_model=meta_model, scores=scores,
        selector=selector, severity_thresholds=thresholds, trained_range=setup_range(data),
        metadata=metadata, holdout_predictions=holdout,
    )


def _holdout_predictions(full, modes, starts, fold_models, holdout_meta) -> pd.DataFrame | None:
    rows = full[full["block"] == len(starts)]
    if rows.empty or not fold_models:
        return None
    inputs = build_inputs(rows, modes)
    base = pd.DataFrame({name: _proba(fold_models[name], _base_input(name, inputs)) for name in BASE_MODELS}, index=rows.index)
    keys = [c for c in KEY_COLUMNS if c in rows.columns]
    out = rows[keys].copy()
    for name in BASE_MODELS:
        out[f"{name}_probability"] = base[name].to_numpy()
    out[f"{META}_probability"] = _proba(holdout_meta, _meta_input(base, inputs))
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- training data

def load_training_table(path: str | Path) -> pd.DataFrame:
    """Read the columns of a history table that training needs."""
    path = Path(path)
    header = pd.read_csv(path, nrows=0).columns
    wanted = set(RAW_COLUMNS) | {"cutoff", "crash", "step_days", "interval", "dataset", "portfolio_id", "setup_id"}
    wanted |= {f"{m}_probability" for m in ALGORITHM_MODES}
    frame = pd.read_csv(path, usecols=[c for c in header if c in wanted], parse_dates=["cutoff"])
    if "interval" not in frame:
        frame["interval"] = "1d"
    if "step_days" not in frame:
        frame["step_days"] = 1.0
    if "portfolio_id" not in frame:
        frame["portfolio_id"] = "all"
    frame.insert(0, "table", path.stem)
    return frame


def load_training_tables(paths: Sequence[str | Path]) -> pd.DataFrame:
    """Several history tables as one frame, keeping only algorithm modes all of them have."""
    frames = [load_training_table(p) for p in paths]
    if not frames:
        raise ValueError("Choose at least one history table.")
    common = set.intersection(*[set(usable_modes(f)) for f in frames])
    drop = [f"{m}_probability" for m in ALGORITHM_MODES if m not in common]
    return pd.concat([f.drop(columns=[c for c in drop if c in f.columns]) for f in frames], ignore_index=True)


# ---------------------------------------------------------------- prediction

def predict_frame(trained: TrainedModels, frame: pd.DataFrame) -> pd.DataFrame:
    """Probabilities of every base model and the meta-model for table-style rows.

    ``frame`` needs the raw feature columns and the algorithm probability
    columns of ``trained.modes``.
    """
    missing = [f"{m}_probability" for m in trained.modes if f"{m}_probability" not in frame.columns]
    if missing:
        raise ValueError(f"Algorithm probabilities needed by the models are missing: {missing}")
    from contextlib import nullcontext

    from threadpoolctl import threadpool_limits

    inputs = build_inputs(frame, trained.modes)
    # For a few rows, starting parallel threads for every boosting tree costs far more than the work.
    with threadpool_limits(1) if len(frame) < 2000 else nullcontext():
        base = pd.DataFrame(
            {name: _proba(trained.base_models[name], _base_input(name, inputs)) for name in BASE_MODELS},
            index=frame.index,
        )
        base[META] = _proba(trained.meta_model, _meta_input(base, inputs))
    return base


def recommend(trained: TrainedModels, n_assets: int, barrier_z: float) -> dict | None:
    """The model that did best on the test years for similar setups (or None)."""
    if trained.selector is None or trained.selector.empty:
        return None
    size = _size_bucket(pd.Series([n_assets])).iloc[0]
    severity = _severity_bucket(pd.Series([barrier_z]), trained.severity_thresholds).iloc[0]
    match = trained.selector[(trained.selector["size"] == size) & (trained.selector["barrier"] == severity)]
    if match.empty:
        return None
    return match.iloc[0].to_dict()


# ---------------------------------------------------------------- saving

def save_models(trained: TrainedModels, path: str | Path) -> Path:
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    holdout = trained.holdout_predictions
    trained.holdout_predictions = None
    try:
        joblib.dump(trained, path, compress=3)
    finally:
        trained.holdout_predictions = holdout
    if holdout is not None:
        holdout.to_csv(holdout_path(path), index=False)
    return path


def load_models(path: str | Path) -> TrainedModels:
    import joblib

    trained = joblib.load(path)
    if not isinstance(trained, TrainedModels):
        raise ValueError("The file is not a CurvePredictor model file.")
    _single_process(trained)
    return trained


def _single_process(trained: TrainedModels) -> None:
    """Predict in one process: starting worker processes costs seconds on Windows, far more than the work."""
    for model in [*trained.base_models.values(), trained.meta_model]:
        steps = getattr(model, "steps", None)
        for estimator in [s for _, s in steps] if steps else [model]:
            if hasattr(estimator, "n_jobs"):
                estimator.n_jobs = 1


def holdout_path(model_path: str | Path) -> Path:
    model_path = Path(model_path)
    return model_path.with_name(model_path.stem + "_holdout.csv.gz")


def load_holdout(model_path: str | Path) -> pd.DataFrame | None:
    path = holdout_path(model_path)
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["cutoff"])


__all__ = [
    "ALGORITHM_MODES", "BASE_MODELS", "DESCRIPTIONS", "LABELS", "META", "TrainedModels",
    "build_inputs", "holdout_path", "label", "load_holdout", "load_models", "load_training_table",
    "load_training_tables", "predict_frame",
    "recommend", "save_models", "score_table", "selector_table", "time_blocks", "train_models",
    "usable_modes",
]
