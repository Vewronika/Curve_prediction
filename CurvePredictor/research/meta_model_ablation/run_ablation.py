"""Does the meta-model need the algorithm? An ablation over the algorithm modes it is given.

Same walk-forward design as ``machine_learning.stacking.train_models``:
dates split into 5 time blocks; each block 1-4 is predicted by base models trained only on rows whose
outcome window ended before the block starts; the meta-model is trained on blocks 1-3 of those
out-of-sample predictions and scored on block 4 (the last 15% of dates), which nothing was trained on.

The four plain ML models (logistic regression, random forest, gradient boosting, MLP) see only the
market features, so they are trained once and shared by every variant. What changes per variant is

* the "recalibrated algorithm" model (logistic regression on the algorithm logits + context), which
  exists only when at least one mode is given, and
* the meta-model's inputs: the ML models' logits, plus the recalibrated model and the given modes' logits.

One extra variant ("also inside the ML models") retrains the four ML models with the four modes' logits
added to their features, to see whether the algorithm is more useful inside the models than on top.

So the difference between variants is exactly the information the algorithm modes add.
The meta-model is a small neural network, so it is fitted with several seeds; the scores use the
seed-averaged probability, and the seed spread is reported separately.

Run from the CurvePredictor folder:
    .venv/Scripts/python.exe research/meta_model_ablation/run_ablation.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import HISTORY_DIR  # noqa: E402
from machine_learning.features import logit  # noqa: E402
from machine_learning.stacking import (  # noqa: E402
    ALGORITHM_MODES,
    META,
    _fit,
    _make_estimator,
    _proba,
    _severity_bucket,
    _size_bucket,
    build_inputs,
    label,
    label_end_dates,
    load_training_tables,
    score_table,
    time_blocks,
)

DEFAULT_TABLES = ["history_industries12_daily", "history_industries12_weekly",
                  "history_industries47_daily", "history_sizebm95_daily"]
FEATURE_MODELS = ["average_rate", "logistic", "random_forest", "gradient_boosting", "mlp"]
LEARNED = ["logistic", "random_forest", "gradient_boosting", "mlp"]
VARIANTS = {
    "no_modes": [],
    "mode1": ["mode1"],
    "mode2": ["mode2"],
    "mode1plus": ["mode1plus"],
    "mode2plus": ["mode2plus"],
    "modes_1_2": ["mode1", "mode2"],
    "modes_1plus_2plus": ["mode1plus", "mode2plus"],
    "all_modes": list(ALGORITHM_MODES),
    "all_modes_in_base": list(ALGORITHM_MODES),
}
VARIANT_LABELS = {
    "no_modes": "No algorithm modes",
    "mode1": "Mode 1 only",
    "mode2": "Mode 2 only",
    "mode1plus": "Mode 1+ only",
    "mode2plus": "Mode 2+ only",
    "modes_1_2": "Modes 1 and 2",
    "modes_1plus_2plus": "Modes 1+ and 2+",
    "all_modes": "All four modes",
    "all_modes_in_base": "All four modes, also inside the ML models",
}


def say(message: str) -> None:
    print(message, flush=True)


def prepare(tables: list[str], max_rows: int, seed: int) -> pd.DataFrame:
    frame = load_training_tables([Path(HISTORY_DIR) / f"{t}.csv" for t in tables])
    needed = [f"{m}_probability" for m in ALGORITHM_MODES]
    missing = [c for c in needed if c not in frame]
    if missing:
        raise SystemExit(f"These tables do not all have the four modes: {missing}")
    full = frame.dropna(subset=needed).reset_index(drop=True)
    full["cutoff"] = pd.to_datetime(full["cutoff"])
    full["block"], starts = time_blocks(full["cutoff"])
    full["label_end"] = label_end_dates(full)
    full.attrs["starts"] = starts
    data = full
    if max_rows and len(full) > max_rows:
        data = full.sample(n=max_rows, random_state=seed).sort_values("cutoff").reset_index(drop=True)
    data.attrs["starts"] = starts
    data.attrs["available"] = len(full)
    return data


def walk_forward(data: pd.DataFrame, X: np.ndarray, y: np.ndarray, name: str, seed: int) -> np.ndarray:
    """Out-of-sample probabilities for blocks 1-4 (NaN in block 0)."""
    starts = data.attrs["starts"]
    out = np.full(len(data), np.nan)
    for block in range(1, len(starts) + 1):
        train = (data["label_end"] < starts[block - 1]).to_numpy()
        test = (data["block"] == block).to_numpy()
        model = _make_estimator(name, seed)
        if hasattr(model, "n_jobs"):
            model.n_jobs = -1
        out[test] = _proba(_fit(model, X[train], y[train]), X[test])
    return out


def meta_inputs(base: pd.DataFrame, algorithm: pd.DataFrame, use_recalibrated: bool) -> np.ndarray:
    columns = LEARNED + (["recalibrated"] if use_recalibrated else [])
    return np.column_stack([logit(base[c].fillna(0.5)) for c in columns] + [algorithm.to_numpy()])


def meta_input_names(modes: list[str], context_columns: list[str]) -> list[str]:
    names = [label(c) for c in LEARNED] + (["Recalibrated algorithm"] if modes else [])
    return names + [label(m) for m in modes] + [f"context: {c}" for c in context_columns]


def cluster_bootstrap(diff: np.ndarray, clusters: np.ndarray, draws: int, rng: np.random.Generator) -> tuple:
    """Mean of ``diff`` and a 95% interval, resampling whole clusters (calendar years)."""
    keys, index = np.unique(clusters, return_inverse=True)
    sums = np.bincount(index, weights=diff)
    counts = np.bincount(index)
    picks = rng.integers(0, len(keys), size=(draws, len(keys)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float((means < 0).mean())


def brier_skill(p: np.ndarray, y: np.ndarray, rate: float) -> float:
    reference = np.mean((rate - y) ** 2)
    return float(1 - np.mean((p - y) ** 2) / reference) if reference > 0 else float("nan")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", nargs="*", default=DEFAULT_TABLES)
    parser.add_argument("--max-rows", type=int, default=150000)
    parser.add_argument("--meta-seeds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--output", default=str(Path(__file__).parent / "results"))
    args = parser.parse_args(argv)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    data = prepare(args.tables, args.max_rows, args.seed)
    starts = data.attrs["starts"]
    y = data["crash"].astype(int).to_numpy()
    say(f"{len(data):,} rows (of {data.attrs['available']:,}) from {len(args.tables)} tables, "
        f"{data['cutoff'].min():%Y-%m-%d} to {data['cutoff'].max():%Y-%m-%d}. "
        f"Block starts: {', '.join(f'{s:%Y-%m-%d}' for s in starts)}.")

    all_inputs = build_inputs(data, list(ALGORITHM_MODES))
    context_columns = list(all_inputs.context.columns)
    features = all_inputs.features.to_numpy()

    # 1. Feature-only base models: identical for every variant.
    base = pd.DataFrame(index=data.index)
    for name in FEATURE_MODELS:
        t = time.time()
        base[name] = walk_forward(data, features, y, name, args.seed)
        say(f"  {label(name)}: walk-forward done ({time.time() - t:.0f} s)")

    final = len(starts)
    meta_train = ((data["block"] >= 1) & (data["block"] < final) & (data["label_end"] < starts[-1])).to_numpy()
    test = (data["block"] == final).to_numpy()
    y_test = y[test]
    rate = float(y_test.mean())
    test_rows = data.loc[test].reset_index(drop=True)
    years = test_rows["cutoff"].dt.year.to_numpy()

    probabilities = pd.DataFrame(index=range(int(test.sum())))
    for m in ALGORITHM_MODES:
        probabilities[label(m)] = data.loc[test, f"{m}_probability"].clip(0, 1).to_numpy()
    for name in FEATURE_MODELS:
        probabilities[label(name)] = base.loc[test, name].to_numpy()
    probabilities["Average of the 4 ML models"] = base.loc[test, LEARNED].mean(axis=1).to_numpy()

    # 2. Per variant: recalibrated model (if any mode) and the meta-model with several seeds.
    seed_rows, meta_models = [], {}
    for key, modes in VARIANTS.items():
        t = time.time()
        inputs = build_inputs(data, modes)
        variant_base = base.copy()
        if key.endswith("_in_base"):  # the ML models also see the algorithm logits
            with_modes = np.column_stack([features, inputs.algorithm[[f"logit_{m}" for m in modes]].to_numpy()])
            for name in LEARNED:
                variant_base[name] = walk_forward(data, with_modes, y, name, args.seed)
                probabilities[f"{label(name)} (with modes)"] = variant_base.loc[test, name].to_numpy()
        if modes:
            variant_base["recalibrated"] = walk_forward(data, inputs.algorithm.to_numpy(), y, "recalibrated", args.seed)
            probabilities[f"Recalibrated ({VARIANT_LABELS[key]})"] = variant_base.loc[test, "recalibrated"].to_numpy()
        X = meta_inputs(variant_base, inputs.algorithm, bool(modes))
        runs = []
        for s in range(args.meta_seeds):
            model = _fit(_make_estimator(META, args.seed + s), X[meta_train], y[meta_train])
            p = _proba(model, X[test])
            runs.append(p)
            seed_rows.append({"variant": VARIANT_LABELS[key], "seed": s,
                              "brier": float(np.mean((p - y_test) ** 2)), "skill": brier_skill(p, y_test, rate)})
            if s == 0:
                meta_models[key] = (model, X[test], meta_input_names(modes, context_columns))
        probabilities[f"Meta: {VARIANT_LABELS[key]}"] = np.mean(runs, axis=0)
        say(f"  Variant '{VARIANT_LABELS[key]}': {X.shape[1]} meta inputs ({time.time() - t:.0f} s)")

    # 3. Scores on the test block.
    scores = score_table(probabilities, pd.Series(y_test), test_rows["setup_id"])
    scores.to_csv(out_dir / "scores.csv")
    seeds = pd.DataFrame(seed_rows)
    seed_summary = seeds.groupby("variant", sort=False).agg(
        brier_mean=("brier", "mean"), brier_sd=("brier", "std"), skill_mean=("skill", "mean"),
        skill_min=("skill", "min"), skill_max=("skill", "max"))
    seed_summary.to_csv(out_dir / "meta_seed_spread.csv")

    # 4. Paired comparisons, bootstrapping whole calendar years of the test block.
    rng = np.random.default_rng(args.seed)
    error = {c: (probabilities[c].to_numpy() - y_test) ** 2 for c in probabilities.columns}
    pairs = []
    references = ["Meta: No algorithm modes", "Meta: All four modes", "Average of the 4 ML models"]
    for reference in references:
        for column in [c for c in probabilities.columns if c.startswith("Meta:") or c == "Average of the 4 ML models"]:
            if column == reference:
                continue
            mean, low, high, share = cluster_bootstrap(error[column] - error[reference], years, args.bootstrap, rng)
            yearly = pd.Series(error[column] - error[reference]).groupby(years).mean()
            pairs.append({"model": column, "compared_with": reference, "brier_difference": mean,
                          "ci_low": low, "ci_high": high, "share_of_draws_better": share,
                          "years_better": int((yearly < 0).sum()), "years": int(len(yearly))})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(out_dir / "paired_differences.csv", index=False)

    # 5. Where do the algorithm modes help? Skill by group, test block.
    thresholds = list(np.quantile(all_inputs.context["barrier_z"], [1 / 3, 2 / 3]))
    groups = {
        "interval": test_rows["interval"].to_numpy(),
        "table": test_rows["table"].to_numpy(),
        "size": _size_bucket(test_rows["N"]).to_numpy(),
        "barrier": _severity_bucket(all_inputs.context.loc[test, "barrier_z"].reset_index(drop=True), thresholds).to_numpy(),
        "year": years,
    }
    compared = ["Mode 1", "Mode 1+", "Average of the 4 ML models", "Meta: No algorithm modes",
                "Meta: Mode 1 only", "Meta: Mode 2 only", "Meta: Mode 1+ only", "Meta: Mode 2+ only",
                "Meta: Modes 1 and 2", "Meta: Modes 1+ and 2+", "Meta: All four modes"]
    breakdown = []
    for group, values in groups.items():
        for value in pd.unique(values):
            mask = values == value
            if mask.sum() < 200 or y_test[mask].min() == y_test[mask].max():
                continue
            row = {"group": group, "value": value, "rows": int(mask.sum()), "crash_rate": float(y_test[mask].mean())}
            for column in compared:
                row[column] = brier_skill(probabilities[column].to_numpy()[mask], y_test[mask], float(y_test[mask].mean()))
            breakdown.append(row)
    pd.DataFrame(breakdown).to_csv(out_dir / "skill_by_group.csv", index=False)

    # 6. How the full meta-model uses its inputs: permutation importance on the test block.
    model, X_test, names = meta_models["all_modes"]
    base_brier = float(np.mean((_proba(model, X_test) - y_test) ** 2))
    importance = []
    groups_of_columns = {n: [i] for i, n in enumerate(names) if not n.startswith("context:")}
    groups_of_columns["Context (N, q, horizon, barrier, correlation)"] = [i for i, n in enumerate(names) if n.startswith("context:")]
    groups_of_columns["All four algorithm modes together"] = [names.index(label(m)) for m in ALGORITHM_MODES]
    groups_of_columns["All ML models together"] = [names.index(label(c)) for c in LEARNED]
    for name, columns in groups_of_columns.items():
        increases = []
        for _ in range(5):
            shuffled = X_test.copy()
            order = rng.permutation(len(shuffled))
            shuffled[:, columns] = shuffled[order][:, columns]
            increases.append(float(np.mean((_proba(model, shuffled) - y_test) ** 2)) - base_brier)
        importance.append({"input": name, "brier_increase": float(np.mean(increases)),
                           "relative": float(np.mean(increases)) / base_brier})
    pd.DataFrame(importance).sort_values("brier_increase", ascending=False).to_csv(out_dir / "meta_importance.csv", index=False)

    # 7. Calibration of the meta-model (all modes) and of Mode 1.
    calibration = []
    for column in ["Meta: All four modes", "Meta: No algorithm modes", "Mode 1", "Mode 1+"]:
        p = probabilities[column].to_numpy()
        bins = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
        for b in range(10):
            mask = (bins == b).to_numpy()
            calibration.append({"model": column, "group": b + 1, "mean_forecast": float(p[mask].mean()),
                                "real_frequency": float(y_test[mask].mean()), "rows": int(mask.sum())})
    pd.DataFrame(calibration).to_csv(out_dir / "calibration.csv", index=False)

    test_rows[["table", "interval", "cutoff", "setup_id", "N", "crash"]].join(probabilities).to_csv(
        out_dir / "test_predictions.csv.gz", index=False)

    pd.set_option("display.width", 200)
    say(f"\nTest block: {test.sum():,} rows from {starts[-1]:%Y-%m-%d}, crash rate {rate:.1%}.")
    say("\nScores on the test block:")
    say(scores[["mean_forecast", "brier", "skill", "auc", "auc_within_setup"]].round(4).to_string())
    say("\nMeta-model seed spread:")
    say(seed_summary.round(4).to_string())
    say("\nPaired Brier differences (negative = better than the reference; 95% interval over calendar years):")
    say(pairs.round(5).to_string(index=False))
    say("\nWhat the full meta-model relies on (Brier increase when the input is shuffled):")
    say(pd.DataFrame(importance).sort_values("brier_increase", ascending=False).round(5).to_string(index=False))
    say(f"\nResults in {out_dir} ({time.time() - started:.0f} s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
