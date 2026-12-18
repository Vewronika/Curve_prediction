"""Can the algorithm add value to the meta-model? Two experiments on the research history tables.

A. Internal quantities instead of the final probability.
   The meta-model so far received logit(probability), clipped at 1e-9. Modes 1 and 2 are below that on
   about two thirds of rows, so most of their output reached the meta-model as one constant. Here the
   meta-model instead gets, per mode: log10 of the probability (to 1e-50, with the p* = 0 rows marked as
   "no information" rather than the stored log-probability 0), logit(p*), a p* = 0 flag, log(1 + I*(q))
   and log2(beta*).

B. Unfamiliar portfolio sizes. Models are trained only on the 12-industry tables (N = 4 to 12, daily and
   weekly) and tested on the 47-industry and 95-portfolio tables with N > 12 (25, 47, 50, 95), in the test
   years (2011 on). The algorithm is a formula valid for any N; the ML models have never seen such N.

C. In both experiments the meta-model is fitted twice: the small neural network used in the app, and a
   logistic regression (fewer ways to overfit).

Design as in ``machine_learning.stacking.train_models`` (walk-forward blocks with an outcome gap; the
meta-model trained on blocks 1-3 of out-of-sample predictions, scored on block 4). Test-block scores
use the seed-averaged neural meta-model (5 seeds); intervals resample whole calendar years.

Run from the CurvePredictor folder:
    .venv/Scripts/python.exe research/algorithm_value/run_experiments.py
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
from machine_learning.features import CONTEXT_COLUMNS, logit, model_features  # noqa: E402
from machine_learning.stacking import (  # noqa: E402
    ALGORITHM_MODES,
    META,
    _fit,
    _make_estimator,
    _proba,
    label,
    label_end_dates,
    load_training_table,
    score_table,
    time_blocks,
)

SMALL_TABLES = ["history_industries12_daily", "history_industries12_weekly"]
LARGE_TABLES = ["history_industries47_daily", "history_sizebm95_daily"]
FEATURE_MODELS = ["average_rate", "logistic", "random_forest", "gradient_boosting", "mlp"]
LEARNED = ["logistic", "random_forest", "gradient_boosting", "mlp"]
INTERNAL = ["probability", "log_probability", "p_star", "I_q", "beta_star"]
PLUS = ["mode1plus", "mode2plus"]


def say(message: str) -> None:
    print(message, flush=True)


# ---------------------------------------------------------------- data

def load(tables: list[str]) -> pd.DataFrame:
    frames = []
    for name in tables:
        path = Path(HISTORY_DIR) / f"{name}.csv"
        base = load_training_table(path)
        extra = pd.read_csv(path, usecols=[f"{m}_{x}" for m in ALGORITHM_MODES for x in INTERNAL[1:]])
        frames.append(pd.concat([base, extra], axis=1))
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.dropna(subset=[f"{m}_probability" for m in ALGORITHM_MODES]).reset_index(drop=True)
    frame["cutoff"] = pd.to_datetime(frame["cutoff"])
    frame["block"], starts = time_blocks(frame["cutoff"])
    frame["label_end"] = label_end_dates(frame)
    frame.attrs["starts"] = starts
    return frame


def internals(frame: pd.DataFrame, modes: list[str]) -> pd.DataFrame:
    """The algorithm's internal quantities, cleaned (see the module docstring)."""
    columns = {}
    for m in modes:
        p = frame[f"{m}_probability"].clip(0, 1).to_numpy()
        p_star = frame[f"{m}_p_star"].clip(0, 1).to_numpy()
        no_information = p_star <= 0
        stored = frame[f"{m}_log_probability"].to_numpy() / np.log(10)          # log10
        log10_p = np.where(p > 0, np.log10(np.clip(p, 1e-300, 1)), stored)        # underflow: -N*I/ln10
        log10_p = np.where(no_information, -50.0, np.clip(log10_p, -50.0, 0.0))
        columns[f"{m}_log10_probability"] = log10_p
        columns[f"{m}_logit_p_star"] = np.asarray(logit(pd.Series(np.where(no_information, 1e-6, p_star))))
        columns[f"{m}_p_star_zero"] = no_information.astype(float)
        columns[f"{m}_log_I_q"] = np.log1p(np.clip(frame[f"{m}_I_q"].to_numpy(), 0, 1e6))
        columns[f"{m}_log2_beta"] = np.log2(np.clip(frame[f"{m}_beta_star"].to_numpy(), 1e-6, None))
    return pd.DataFrame(columns, index=frame.index)


def probability_logits(frame: pd.DataFrame, modes: list[str]) -> pd.DataFrame:
    return pd.DataFrame({f"logit_{m}": logit(frame[f"{m}_probability"]) for m in modes}, index=frame.index)


# ---------------------------------------------------------------- models

def walk_forward(data: pd.DataFrame, X: np.ndarray, y: np.ndarray, trainable: np.ndarray, name: str, seed: int):
    """Out-of-sample probabilities for blocks 1-4, trained only on ``trainable`` rows of earlier periods."""
    starts = data.attrs["starts"]
    out = np.full(len(data), np.nan)
    for block in range(1, len(starts) + 1):
        train = trainable & (data["label_end"] < starts[block - 1]).to_numpy()
        test = (data["block"] == block).to_numpy()
        model = _make_estimator(name, seed)
        if hasattr(model, "n_jobs"):
            model.n_jobs = -1
        out[test] = _proba(_fit(model, X[train], y[train]), X[test])
    return out


def cluster_bootstrap(diff, clusters, draws, rng):
    keys, index = np.unique(clusters, return_inverse=True)
    sums, counts = np.bincount(index, weights=diff), np.bincount(index)
    picks = rng.integers(0, len(keys), size=(draws, len(keys)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    yearly = pd.Series(diff).groupby(clusters).mean()
    return {"brier_difference": float(diff.mean()), "ci_low": float(np.quantile(means, 0.025)),
            "ci_high": float(np.quantile(means, 0.975)), "share_of_draws_better": float((means < 0).mean()),
            "years_better": int((yearly < 0).sum()), "years": int(len(yearly))}


def run(data: pd.DataFrame, trainable: np.ndarray, tests: dict, name: str, out_root: Path, args) -> None:
    """Base models, recalibrated models and meta-model variants, trained once; scores on each test set."""
    starts = data.attrs["starts"]
    y = data["crash"].astype(int).to_numpy()
    features = model_features(data)
    context = features[CONTEXT_COLUMNS]
    X_features = features.to_numpy()

    base = pd.DataFrame(index=data.index)
    for model in FEATURE_MODELS:
        t = time.time()
        base[model] = walk_forward(data, X_features, y, trainable, model, args.seed)
        say(f"  [{name}] {label(model)} walk-forward ({time.time() - t:.0f} s)")

    algorithm_inputs = {
        "no_modes": None,
        "all_modes_probability": probability_logits(data, list(ALGORITHM_MODES)),
        "all_modes_internals": internals(data, list(ALGORITHM_MODES)),
        "plus_modes_probability": probability_logits(data, PLUS),
        "plus_modes_internals": internals(data, PLUS),
    }
    names = {
        "no_modes": "no algorithm",
        "all_modes_probability": "all 4 modes, probability (as in the app)",
        "all_modes_internals": "all 4 modes, internal quantities",
        "plus_modes_probability": "Modes 1+ and 2+, probability",
        "plus_modes_internals": "Modes 1+ and 2+, internal quantities",
    }

    final = len(starts)
    meta_train = trainable & ((data["block"] >= 1) & (data["block"] < final) & (data["label_end"] < starts[-1])).to_numpy()
    test = (data["block"] == final).to_numpy()  # predictions for every final-block row; scored per test set

    probabilities = pd.DataFrame(index=range(int(test.sum())))
    for m in ALGORITHM_MODES:
        probabilities[label(m)] = data.loc[test, f"{m}_probability"].clip(0, 1).to_numpy()
    for model in FEATURE_MODELS:
        probabilities[label(model)] = base.loc[test, model].to_numpy()
    probabilities["Average of the 4 ML models"] = base.loc[test, LEARNED].mean(axis=1).to_numpy()

    for key, algorithm in algorithm_inputs.items():
        t = time.time()
        variant_base = base[LEARNED].copy()
        if algorithm is not None:
            recal_X = np.column_stack([algorithm.to_numpy(), context.to_numpy()])
            variant_base["recalibrated"] = walk_forward(data, recal_X, y, trainable, "recalibrated", args.seed)
            probabilities[f"Recalibrated: {names[key]}"] = variant_base.loc[test, "recalibrated"].to_numpy()
        parts = [np.asarray(logit(variant_base[c].fillna(0.5))) for c in variant_base.columns]
        if algorithm is not None:
            parts.append(algorithm.to_numpy())
        X = np.column_stack(parts + [context.to_numpy()])
        runs = [_proba(_fit(_make_estimator(META, args.seed + s), X[meta_train], y[meta_train]), X[test])
                for s in range(args.meta_seeds)]
        probabilities[f"Meta (network): {names[key]}"] = np.mean(runs, axis=0)
        logistic_meta = _fit(_make_estimator("logistic", args.seed), X[meta_train], y[meta_train])
        probabilities[f"Meta (logistic): {names[key]}"] = _proba(logistic_meta, X[test])
        say(f"  [{name}] meta variant '{names[key]}': {X.shape[1]} inputs ({time.time() - t:.0f} s)")

    final_rows = data.loc[test].reset_index(drop=True)
    for test_name, mask in tests.items():
        subset = mask[test]
        report(final_rows[subset].reset_index(drop=True), probabilities[subset].reset_index(drop=True),
               names, f"{name} {test_name}", out_root / test_name, trainable.sum(), starts, args)


def report(test_rows, probabilities, names, name, out_dir, trained_rows, starts, args) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    y_test = test_rows["crash"].astype(int).to_numpy()
    rate = float(y_test.mean())
    years = test_rows["cutoff"].dt.year.to_numpy()
    scores = score_table(probabilities, pd.Series(y_test), test_rows["setup_id"])
    scores.to_csv(out_dir / "scores.csv")

    rng = np.random.default_rng(args.seed)
    error = {c: (probabilities[c].to_numpy() - y_test) ** 2 for c in probabilities.columns}
    pairs = []
    for kind in ("network", "logistic"):
        reference = f"Meta ({kind}): no algorithm"
        for key in list(names)[1:]:
            column = f"Meta ({kind}): {names[key]}"
            pairs.append({"model": column, "compared_with": reference,
                          **cluster_bootstrap(error[column] - error[reference], years, args.bootstrap, rng)})
    for key in ("all_modes_internals", "plus_modes_internals"):
        for kind in ("network", "logistic"):
            column = f"Meta ({kind}): {names[key]}"
            reference = f"Meta ({kind}): {names[key.replace('internals', 'probability')]}"
            pairs.append({"model": column, "compared_with": reference,
                          **cluster_bootstrap(error[column] - error[reference], years, args.bootstrap, rng)})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(out_dir / "paired_differences.csv", index=False)

    by_n = []
    for n in sorted(test_rows["N"].unique()):
        mask = (test_rows["N"] == n).to_numpy()
        if y_test[mask].min() == y_test[mask].max():
            continue
        row = {"N": int(n), "rows": int(mask.sum()), "crash_rate": float(y_test[mask].mean())}
        for column in probabilities.columns:
            p = probabilities[column].to_numpy()[mask]
            reference = np.mean((y_test[mask].mean() - y_test[mask]) ** 2)
            row[column] = float(1 - np.mean((p - y_test[mask]) ** 2) / reference)
        by_n.append(row)
    pd.DataFrame(by_n).to_csv(out_dir / "skill_by_n.csv", index=False)
    test_rows[["table", "interval", "cutoff", "setup_id", "N", "crash"]].join(probabilities).to_csv(
        out_dir / "test_predictions.csv.gz", index=False)

    pd.set_option("display.width", 220)
    say(f"\n[{name}] test rows {len(test_rows):,} from {starts[-1]:%Y-%m-%d}, crash rate {rate:.1%}, "
        f"N values {sorted(test_rows['N'].unique())}; trained on {trained_rows:,} rows.")
    say(scores[["mean_forecast", "brier", "skill", "auc", "auc_within_setup"]].round(4).to_string())
    say(pairs.round(5).to_string(index=False))
    say(pd.DataFrame(by_n).set_index("N")[["rows", "crash_rate", "Mode 1+", "Average of the 4 ML models",
                                          "Meta (network): no algorithm",
                                          "Meta (network): all 4 modes, internal quantities",
                                          "Meta (logistic): no algorithm",
                                          "Meta (logistic): all 4 modes, internal quantities"]].round(3).to_string())


def sample(frame: pd.DataFrame, mask: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Boolean mask keeping at most ``n`` randomly chosen rows of ``mask``."""
    chosen = np.flatnonzero(mask)
    if len(chosen) > n:
        chosen = np.random.default_rng(seed).choice(chosen, size=n, replace=False)
    out = np.zeros(len(frame), dtype=bool)
    out[chosen] = True
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", default="AB")
    parser.add_argument("--max-rows", type=int, default=150000)
    parser.add_argument("--meta-seeds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--output", default=str(Path(__file__).parent / "results"))
    args = parser.parse_args(argv)
    started = time.time()

    data = load(SMALL_TABLES + LARGE_TABLES)
    starts = data.attrs["starts"]
    say(f"{len(data):,} rows, {data['cutoff'].min():%Y-%m-%d} to {data['cutoff'].max():%Y-%m-%d}; "
        f"block starts {', '.join(f'{s:%Y-%m-%d}' for s in starts)}.")
    final = len(starts)

    if "A" in args.experiments:
        say("\nExperiment A: all tables, internal quantities vs probability.")
        keep = sample(data, np.ones(len(data), dtype=bool), args.max_rows, args.seed)
        part = data[keep].reset_index(drop=True)
        part.attrs["starts"] = starts
        everything = np.ones(len(part), dtype=bool)
        run(part, everything, {"A_internals": (part["block"] == final).to_numpy()}, "A", Path(args.output), args)

    if "B" in args.experiments:
        say("\nExperiment B: train on N <= 12 (12 industries), test on N > 12 (47 industries, 95 portfolios).")
        small = data["table"].isin(SMALL_TABLES).to_numpy()
        large_test = (~small) & (data["N"] > 12).to_numpy() & (data["block"] == final).to_numpy()
        keep = sample(data, small, args.max_rows, args.seed) | large_test
        part = data[keep].reset_index(drop=True)
        part.attrs["starts"] = starts
        trainable = part["table"].isin(SMALL_TABLES).to_numpy()
        in_test_years = (part["block"] == final).to_numpy()
        run(part, trainable, {"B_unfamiliar_sizes": (~trainable) & in_test_years,
                              "B_familiar_sizes": trainable & in_test_years}, "B", Path(args.output), args)

    say(f"\nDone in {time.time() - started:.0f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
