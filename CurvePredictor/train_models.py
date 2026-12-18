"""Train the ML models and the meta-model on the research history tables.

Examples (from the CurvePredictor folder):
    python train_models.py                       # all history tables, 60,000 sampled rows
    python train_models.py --tables history_industries12_daily history_sizebm95_daily
    python train_models.py --max-rows 0          # use every row (slow)

The trained models are saved to artifacts/ml/ and used by the Model comparison,
Predictor Engine and Backtest pages. Training takes a few minutes.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from config import HISTORY_DIR, TRAINED_MODELS_PATH


def available_tables(directory: str | Path = HISTORY_DIR) -> list[Path]:
    """History tables with a metadata file; trial tables are left out."""
    return [
        path for path in sorted(Path(directory).glob("*.csv"))
        if path.with_suffix(".json").exists() and not path.stem.startswith("trial")
    ]


def main(argv=None) -> int:
    from machine_learning.stacking import label, load_training_tables, save_models, train_models

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", nargs="*", help="Table names in artifacts/history (default: all)")
    parser.add_argument("--max-rows", type=int, default=60000, help="Rows sampled for training; 0 = all (default 60000)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=TRAINED_MODELS_PATH)
    args = parser.parse_args(argv)

    tables = available_tables()
    if args.tables:
        chosen = {Path(name).stem for name in args.tables}
        tables = [t for t in tables if t.stem in chosen]
        unknown = chosen - {t.stem for t in tables}
        if unknown:
            print(f"Unknown tables: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
    if not tables:
        print("No history tables found in artifacts/history. Build them first (run_overnight_builds.ps1).", file=sys.stderr)
        return 2

    started = time.perf_counter()
    print("Tables: " + ", ".join(t.stem for t in tables))
    frame = load_training_tables(tables)
    trained = train_models(frame, max_rows=args.max_rows or None, seed=args.seed, progress=print)
    path = save_models(trained, args.output)

    scores = trained.scores.copy()
    scores.index = [label(i) for i in scores.index]
    print("\nScores on the last 15% of dates (never seen in training):")
    print(scores[["mean_forecast", "crash_rate", "brier", "skill", "auc", "auc_within_setup"]].round(4).to_string())
    if not trained.selector.empty:
        print("\nBest model by kind of setup:")
        print(trained.selector.assign(best_model=trained.selector["best_model"].map(label)).round(4).to_string(index=False))
    print(f"\nSaved to {path} ({time.perf_counter() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
