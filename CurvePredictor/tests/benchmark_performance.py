"""Repeatable local performance checks for the research report.

Run from the repository root with:
    .venv/Scripts/python.exe tests/benchmark_performance.py

This is a benchmark report, not a pass/fail test: record its timings together
with the machine/Python/package details printed below.
"""
from __future__ import annotations

import platform
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from econometrics.risk import analyze_econometric_risk
from machine_learning.baseline import evaluate_baselines
from machine_learning.dataset import build_parameter_grid_examples


def timed(label, function):
    started = time.perf_counter()
    result = function()
    elapsed = time.perf_counter() - started
    print(f"{label}: {elapsed:.3f} seconds")
    return result


def main():
    import arch
    import sklearn

    print(f"Python: {platform.python_version()}")
    print(f"Platform: {platform.platform()}")
    print(f"NumPy: {np.__version__} · pandas: {pd.__version__}")
    print(f"scikit-learn: {sklearn.__version__} · arch: {arch.__version__}")

    rng = np.random.default_rng(41)
    daily_returns = rng.normal(0.0002, 0.012, size=(756, 20))
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(daily_returns, axis=0)),
        columns=[f"ASSET_{index:02d}" for index in range(20)],
        index=pd.date_range("2023-01-01", periods=len(daily_returns), freq="B"),
    )

    features, labels = timed(
        "Dataset generation (20 assets, 756 observations, 9 configs, stride 5)",
        lambda: build_parameter_grid_examples(
            prices,
            window_triples=((30, 30, 30),),
            b_percents=(-10.0, -20.0, -30.0),
            target_fractions=(0.10, 0.20, 0.30),
            stride=5,
        ),
    )
    print(f"  generated {len(features):,} examples; positive labels: {int(labels.sum()):,}")
    evaluation = timed(
        "Chronological ML evaluation (dummy, logistic, forest, boosting, MLP)",
        lambda: evaluate_baselines(features, labels),
    )
    print(f"  evaluated models: {', '.join(evaluation.metrics.index)}")

    risk_prices = prices.iloc[:, :10]
    risk = timed(
        "Econometric analysis (10 assets, 756 observations, 21-step horizon)",
        lambda: analyze_econometric_risk(risk_prices, horizon=21),
    )
    print(
        f"  fitted {risk.asset_volatility.shape[0]} GARCH models; "
        f"DCC mean correlation: {risk.mean_pairwise_correlation:.3f}"
    )


if __name__ == "__main__":
    main()
