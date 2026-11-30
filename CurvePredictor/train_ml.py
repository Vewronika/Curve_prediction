"""Train and chronologically evaluate the first CurvePredictor ML baselines.

Example (from the project root):
    python train_ml.py --universe "Nasdaq 100" --years 10
"""
from __future__ import annotations

import argparse
from datetime import date
import math


def load_universe_prices(
    universe_name: str,
    *,
    years: int = 10,
    end_date: date | None = None,
    minimum_coverage: float = 0.80,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Fetch a current app universe and align its historical daily prices.

    No prices are filled. Rows with any missing asset price are removed so each
    training example uses the same portfolio membership and timestamps.
    """
    import pandas as pd

    from data_acess.db_utils import fetch_all_dataset_names, fetch_companies_by_dataset
    from data_acess.provider import fetch_stock_data

    if isinstance(years, bool) or not isinstance(years, int) or years < 1:
        raise ValueError("years must be a whole number of at least 1.")
    if not 0 < minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be between 0 and 1.")
    available = fetch_all_dataset_names()
    if universe_name not in available:
        raise ValueError(
            f"Universe '{universe_name}' is not in the local database. "
            f"Available universes: {', '.join(available) or '(none)'}"
        )
    companies = fetch_companies_by_dataset(universe_name)
    tickers = companies["ticker"].dropna().astype(str).drop_duplicates().tolist()
    if len(tickers) < 3:
        raise ValueError(f"Universe '{universe_name}' contains fewer than 3 tickers.")

    end = end_date or date.today()
    requested_rows = years * 252
    all_prices = fetch_stock_data(tickers, end, interval="1d", required_rows=requested_rows)
    start = pd.Timestamp(end) - pd.DateOffset(years=years)
    all_prices = all_prices.loc[all_prices.index >= start]
    required_asset_rows = math.ceil(requested_rows * minimum_coverage)
    coverage = all_prices.notna().sum()
    eligible_tickers = [ticker for ticker in tickers if coverage.get(ticker, 0) >= required_asset_rows]
    excluded_tickers = [ticker for ticker in tickers if ticker not in set(eligible_tickers)]
    if len(eligible_tickers) < 3:
        raise ValueError(
            f"Only {len(eligible_tickers)} companies in {universe_name} have at least "
            f"{minimum_coverage:.0%} of the requested {years}-year history."
        )
    prices = all_prices[eligible_tickers].dropna(axis=0, how="any")
    prices = prices.loc[(prices > 0).all(axis=1)]
    if len(prices) < 390:
        raise ValueError(
            f"Only {len(prices)} complete common observations remain for "
            f"{len(eligible_tickers)} companies from {universe_name}. At least 390 are "
            "needed to leave a useful chronological training and test split "
            "after the 30-observation label gap."
        )
    prices.index.name = "Date"
    return prices, eligible_tickers, excluded_tickers


def run_training(
    universe_name: str = "Nasdaq 100",
    *,
    years: int = 10,
    end_date: date | None = None,
    stride: int = 1,
    model_name: str = "logistic_regression",
    model_output: str | None = None,
):
    """Fetch prices, evaluate all benchmarks, and save the selected classifier."""
    from machine_learning.baseline import (
        evaluate_baselines,
        fit_deployment_model,
        save_model_artifact,
    )
    from machine_learning.dataset import build_parameter_grid_examples
    from config import ML_MODEL_PATHS

    if model_name not in {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
        "mlp",
    }:
        raise ValueError(
            "model_name must be 'logistic_regression', 'random_forest', "
            "'gradient_boosting', or 'mlp'."
        )

    prices, tickers, excluded_tickers = load_universe_prices(
        universe_name, years=years, end_date=end_date
    )
    X, y = build_parameter_grid_examples(
        prices,
        window_triples=((30, 30, 30),),
        b_percents=(-10.0, -20.0, -30.0),
        target_fractions=(0.05, 0.10, 0.20),
        stride=stride,
    )
    result = evaluate_baselines(X, y)
    deployment_model, feature_columns = fit_deployment_model(
        X, y, model_name=model_name
    )
    output_path = model_output or ML_MODEL_PATHS[model_name]
    artifact_metadata = {
        "model_name": model_name,
        "universe": universe_name,
        "membership_type": "current",
        "years_requested": years,
        "asset_count": int(prices.shape[1]),
        "tickers": tickers,
        "excluded_tickers": excluded_tickers,
        "first_price_date": str(prices.index.min().date()),
        "last_price_date": str(prices.index.max().date()),
        "window_triples": [[30, 30, 30]],
        "b_percents": [-10.0, -20.0, -30.0],
        "target_fractions": [0.05, 0.10, 0.20],
        "supported_k_targets": sorted({
            max(3, math.ceil(fraction * prices.shape[1]))
            for fraction in (0.05, 0.10, 0.20)
        }),
        "training_examples": int(len(X)),
        "training_positive_rate": float(y.mean()),
    }
    artifact_path = save_model_artifact(
        deployment_model,
        feature_columns,
        output_path,
        metadata=artifact_metadata,
    )

    dummy_model, dummy_feature_columns = fit_deployment_model(
        X, y, model_name="dummy_prior"
    )
    dummy_path = save_model_artifact(
        dummy_model,
        dummy_feature_columns,
        ML_MODEL_PATHS["dummy_prior"],
        metadata={**artifact_metadata, "model_name": "dummy_prior"},
    )

    config_summary = (
        y.groupby(level="config_id")
        .agg(examples="size", positive_labels="sum", positive_rate="mean")
    )
    print(f"Universe: {universe_name} (current membership)")
    print(
        f"Tickers included: {len(tickers)} of {len(tickers) + len(excluded_tickers)} "
        f"requested; portfolio size N: {prices.shape[1]}"
    )
    if excluded_tickers:
        print("Excluded for short/incomplete history: " + ", ".join(excluded_tickers))
    print(
        f"Complete aligned observations: {len(prices)} "
        f"({prices.index.min().date()} through {prices.index.max().date()})"
    )
    print(f"Training examples: {len(X)} across {X.index.get_level_values('config_id').nunique()} configurations")
    print(f"Train through cutoff: {result.train_last_cutoff}")
    print(f"Test begins at cutoff: {result.test_first_cutoff}")
    print(f"Gap between train and test: {result.gap_observations} observations")
    print("\nLabel counts by configuration:")
    print(config_summary.to_string())
    print("\nChronological holdout metrics (lower Brier/log loss is better):")
    print(result.metrics.to_string(float_format=lambda value: f"{value:.5f}"))
    print(f"\nRefit {model_name} on all labeled examples and saved model: {artifact_path}")
    print(f"Saved pooled dummy-prior baseline: {dummy_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", default="Nasdaq 100", help="Universe name from the local app database")
    parser.add_argument("--years", type=int, default=10, help="Years of daily history to request (default: 10)")
    parser.add_argument("--end-date", help="Last date to request, YYYY-MM-DD (default: today)")
    parser.add_argument("--stride", type=int, default=1, help="Cutoff spacing in observations (default: 1)")
    parser.add_argument(
        "--model",
        choices=[
            "logistic_regression",
            "random_forest",
            "gradient_boosting",
            "mlp",
        ],
        default="logistic_regression",
        help="Deployment model to fit and save (default: logistic_regression)",
    )
    parser.add_argument("--model-output", help="Optional path overriding the model-specific artifact path")
    args = parser.parse_args()
    parsed_end = date.fromisoformat(args.end_date) if args.end_date else None
    run_training(
        args.universe,
        years=args.years,
        end_date=parsed_end,
        stride=args.stride,
        model_name=args.model,
        model_output=args.model_output,
    )


if __name__ == "__main__":
    main()
