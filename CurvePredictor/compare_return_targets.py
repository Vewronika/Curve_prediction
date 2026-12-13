"""Compare the market-level options of the Mode 3 v2 expected-return step.

Options (return_target):
  cross_mean  option (a): market level = prior-window average (current default)
  zero        option (b): shrink toward 0
  anchor      option (d): market level = long-run anchor (10% a year, fixed in advance)
  bayes       option (c): mix of data and anchor, weighted by their precision

Criterion fixed before running: the lower mean squared forecast error wins.

Test 1 (--test index): S&P 500 total-return index (^SP500TR, dividends included,
like our stock prices), 1988 through 2022, so no backtest date is used.
Test 2 (--test stocks): the 30 stocks and the DEVELOPMENT cutoffs of the sweep
(the holdout is left out unless --include-holdout is given).

Examples:
    .venv\\Scripts\\python.exe compare_return_targets.py --test index
    .venv\\Scripts\\python.exe compare_return_targets.py --test stocks
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from application.mode3_parameter_sweep import (
    TRADING_DAYS_PER_MONTH,
    Mode3ParameterSet,
    make_mode3_parameter_sweep_sample,
)
from application.return_target_comparison import (
    INDEX_METHODS,
    forecast_error_summary,
    index_forecast_table,
    stock_error_decomposition,
    stock_forecast_table,
)
from method.algorithm_mode3_v2 import DEFAULT_ANCHOR_ANNUAL_RETURN, DEFAULT_ANCHOR_UNCERTAINTY, RETURN_TARGETS

ROOT = Path(__file__).resolve().parent
DEFAULT_TICKER_FILE = ROOT / "data" / "yahoo_us_equities_market_cap_200.txt"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", choices=("index", "stocks", "both"), default="both")
    parser.add_argument("--k-months", type=int, default=3, help="K = K_prior in months (default 3)")
    parser.add_argument("--prediction-months", type=int, default=2)
    parser.add_argument("--anchor", type=float, default=DEFAULT_ANCHOR_ANNUAL_RETURN,
                        help="long-run annual return (fixed in advance; default 0.10)")
    parser.add_argument("--anchor-uncertainty", type=float, default=DEFAULT_ANCHOR_UNCERTAINTY,
                        help="yearly s.d. of the true expected return, for 'bayes' (default 0.04)")
    index = parser.add_argument_group("Test 1 (index)")
    index.add_argument("--index", default="^SP500TR")
    index.add_argument("--index-start", default="1988-01-01")
    index.add_argument("--index-end", default="2022-12-31")
    stocks = parser.add_argument_group("Test 2 (stocks)")
    stocks.add_argument("--stock-count", type=int, default=30)
    stocks.add_argument("--ticker-file", type=Path, default=DEFAULT_TICKER_FILE)
    stocks.add_argument("--first-cutoff", default="2023-01-03")
    stocks.add_argument("--last-cutoff", default="2026-09-01")
    stocks.add_argument("--holdout-start", default="2025-01-02")
    stocks.add_argument("--include-holdout", action="store_true",
                        help="also report the holdout cutoffs (separately)")
    stocks.add_argument("--return-shrinkage", default="estimated")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    return parser.parse_args()


def _download_index(symbol: str, start: str, end: str) -> pd.Series:
    import yfinance as yf

    from data_acess.provider import silence_yfinance_pandas_warnings

    silence_yfinance_pandas_warnings()

    data = yf.download(symbol, start=start, end=(pd.Timestamp(end) + pd.Timedelta(days=1)).date().isoformat(),
                       auto_adjust=True, progress=False)
    if data is None or data.empty:
        raise SystemExit(f"No data for {symbol}.")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.dropna()


def run_index_test(args, tag: str) -> None:
    prices = _download_index(args.index, args.index_start, args.index_end)
    k = args.k_months * TRADING_DAYS_PER_MONTH
    H = args.prediction_months * TRADING_DAYS_PER_MONTH
    table = index_forecast_table(prices, k_prior=k, k=k, horizon=H, anchor_annual_return=args.anchor,
                                 anchor_uncertainty=args.anchor_uncertainty)
    summary = forecast_error_summary(table, INDEX_METHODS, baseline="anchor")
    name = f"return_targets_index_{args.index.strip('^')}_{args.index_start[:4]}-{args.index_end[:4]}_{tag}"
    table.to_csv(args.output_dir / f"{name}_periods.csv", index=False)
    summary.to_csv(args.output_dir / f"{name}_summary.csv", index=False)
    print(f"\nTest 1: {args.index}, {prices.index[0].date()} to {prices.index[-1].date()}, "
          f"{len(table)} non-overlapping {args.prediction_months}-month periods")
    print(f"Average weight 'bayes' gives the data: {table['bayes_weight'].mean():.1%}")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("r2_vs_anchor > 0 and t_vs_anchor < -2 would mean a method clearly beats the anchor.")
    print(f"Files: {args.output_dir / (name + '_summary.csv')}")


def run_stock_test(args, tag: str) -> None:
    ticker_file = args.ticker_file if args.ticker_file.is_absolute() else ROOT / args.ticker_file
    tickers = [line.strip().upper() for line in ticker_file.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    case = Mode3ParameterSet(args.stock_count, args.k_months, args.k_months, -0.10,
                             max(1, round(0.2 * args.stock_count)))
    sample = make_mode3_parameter_sweep_sample(
        tickers, first_cutoff=args.first_cutoff, last_cutoff=args.last_cutoff, holdout_start=args.holdout_start,
        parameter_sets=[case], prediction_months=args.prediction_months)
    prices = sample.prices[sample.tickers[:args.stock_count]]
    k = case.k_steps
    H = sample.prediction_horizon
    holdout_row = int(prices.index.searchsorted(sample.holdout_start))
    development, holdout = [], []
    for cutoff in sample.cutoffs:
        position = prices.index.get_loc(pd.Timestamp(cutoff))
        if position + H >= len(prices):
            continue
        if position >= holdout_row:
            holdout.append(cutoff)
        elif position + H < holdout_row:          # purge: evaluation must end before the holdout
            development.append(cutoff)
    shrinkage = args.return_shrinkage if args.return_shrinkage == "estimated" else float(args.return_shrinkage)
    phases = [("development", development)] + ([("holdout", holdout)] if args.include_holdout else [])
    for phase, cutoffs in phases:
        table = stock_forecast_table(prices, cutoffs, k_prior=k, k=k, horizon=H, return_shrinkage=shrinkage,
                                     anchor_annual_return=args.anchor, anchor_uncertainty=args.anchor_uncertainty)
        summary = stock_error_decomposition(table, RETURN_TARGETS, baseline="cross_mean")
        name = f"return_targets_stocks_N{args.stock_count}_K{args.k_months}m_{phase}_{tag}"
        table.to_csv(args.output_dir / f"{name}_forecasts.csv", index=False)
        summary.to_csv(args.output_dir / f"{name}_summary.csv", index=False)
        print(f"\nTest 2 ({phase}): {args.stock_count} stocks, {len(cutoffs)} cutoffs "
              f"({len(table)} stock forecasts)")
        print(f"Average weight 'bayes' gives the data: {table['bayes_weight'].mean():.1%}")
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        print("total_mse = market_mse + cross_mse.  t_market_vs_cross_mean < -2: clearly better market level "
              "than option (a).")
        print(f"Files: {args.output_dir / (name + '_summary.csv')}")


def main() -> None:
    args = _arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"anchor{args.anchor:g}_unc{args.anchor_uncertainty:g}_K{args.k_months}m_H{args.prediction_months}m"
    print(f"Anchor {args.anchor:.1%} a year, anchor uncertainty {args.anchor_uncertainty:.1%} a year "
          "(both fixed before running).")
    if args.test in ("index", "both"):
        run_index_test(args, tag)
    if args.test in ("stocks", "both"):
        run_stock_test(args, tag)


if __name__ == "__main__":
    main()
