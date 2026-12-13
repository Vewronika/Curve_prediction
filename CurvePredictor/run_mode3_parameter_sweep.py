"""Run the Mode 3 parameter sweep and save a CSV plus a conclusion file.

Examples from the repository root:
    .venv\\Scripts\\python.exe run_mode3_parameter_sweep.py
    .venv\\Scripts\\python.exe run_mode3_parameter_sweep.py --mode full

The default pilot tests 12 combinations: 10/30/50 stocks, K=1/2 months,
and B=-0.10/-0.20. The full mode tests the 264-setting default grid.
The year-pilot tests exactly 10 combinations: 10/30/50/100/200 stocks,
K=K_prior=12 months, and B=-0.10/-0.20.
The stability-pilot tests one representative 30-stock, K=12, B=-0.10
configuration so synthetic path counts can be compared without running the
full parameter grid.
The quarter-pilot tests 30 stocks with K=K_prior=3 months (the setting used in
the Mode 3 v2 calibration diagnostics).
The sector-etf mode is the long crash-signal test: the 9 original sector ETFs
(data/us_sector_etfs_9.txt), K=K_prior=3 months, cutoffs every 3 months from
1999-09 to 2026-09 (holding period 3 months = the crash window), holdout from 2013.
It is evaluated afterwards with evaluate_crash_signal.py.

--variant v2 runs method/algorithm_mode3_v2.run_algorithm_mode3_v2 (repaired
calibration + repaired portfolio step).  Its defaults are the candidate setup:
barrier = 2 x total volatility (B from the grid is then ignored, so only one B is
used), q = k_target/N = 0.20, downside co-movement energy, one-sided null band,
1000 synthetic paths, lambda_risk = 5.  v2 also writes a per-cutoff CSV
(<output>_cutoffs.csv) with calibration diagnostics and returns for every cutoff.

Example:
    .venv\\Scripts\\python.exe run_mode3_parameter_sweep.py --mode quarter-pilot --variant v2
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from application.mode3_parameter_sweep import (
    build_mode3_parameter_grid,
    make_mode3_parameter_sweep_sample,
    run_mode3_parameter_sweep,
    save_mode3_cutoff_diagnostics,
    save_mode3_parameter_sweep_report,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_TICKER_FILE = ROOT / "data" / "yahoo_us_equities_market_cap_200.txt"
# Data settings used when the command line does not give them.  "sector-etf" is the long
# 1999-2026 test on the 9 sector ETFs (no survivorship bias); the other modes keep the
# original 2023-2026 setup on the current stock list.
DATA_DEFAULTS = dict(ticker_file=DEFAULT_TICKER_FILE, first_cutoff="2023-01-03", last_cutoff="2026-09-01",
                     holdout_start="2025-01-02", prediction_months=2, max_stock_weight=0.10, price_file=None)
MODE_DATA_DEFAULTS = {
    # Fresh final-test data (never used to design the model), see TEST_PLAN_mode3_crash_signal.md:
    # US industry portfolios 1926-1998 (Kenneth French data library, from fetch_french_industries.py)
    # and the 17 iShares country ETFs 1996-2026.  Caps are about 3x an equal share.
    "industries-1926": dict(price_file=ROOT / "data" / "french_12_industries_daily_vw.csv",
                            first_cutoff="1927-01-03", last_cutoff="1998-09-01", holdout_start="1963-01-02",
                            prediction_months=3, max_stock_weight=0.25),
    "country-etf": dict(ticker_file=ROOT / "data" / "ishares_country_etfs_17.txt", first_cutoff="1996-10-01",
                        last_cutoff="2026-09-01", holdout_start="2011-01-03", prediction_months=3,
                        max_stock_weight=0.20),
    "sector-etf": dict(ticker_file=ROOT / "data" / "us_sector_etfs_9.txt", first_cutoff="1999-09-01",
                       last_cutoff="2026-09-01", holdout_start="2013-01-02", prediction_months=3,
                       # 9 assets x 10% would force 10% cash; 30% is ~3x an equal share like 10% for 30 stocks
                       max_stock_weight=0.30),
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "year-pilot", "stability-pilot", "quarter-pilot", "sector-etf", "industries-1926",
                                 "country-etf", "full"),
                        default="pilot")
    parser.add_argument("--variant", choices=("original", "capped", "v2"), default="original")
    parser.add_argument("--max-stock-weight", type=float, default=None,
                        help="per-asset cap (default 0.10; sector-etf 0.30, i.e. about 3x an equal share)")
    parser.add_argument("--lambda-risk", type=float, nargs="+", default=None,
                        help="risk-aversion values to sweep (default 1.0; v2 default 5.0)")
    parser.add_argument("--k-target-fraction", type=float, default=None,
                        help="q = k_target / N (default 0.10; v2 default 0.20)")
    v2 = parser.add_argument_group("v2 options (only with --variant v2)")
    v2.add_argument("--barrier-sigma-multiple", type=float, default=2.0,
                    help="z: barrier = -z x average total volatility; 0 = use the absolute B of the grid")
    v2.add_argument("--downside-only", action=argparse.BooleanOptionalAction, default=True,
                    help="count only downward co-movement as stress (default on)")
    v2.add_argument("--null-band-lower", type=float, default=0.0, help="0 = one-sided band (default)")
    v2.add_argument("--null-band-upper", type=float, default=0.95)
    v2.add_argument("--no-null-band", action="store_true", help="switch the null band off")
    v2.add_argument("--null-band-replicates", type=int, default=2000)
    v2.add_argument("--return-shrinkage", default="estimated",
                    help="'estimated' (James-Stein) or a fixed number in [0, 1] for ablations")
    v2.add_argument("--return-target", choices=("cross_mean", "zero", "anchor", "bayes"), default="cross_mean",
                    help="market level of expected returns: cross_mean = option (a) (default), anchor = 10%%/year")
    v2.add_argument("--anchor", type=float, default=0.10, help="long-run annual return for anchor/bayes")
    v2.add_argument("--anchor-uncertainty", type=float, default=0.04, help="for bayes only")
    v2.add_argument("--crash-penalty", choices=("conditional", "systemic", "excess"), default="conditional",
                    help="conditional = spec C7 (default); systemic = times P(systemic crash); "
                         "excess = only crash risk above a calm market")
    v2.add_argument("--calibration-drift", choices=("prior", "zero", "anchor"), default="prior",
                    help="drift removed before stress is measured: prior = previous-window estimate "
                         "(original), anchor = long-run 10%%/year, zero = none")
    v2.add_argument("--rate-cap", type=float, default=2.0, help="upper bound on I*(q) inside lambda_eff")
    v2.add_argument("--kappa-ldp", type=float, nargs="+", default=None,
                    help="crash-penalty weights to sweep (default 0.5; 0 switches the penalty off)")
    # Data settings: None means "use the default of the chosen --mode" (see MODE_DATA_DEFAULTS).
    parser.add_argument("--ticker-file", type=Path, default=None)
    parser.add_argument("--price-file", type=Path, default=None,
                        help="CSV of daily prices (date index, one column per asset) used instead of Yahoo")
    parser.add_argument("--first-cutoff", default=None)
    parser.add_argument("--last-cutoff", default=None)
    parser.add_argument("--holdout-start", default=None)
    parser.add_argument("--prediction-months", type=int, default=None)
    parser.add_argument("--simulation-paths", type=int, default=None, help="default 200; v2 default 1000")
    parser.add_argument("--simulation-seed", type=int, default=42)
    parser.add_argument("--cash-rate", choices=("none", "tbill"), default="none",
                        help="interest on cash: none = 0%% (original), tbill = Treasury-bill rate "
                             "(Kenneth French daily T-bill return for --price-file data, Yahoo ^IRX otherwise)")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    data_defaults = {**DATA_DEFAULTS, **MODE_DATA_DEFAULTS.get(args.mode, {})}
    for key, value in data_defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    price_loader = None
    if args.price_file is not None:
        # Prices from a local file (e.g. the 1926-1998 industry portfolios): the assets are its columns.
        ticker_file = args.price_file if Path(args.price_file).is_absolute() else ROOT / args.price_file
        if not ticker_file.is_file():
            raise SystemExit(f"Price file not found: {ticker_file}")
        price_frame = pd.read_csv(ticker_file, index_col=0, parse_dates=True)
        price_frame.columns = [str(column).strip().upper() for column in price_frame.columns]  # tickers are upper case
        tickers = [str(column) for column in price_frame.columns]
        price_loader = lambda **kwargs: price_frame  # noqa: E731  (same signature as the Yahoo loader)
    else:
        ticker_file = args.ticker_file if args.ticker_file.is_absolute() else ROOT / args.ticker_file
        if not ticker_file.is_file():
            raise SystemExit(f"Ticker file not found: {ticker_file}")
        tickers = [
            line.strip().upper()
            for line in ticker_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    is_v2 = args.variant == "v2"
    if args.simulation_paths is None:
        args.simulation_paths = 1000 if is_v2 else 200
    lambdas = tuple(args.lambda_risk) if args.lambda_risk else ((5.0,) if is_v2 else (1.0,))
    kappas = tuple(args.kappa_ldp) if (is_v2 and args.kappa_ldp) else (0.5,)
    fraction = args.k_target_fraction if args.k_target_fraction is not None else (0.20 if is_v2 else 0.10)
    z = args.barrier_sigma_multiple if (is_v2 and args.barrier_sigma_multiple > 0) else None
    return_shrinkage = args.return_shrinkage
    if return_shrinkage != "estimated":
        try:
            return_shrinkage = float(return_shrinkage)
        except ValueError:
            raise SystemExit("--return-shrinkage must be 'estimated' or a number in [0, 1].") from None
    target_tag = "" if args.crash_penalty == "conditional" else f"_pen{args.crash_penalty}"
    if args.calibration_drift != "prior":
        target_tag += f"_drift{args.calibration_drift}"
    if args.return_target != "cross_mean":
        target_tag += f"_{args.return_target}"
        if args.return_target in ("anchor", "bayes"):
            target_tag += f"{args.anchor:g}"
        if args.return_target == "bayes":
            target_tag += f"u{args.anchor_uncertainty:g}"
    null_band = None if args.no_null_band else (args.null_band_lower, args.null_band_upper)

    mode_grids = {
        "pilot": dict(stock_counts=(10, 30, 50), k_months=(1, 2), B_values=(-0.10, -0.20)),
        "year-pilot": dict(stock_counts=(10, 30, 50, 100, 200), k_months=(12,), B_values=(-0.10, -0.20)),
        "stability-pilot": dict(stock_counts=(30,), k_months=(12,), B_values=(-0.10,)),
        "quarter-pilot": dict(stock_counts=(30,), k_months=(3,), B_values=(-0.10,)),
        "sector-etf": dict(stock_counts=(9,), k_months=(3,), B_values=(-0.10,)),
        "industries-1926": dict(stock_counts=(12,), k_months=(3,), B_values=(-0.10,)),
        "country-etf": dict(stock_counts=(17,), k_months=(3,), B_values=(-0.10,)),
        "full": {},
    }
    grid = dict(mode_grids[args.mode])
    if z is not None:
        # B from the grid is ignored when the barrier is a volatility multiple: keep one B only,
        # otherwise identical settings would be run twice.
        grid["B_values"] = (grid.get("B_values", (-0.10,))[0],)
    cases = build_mode3_parameter_grid(
        **grid, lambda_risk_values=lambdas, kappa_ldp_values=kappas, k_target_fraction=fraction,
        prediction_months=args.prediction_months,
    )

    max_stock_count = max(case.stock_count for case in cases)
    if len(tickers) < max_stock_count:
        raise SystemExit(
            f"This mode needs {max_stock_count} ticker symbols, but {ticker_file} has {len(tickers)}."
        )
    output_name = f"mode3_parameter_sweep_{args.mode}"
    if args.variant == "capped":
        output_name += f"_capped_{args.max_stock_weight:.0%}"
        output_name += f"_paths{args.simulation_paths}_seed{args.simulation_seed}"
    elif is_v2:
        output_name += (f"_v2_cap{args.max_stock_weight * 100:g}pct_z{z if z is not None else 'abs'}_q{fraction:g}"
                        f"_{'down' if args.downside_only else 'full'}"
                        f"_band{'off' if null_band is None else f'{null_band[0]:g}-{null_band[1]:g}'}"
                        f"_shr{return_shrinkage}{target_tag}_lam{'-'.join(f'{v:g}' for v in lambdas)}"
                        f"_kap{'-'.join(f'{v:g}' for v in kappas)}"
                        f"_paths{args.simulation_paths}_seed{args.simulation_seed}")
        if args.rate_cap != 2.0:
            output_name += f"_rc{args.rate_cap:g}"
    # Data settings that differ from the mode's defaults go into the name too, so two
    # different runs never write to the same file.
    def _same(a, b):
        return (a is None and b is None) or (a is not None and b is not None
                                              and Path(a).resolve() == Path(b).resolve())
    if not _same(args.price_file, data_defaults["price_file"]):
        output_name += f"_pf{Path(args.price_file).stem if args.price_file else 'yahoo'}"
    if args.price_file is None and not _same(args.ticker_file, data_defaults["ticker_file"]):
        output_name += f"_u{Path(args.ticker_file).stem}"
    if args.prediction_months != data_defaults["prediction_months"]:
        output_name += f"_h{args.prediction_months}m"
    if (args.first_cutoff, args.last_cutoff) != (data_defaults["first_cutoff"], data_defaults["last_cutoff"]):
        output_name += f"_{args.first_cutoff}to{args.last_cutoff}"
    if args.holdout_start != data_defaults["holdout_start"]:
        output_name += f"_ho{args.holdout_start}"
    if args.cash_rate != "none":
        output_name += f"_cash{args.cash_rate}"
    output = args.output or ROOT / "artifacts" / f"{output_name}.csv"
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {len(tickers)} tickers from {ticker_file}")
    print(f"Preparing Yahoo Finance daily data for {max_stock_count} stocks and {len(cases)} settings")
    print(
        f"Cutoffs: {args.first_cutoff} through {args.last_cutoff}; "
        f"holdout starts {args.holdout_start}; prediction horizon {args.prediction_months} months"
    )
    if args.variant in ("capped", "v2"):
        print(f"Synthetic paths: {args.simulation_paths}; seed: {args.simulation_seed}")
    if is_v2:
        print(f"v2: barrier {'-%g x total volatility' % z if z is not None else 'absolute B'}, "
              f"q={fraction:g}, downside_only={args.downside_only}, null band={null_band}, "
              f"return shrinkage={return_shrinkage}, return target={args.return_target}, "
              f"crash penalty={args.crash_penalty}, calibration drift={args.calibration_drift}, rate cap={args.rate_cap:g}, cap={args.max_stock_weight:.0%}, "
              f"lambda={list(lambdas)}, kappa_ldp={list(kappas)}")
    sample = make_mode3_parameter_sweep_sample(
        tickers,
        first_cutoff=args.first_cutoff,
        last_cutoff=args.last_cutoff,
        holdout_start=args.holdout_start,
        parameter_sets=cases,
        prediction_months=args.prediction_months,
        market_data_loader=price_loader,
    )
    if args.cash_rate == "tbill":
        from application.cash_rates import (annualized, cash_index_from_daily_returns,
                                             daily_returns_from_annual_yield, fetch_yahoo_tbill_yield,
                                             load_french_riskfree)
        dates = sample.prices.index
        if price_loader is not None:
            riskfree_file = ROOT / "data" / "french_daily_riskfree.csv"
            if not riskfree_file.is_file():
                raise SystemExit(f"{riskfree_file} is missing: run fetch_french_industries.py first.")
            daily = load_french_riskfree(riskfree_file)
            cash_source = f"Kenneth French daily 1-month T-bill return ({riskfree_file.name})"
        else:
            daily = daily_returns_from_annual_yield(
                fetch_yahoo_tbill_yield(dates[-1].date(), required_rows=len(dates) + 30), dates)
            cash_source = "Yahoo ^IRX 13-week T-bill yield (previous day's quote / 252 per day)"
        sample.cash_index = cash_index_from_daily_returns(daily, dates)
        rate = annualized(sample.cash_index, sample.cutoffs[0], sample.cutoffs[-1])
        print(f"Cash earns the T-bill rate: {cash_source}; average {rate:.2%} a year over the cutoffs")
    else:
        cash_source = "none (cash earns 0%)"
    print(
        f"Fetched {sample.data_report['row_count']} daily rows "
        f"({sample.data_report['price_start'].date()} to {sample.data_report['price_end'].date()}); "
        f"{len(sample.cutoffs)} walk-forward cutoffs."
    )

    partial_rows: list[dict] = []

    algorithm_runner = None
    if args.variant == "capped":
        from method.algorithm_mode3_capped import run_algorithm_mode3_capped

        def algorithm_runner(P_prior, P, N, K_prior, K, k_target, *, lambda_risk=1.0, kappa_ldp=0.5, B=-0.10):
            return run_algorithm_mode3_capped(
                P_prior, P, N, K_prior, K, k_target,
                lambda_risk=lambda_risk,
                kappa_ldp=kappa_ldp,
                B=B,
                max_stock_weight=args.max_stock_weight,
                simulation_paths=args.simulation_paths,
                simulation_seed=args.simulation_seed,
            )
    elif is_v2:
        from method.algorithm_mode3_v2 import run_algorithm_mode3_v2

        def algorithm_runner(P_prior, P, N, K_prior, K, k_target, *, lambda_risk=5.0, kappa_ldp=0.5, B=-0.10):
            return run_algorithm_mode3_v2(
                P_prior, P, N, K_prior, K, k_target,
                lambda_risk=lambda_risk,
                kappa_ldp=kappa_ldp,
                B=B,
                max_stock_weight=args.max_stock_weight,
                return_shrinkage=return_shrinkage,
                return_target=args.return_target,
                crash_penalty=args.crash_penalty,
                calibration_drift=args.calibration_drift,
                anchor_annual_return=args.anchor,
                anchor_uncertainty=args.anchor_uncertainty,
                rate_cap=args.rate_cap,
                simulation_paths=args.simulation_paths,
                simulation_seed=args.simulation_seed,
                barrier_sigma_multiple=z,
                downside_only=args.downside_only,
                null_band=null_band,
                null_band_replicates=args.null_band_replicates,
            )

    def show_progress(completed: int, total: int, case, row: dict) -> None:
        uses_paths = args.variant in ("capped", "v2")
        row["algorithm_variant"] = args.variant
        row["max_stock_weight"] = args.max_stock_weight if uses_paths else None
        row["simulation_paths"] = args.simulation_paths if uses_paths else None
        row["simulation_seed"] = args.simulation_seed if uses_paths else None
        if is_v2:
            row.update({
                "barrier_sigma_multiple": z, "k_target_fraction": fraction,
                "downside_only": args.downside_only, "null_band": str(null_band),
                "null_band_replicates": args.null_band_replicates,
                "return_shrinkage_setting": str(return_shrinkage), "rate_cap": args.rate_cap,
                "return_target": args.return_target, "crash_penalty": args.crash_penalty,
                "calibration_drift": args.calibration_drift,
                "anchor_annual_return": args.anchor if args.return_target in ("anchor", "bayes") else None,
            })
        partial_rows.append(row)
        pd.DataFrame(partial_rows).to_csv(output, index=False)
        holdout = row["holdout_mode3_return"]
        bench = row["holdout_equal_weight_return"]
        if pd.isna(holdout) or pd.isna(bench):
            failures = row["failed_holdout_runs"]
            result = f"unavailable ({failures} holdout failures)" if failures else "unavailable"
        else:
            result = f"Mode 3 {holdout:+.1%}; equal weight {bench:+.1%}"
        calibration = ""
        if "calibration_failed_runs" in row:
            calibration = (f" | calibration failed {row['calibration_failed_runs']}/{row['cutoffs_total']}"
                           f", tau<0 on {row['share_tau_negative']:.0%} of ok cutoffs")
        print(
            f"[{completed}/{total}] N={case.stock_count}, K=K_prior={case.k_months}mo, "
            f"B={case.B:+.2f}, lambda={case.lambda_risk:g}, kappa_ldp={case.kappa_ldp:g}: {result}{calibration}"
        )

    report = run_mode3_parameter_sweep(
        sample,
        algorithm_runner=algorithm_runner,
        progress_callback=show_progress,
    )
    save_mode3_parameter_sweep_report(report, output)
    cutoff_file = None
    if is_v2:
        cutoff_file = save_mode3_cutoff_diagnostics(report, output.with_name(output.stem + "_cutoffs.csv"))
        # The exact price panel of this run, so evaluate_crash_signal.py can measure what
        # happened after each cutoff with the same data (no second download).
        sample.prices.to_csv(output.with_name(output.stem + "_prices.csv"))
    conclusion_file = output.with_name(output.stem + "_conclusion.txt")
    cap_metadata = (f"Per-stock maximum: {args.max_stock_weight:.1%}\n"
                    if args.variant in ("capped", "v2") else "")
    if is_v2:
        cap_metadata += (
            f"v2 settings: barrier z={z}, q={fraction:g}, downside_only={args.downside_only}, "
            f"null band={null_band} ({args.null_band_replicates} replicates), "
            f"return shrinkage={return_shrinkage}, return target={args.return_target}{target_tag}, "
            f"rate cap={args.rate_cap:g}\n"
            "Read the calibration failure rate (calibration_failure_rate) before any return comparison.\n"
        )
    conclusion_text = (
        f"Run date: {date.today().isoformat()}\n"
        f"Ticker file: {ticker_file}\n"
        f"Price source: {ticker_file if price_loader else sample.data_report['provider']}\n"
        f"Price basis: {sample.data_report['price_basis']}\n"
        f"Algorithm variant: {args.variant}\n"
        + cap_metadata
        + (f"Synthetic paths: {args.simulation_paths}; seed: {args.simulation_seed}\n"
           if args.variant in ("capped", "v2") else "")
        + f"Cutoffs: {args.first_cutoff} through {args.last_cutoff}\n"
        + f"Holdout start: {args.holdout_start}\n"
        + f"Interest on cash: {cash_source}\n"
        + f"Prediction horizon: {sample.prediction_horizon} trading days\n\n"
        + f"{report.conclusion}\n"
    )
    conclusion_file.write_text(
        conclusion_text,
        encoding="utf-8",
    )
    print("\nConclusion:")
    print(report.conclusion)
    print(f"\nCSV results: {output}")
    print(f"Conclusion file: {conclusion_file}")
    if cutoff_file is not None:
        print(f"Per-cutoff diagnostics: {cutoff_file}")
        print(f"Price panel: {output.with_name(output.stem + '_prices.csv')}")
    available = report.summary.dropna(subset=["holdout_mode3_return"])
    if not available.empty:
        display_columns = [
            "stock_count", "k_months", "B", "holdout_mode3_return",
            "holdout_equal_weight_return", "holdout_mode3_max_drawdown",
            "average_effective_stocks",
        ]
        print("\nHighest holdout Mode 3 returns in this run:")
        print(
            available.sort_values("holdout_mode3_return", ascending=False)[display_columns]
            .head(10)
            .to_string(index=False, float_format=lambda value: f"{value:.3f}")
        )


if __name__ == "__main__":
    main()
