"""Check Part 1 (repaired calibration) of Mode 3 v2 on real Yahoo prices.

This script does NOT compute portfolio returns.  It only answers:
  * on which cutoffs does calibration succeed or fail?
  * how large are H_real, E(inf) and their loss / pair components?
  * what do the two fixes (signed tau, variance matching) change?

Seven variants are run on identical dates and data:
  old-sign / no-kappa      = the original behaviour (tau > 0 only, unit variance)
  old-sign / kappa         = only the variance-matching fix (C2)
  signed-tau / no-kappa    = only the signed multiplier (C1)
  signed-tau / kappa       = both fixes (the v2 default)
  signed-tau / kappa / downside = both fixes, and only the NEGATIVE part of the mean path
                             counts as co-movement energy (a rally no longer looks like stress)
  signed-tau / kappa / band          = both fixes + null band (tau = 0 when H_real lies inside
                             the null's sampling band, see --null-band-lower/--null-band-upper)
  signed-tau / kappa / downside / band = downside energy + null band

Example (from C:\\Diploma\\CurvePredictor):
    .\\.venv\\Scripts\\python.exe .\\diagnose_calibration_v2.py --stocks 30 --months 12 ^
        --first-cutoff 2023-01-04 --last-cutoff 2026-09-01 --holdout-start 2025-01-02 ^
        --output artifacts\\calibration_v2_check_N30_K12.csv
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

# yfinance prints hundreds of pandas deprecation warnings; they are harmless here.
warnings.filterwarnings("ignore", module=r"yfinance.*")

import numpy as np
import pandas as pd

from application.mode3_parameter_sweep import (
    build_mode3_parameter_grid,
    make_mode3_parameter_sweep_sample,
)
from data_acess.math_adapter import df_to_math_inputs
from method.algorithm_mode3_v2 import CalibrationInfeasible, run_calibration_v2

ROOT = Path(__file__).resolve().parent
DEFAULT_TICKER_FILE = ROOT / "data" / "yahoo_us_equities_market_cap_200.txt"

VARIANTS = {
    "old-sign / no-kappa": dict(allow_negative_tau=False, match_variance=False),
    "old-sign / kappa": dict(allow_negative_tau=False, match_variance=True),
    "signed-tau / no-kappa": dict(allow_negative_tau=True, match_variance=False),
    "signed-tau / kappa": dict(allow_negative_tau=True, match_variance=True),
    "signed-tau / kappa / downside": dict(allow_negative_tau=True, match_variance=True,
                                          downside_only=True, calm_tolerance=1e-3),
}

FIELDS = ("B", "tau", "H_real", "H_loss", "H_pair", "H_pair_up", "H_pair_down", "mbar_end", "mbar_min", "at_tau_cap", "E0", "E0_loss", "E0_pair", "kappa", "D", "D_prior",
          "rho_prior_plus", "p0", "p_star", "I_q", "crash_probability", "stability_margin",
          "in_null_band", "null_band_lo", "null_band_hi", "null_percentile", "H_null_mean", "null_share_zero")


def _variants(args: argparse.Namespace) -> dict[str, dict]:
    band = dict(null_band=(args.null_band_lower, args.null_band_upper),
                null_band_replicates=args.null_band_replicates)
    variants = dict(VARIANTS)
    variants["signed-tau / kappa / band"] = dict(allow_negative_tau=True, match_variance=True, **band)
    variants["signed-tau / kappa / downside / band"] = dict(allow_negative_tau=True, match_variance=True,
                                                           downside_only=True, calm_tolerance=1e-3, **band)
    return variants


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stocks", type=int, default=30)
    parser.add_argument("--months", type=int, default=12, help="K = K_prior, in months of 21 trading days")
    parser.add_argument("--prediction-months", type=int, default=None, help="default: same as --months")
    parser.add_argument("--B", type=float, default=-0.10, help="absolute barrier (ignored if --barrier-sigma-multiple is given)")
    parser.add_argument("--barrier-sigma-multiple", type=float, default=None,
                        help="z: use B = -z * (average total volatility) on every date, so the single-stock "
                             "crash probability of the null stays near 2*Phi(-z). Example: 2.0 gives about 4.6%%.")
    parser.add_argument("--k-target-fraction", type=float, default=0.10,
                        help="systemic-crash threshold q = k_target / N (default 0.10)")
    parser.add_argument("--first-cutoff", default="2023-01-04")
    parser.add_argument("--last-cutoff", default="2026-09-01")
    parser.add_argument("--holdout-start", default="2025-01-02")
    parser.add_argument("--simulation-paths", type=int, default=200)
    parser.add_argument("--simulation-seed", type=int, default=42)
    parser.add_argument("--null-band-lower", type=float, default=0.05,
                        help="lower quantile of the null band (band variants only); "
                             "0 = no lower bound (one-sided: only significant stress is calibrated)")
    parser.add_argument("--null-band-upper", type=float, default=0.95,
                        help="upper quantile of the null band (band variants only)")
    parser.add_argument("--null-band-replicates", type=int, default=2000,
                        help="number of simulated null markets for the band")
    parser.add_argument("--ticker-file", type=Path, default=DEFAULT_TICKER_FILE)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "calibration_v2_check.csv")
    return parser.parse_args()


def _row(cutoff, variant, outcome: dict | None, error: CalibrationInfeasible | None, message: str = "") -> dict:
    row = {"cutoff": pd.Timestamp(cutoff).date(), "variant": variant}
    source = outcome if outcome is not None else (error.diagnostics if error is not None else {})
    row["status"] = "ok" if outcome is not None else "failed"
    row["reason"] = "" if outcome is not None else (error.reason if error is not None else message)
    for name in FIELDS:
        value = source.get(name)
        row[name] = float(value) if value is not None else np.nan
    row["message"] = "" if outcome is not None else (str(error) if error is not None else message)
    return row


def main() -> None:
    args = _arguments()
    variants = _variants(args)
    ticker_file = args.ticker_file if args.ticker_file.is_absolute() else ROOT / args.ticker_file
    tickers = [
        line.strip().upper()
        for line in ticker_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    months = args.months
    prediction_months = args.prediction_months or months
    cases = build_mode3_parameter_grid(
        stock_counts=(args.stocks,), k_months=(months,), B_values=(args.B,),
        prediction_months=prediction_months, k_target_fraction=args.k_target_fraction,
    )
    case = cases[0]
    barrier_text = (f"B = -{args.barrier_sigma_multiple} x total volatility"
                    if args.barrier_sigma_multiple is not None else f"B={args.B}")
    print(f"Loading prices: N={args.stocks}, K=K_prior={months} months "
          f"({case.k_steps} trading days), {barrier_text}, "
          f"k_target={case.k_target} (q={case.k_target / args.stocks:.2f})")
    sample = make_mode3_parameter_sweep_sample(
        tickers, first_cutoff=args.first_cutoff, last_cutoff=args.last_cutoff,
        holdout_start=args.holdout_start, parameter_sets=cases, prediction_months=prediction_months,
    )
    panel = sample.prices.loc[:, sample.tickers[: args.stocks]]
    print(f"{len(sample.cutoffs)} cutoffs between {args.first_cutoff} and {args.last_cutoff}.")

    rows: list[dict] = []
    for cutoff in sample.cutoffs:
        position = panel.index.get_loc(pd.Timestamp(cutoff))
        first = position - (case.k_prior_steps + case.k_steps)
        if first < 0:
            for variant in variants:
                rows.append(_row(cutoff, variant, None, None, "not enough history"))
            continue
        window = panel.iloc[first: position + 1]
        values = window.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            for variant in variants:
                rows.append(_row(cutoff, variant, None, None, "missing or non-positive prices"))
            continue
        prior, active, n = df_to_math_inputs(window, case.k_prior_steps, case.k_steps)
        for variant, flags in variants.items():
            try:
                outcome = run_calibration_v2(
                    prior, active, n, case.k_prior_steps, case.k_steps, case.k_target,
                    B=args.B, simulation_paths=args.simulation_paths,
                    simulation_seed=args.simulation_seed,
                    barrier_sigma_multiple=args.barrier_sigma_multiple, **flags,
                )
                rows.append(_row(cutoff, variant, outcome, None))
            except CalibrationInfeasible as exc:
                rows.append(_row(cutoff, variant, None, exc))

    result = pd.DataFrame(rows)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    show = ["cutoff", "status", "reason", "tau", "H_real", "H_loss", "H_pair", "H_pair_up", "H_pair_down",
            "mbar_end", "E0", "p0", "p_star", "I_q", "stability_margin", "at_tau_cap",
            "in_null_band", "null_percentile", "null_band_lo", "null_band_hi"]
    for variant in variants:
        part = result[result["variant"] == variant]
        print(f"\n=== {variant} ===")
        print(part[show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Summary: calibration success by variant ===")
    summary = []
    for variant in variants:
        part = result[result["variant"] == variant]
        ok = part[part["status"] == "ok"]
        reasons = part[part["status"] == "failed"]["reason"].value_counts().to_dict()
        summary.append({
            "variant": variant, "cutoffs": len(part), "ok": len(ok),
            "failed": len(part) - len(ok),
            "tau_min": ok["tau"].min() if len(ok) else np.nan,
            "tau_median": ok["tau"].median() if len(ok) else np.nan,
            "tau_max": ok["tau"].max() if len(ok) else np.nan,
            "mean_p0": ok["p0"].mean() if len(ok) else np.nan,
            "mean_p_star": ok["p_star"].mean() if len(ok) else np.nan,
            "I_q_positive": int((ok["I_q"] > 1e-9).sum()) if len(ok) else 0,
            "in_null_band": int((ok["in_null_band"] == 1).sum()) if len(ok) else 0,
            "at_tau_cap": int((ok["at_tau_cap"] == 1).sum()) if len(ok) else 0,
            "failure_reasons": reasons,
        })
    print(pd.DataFrame(summary).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nFull table: {output}")
    print("Note: this script only checks calibration. It does not evaluate investment returns.")


if __name__ == "__main__":
    main()
