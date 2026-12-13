"""Evaluate the Mode 3 v2 crash signal from two finished sweep runs (pre-registered test).

Run the two sector-ETF sweeps first (see TEST_PLAN_mode3_crash_signal.md), then:
    .venv\\Scripts\\python.exe evaluate_crash_signal.py --with-crash <..._cutoffs.csv> --without-crash <..._cutoffs.csv>

The price panel is read from the file the sweep saved next to the cutoff table
(<name>_prices.csv), so no data are downloaded again.  Results are printed and
written next to the --with-crash file as <name>_crash_eval_*.csv / .txt.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from application.crash_signal_evaluation import (
    build_forecast_table,
    compare_runs,
    forecast_scores,
    realized_crash_table,
    risk_comparison,
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-crash", type=Path, required=True, help="_cutoffs.csv of the systemic-penalty run")
    parser.add_argument("--without-crash", type=Path, required=True,
                        help="_cutoffs.csv of the run with --kappa-ldp 0 --rate-cap 0")
    parser.add_argument("--prices", type=Path, default=None,
                        help="price panel (default: the _prices.csv saved by the --with-crash run)")
    parser.add_argument("--barrier-sigma-multiple", type=float, default=2.0, help="z used in the sweep")
    parser.add_argument("--burn-in", type=int, default=8, help="known outcomes needed before scoring (fixed: 8)")
    parser.add_argument("--periods-per-year", type=float, default=4.0,
                        help="holding periods per year, for annualizing (4 = 3-month periods)")
    return parser.parse_args()


def _fmt(value, kind: str = "pct") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if kind == "pct":
        return f"{value:+.1%}"
    if kind == "p":
        return f"{value:.3f}"
    return f"{value:.3f}"


def main() -> None:
    args = _arguments()
    with_path, without_path = args.with_crash.resolve(), args.without_crash.resolve()
    prices_path = args.prices or with_path.with_name(with_path.name.replace("_cutoffs.csv", "_prices.csv"))
    for path in (with_path, without_path, prices_path):
        if not Path(path).is_file():
            raise SystemExit(f"File not found: {path}")
    with_crash = pd.read_csv(with_path)
    without_crash = pd.read_csv(without_path)
    prices = pd.read_csv(prices_path, index_col=0, parse_dates=True)

    realized = realized_crash_table(prices, with_crash, barrier_sigma_multiple=args.barrier_sigma_multiple)
    table = build_forecast_table(with_crash, realized, burn_in=args.burn_in)

    # Safety check: the barrier recomputed here must equal the one the model used.
    if "model_B" in table.columns:
        gap = (table["model_B"] - table["recomputed_B"]).abs().max()
        if not gap <= 1e-9:
            raise SystemExit(f"Recomputed barrier differs from the model's barrier (max gap {gap:.3g}); "
                             "check --barrier-sigma-multiple and the price file.")
        barrier_check = f"barrier check passed (max gap {gap:.1e})"
    else:
        barrier_check = "barrier check skipped (cutoff table has no model_B column; re-run the sweep)"

    scores = forecast_scores(table)
    by_phase = {phase: forecast_scores(table.loc[table["phase"] == phase]) for phase in ("development", "holdout")}
    paired, money = compare_runs(with_crash, without_crash)
    risk = risk_comparison(paired, periods_per_year=args.periods_per_year)

    stem = with_path.name.replace("_cutoffs.csv", "")
    out_dir = with_path.parent
    table.to_csv(out_dir / f"{stem}_crash_eval_forecasts.csv", index=False)
    paired.to_csv(out_dir / f"{stem}_crash_eval_returns.csv", index=False)
    pd.DataFrame([{**money, **risk}]).to_csv(out_dir / f"{stem}_crash_eval_money.csv", index=False)
    pd.DataFrame([{"phase": "all", **scores}] + [{"phase": k, **v} for k, v in by_phase.items()]).to_csv(
        out_dir / f"{stem}_crash_eval_scores.csv", index=False)

    # A missing p-value (nan) counts as "not passed": nan < 0.05 is False.
    a_pass = all(scores[f"p_model_better_than_{b}"] < 0.05 for b in ("calm", "climatology"))
    b_pass = money["on_minus_off_p_first_better"] < 0.05
    lines = [
        f"Crash-signal evaluation ({barrier_check})",
        f"With crash module:    {with_path.name}",
        f"Without crash module: {without_path.name}",
        "",
        "TEST A - does the crash probability forecast real crashes?",
        f"  Cutoffs scored: {scores['cutoffs_scored']} (first {args.burn_in} known outcomes used as history only)",
        f"  Real systemic crashes: {scores['crashes']} (base rate {_fmt(scores['base_rate'], 'n')})",
        f"  Average forecast: model {_fmt(scores['mean_forecast_model'], 'n')}, "
        f"calm {_fmt(scores['mean_forecast_calm'], 'n')}, climatology {_fmt(scores['mean_forecast_climatology'], 'n')}",
        f"  Brier score (lower is better): model {_fmt(scores['brier_model'], 'n')}, "
        f"calm {_fmt(scores['brier_calm'], 'n')}, climatology {_fmt(scores['brier_climatology'], 'n')}",
        f"  Model vs calm:        skill {_fmt(scores['skill_vs_calm'])}, t {_fmt(scores['t_vs_calm'], 'n')}, "
        f"p {_fmt(scores['p_model_better_than_calm'], 'p')}",
        f"  Model vs climatology: skill {_fmt(scores['skill_vs_climatology'])}, "
        f"t {_fmt(scores['t_vs_climatology'], 'n')}, p {_fmt(scores['p_model_better_than_climatology'], 'p')}",
        f"  Stress flag: {scores['flagged_cutoffs']} flagged dates; crash rate {_fmt(scores['crash_rate_when_flagged'], 'n')} "
        f"when flagged vs {_fmt(scores['crash_rate_when_not_flagged'], 'n')} when not "
        f"(Fisher p {_fmt(scores['fisher_p_flag_raises_crash_rate'], 'p')}); "
        f"caught {scores['crashes_caught']}, missed {scores['crashes_missed']}, false alarms {scores['false_alarms']}",
    ]
    for phase, s in by_phase.items():
        lines.append(f"  {phase}: {s['cutoffs_scored']} cutoffs, {s['crashes']} crashes, "
                     f"skill vs calm {_fmt(s['skill_vs_calm'])}, vs climatology {_fmt(s['skill_vs_climatology'])}")
    lines += [
        f"  RESULT A (pre-registered: model beats BOTH benchmarks, one-sided p < 0.05): "
        f"{'PASS' if a_pass else 'NOT PASSED'}",
        "",
        "TEST B - does the crash module earn money?",
        f"  Paired cutoffs: {money['paired_cutoffs']}",
        f"  With minus without crash module: mean {_fmt(money['on_minus_off_mean'])} per period, "
        f"t {_fmt(money['on_minus_off_t'], 'n')}, p {_fmt(money['on_minus_off_p_first_better'], 'p')}, "
        f"wins {money['on_minus_off_wins']}/{money['paired_cutoffs']}",
        f"  On the {money['flagged_cutoffs']} flagged dates: mean difference {_fmt(money['flagged_on_minus_off_mean'])}, "
        f"extra cash {_fmt(money['flagged_extra_cash_mean'])}",
        f"  With crash module minus equal weight: mean {_fmt(money['on_minus_equal_weight_mean'])}, "
        f"t {_fmt(money['on_minus_equal_weight_t'], 'n')}, wins {money['on_minus_equal_weight_wins']}",
        f"  Without crash module minus equal weight: mean {_fmt(money['off_minus_equal_weight_mean'])}, "
        f"t {_fmt(money['off_minus_equal_weight_t'], 'n')}, wins {money['off_minus_equal_weight_wins']}",
        f"  Compounded: with {_fmt(money['on_compounded'])}, without {_fmt(money['off_compounded'])}, "
        f"equal weight {_fmt(money['equal_weight_compounded'])}",
        f"  Worst period: with {_fmt(money['on_worst_period'])}, without {_fmt(money['off_worst_period'])}, "
        f"equal weight {_fmt(money['equal_weight_worst_period'])}",
        f"  Max drawdown (at cutoff dates): with {_fmt(money['on_max_drawdown_at_cutoffs'])}, "
        f"without {_fmt(money['off_max_drawdown_at_cutoffs'])}, "
        f"equal weight {_fmt(money['equal_weight_max_drawdown_at_cutoffs'])}",
        f"  RESULT B (pre-registered: with > without, one-sided p < 0.05): {'PASS' if b_pass else 'NOT PASSED'}",
    ]
    c1 = (risk["on_annual_volatility"] < risk["equal_weight_annual_volatility"]
          and money["on_max_drawdown_at_cutoffs"] > money["equal_weight_max_drawdown_at_cutoffs"])
    c2 = risk["on_vs_equal_weight_sharpe_p"] < 0.05
    lines += [
        "",
        "TEST C - is Mode 3 a better risk-adjusted strategy than equal weight? (annualized)",
        (f"  Cash earns the T-bill rate ({_fmt(risk['tbill_annual_return'])} a year); Sharpe ratios use returns above it"
         if risk["sharpe_uses_tbill"] else "  Cash earns 0% in these runs; Sharpe ratios use rf = 0"),
        f"  Return per year:     with {_fmt(risk['on_annual_return'])}, without {_fmt(risk['off_annual_return'])}, "
        f"equal weight {_fmt(risk['equal_weight_annual_return'])}",
        f"  Volatility per year: with {_fmt(risk['on_annual_volatility'])}, without {_fmt(risk['off_annual_volatility'])}, "
        f"equal weight {_fmt(risk['equal_weight_annual_volatility'])}",
        f"  Sharpe ratio:        with {_fmt(risk['on_sharpe_annual'], 'n')}, without {_fmt(risk['off_sharpe_annual'], 'n')}, "
        f"equal weight {_fmt(risk['equal_weight_sharpe_annual'], 'n')}",
        f"  Sharpe test vs equal weight (Jobson-Korkie-Memmel): with z {_fmt(risk['on_vs_equal_weight_sharpe_z'], 'n')}, "
        f"p {_fmt(risk['on_vs_equal_weight_sharpe_p'], 'p')}; without z {_fmt(risk['off_vs_equal_weight_sharpe_z'], 'n')}, "
        f"p {_fmt(risk['off_vs_equal_weight_sharpe_p'], 'p')}",
        f"  RESULT C1 (lower volatility AND smaller max drawdown than equal weight): {'HOLDS' if c1 else 'DOES NOT HOLD'}",
        f"  RESULT C2 (pre-registered: higher Sharpe than equal weight, one-sided p < 0.05): "
        f"{'PASS' if c2 else 'NOT PASSED'}",
    ]
    text = "\n".join(lines)
    (out_dir / f"{stem}_crash_eval_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nFiles: {out_dir / (stem + '_crash_eval_*')}")


if __name__ == "__main__":
    main()
