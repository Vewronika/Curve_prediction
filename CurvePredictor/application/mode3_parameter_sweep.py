"""Parameter sweeps and walk-forward reports for Mode 3.

Months are translated to trading observations with a documented 21 sessions per
month convention. One shared adjusted daily price panel is used for every case.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from application.mode3_backtest import Mode3BacktestConfig
from application.mode3_backtest_samples import _tickers
from application.walk_forward import (
    WalkForwardReport,
    build_walk_forward_configurations,
    make_walk_forward_sample,
    run_walk_forward_backtest,
)

TRADING_DAYS_PER_MONTH = 21


@dataclass(frozen=True)
class Mode3ParameterSet:
    stock_count: int
    k_months: int
    k_prior_months: int
    B: float
    k_target: int
    lambda_risk: float = 1.0
    kappa_ldp: float = 0.5
    transaction_cost_bps: float = 5.0

    @property
    def k_steps(self) -> int:
        return self.k_months * TRADING_DAYS_PER_MONTH

    @property
    def k_prior_steps(self) -> int:
        return self.k_prior_months * TRADING_DAYS_PER_MONTH


@dataclass
class Mode3ParameterSweepSample:
    prices: pd.DataFrame
    parameter_sets: list[Mode3ParameterSet]
    cutoffs: list[pd.Timestamp]
    holdout_start: pd.Timestamp
    prediction_horizon: int
    tickers: list[str]
    data_report: dict[str, Any]
    # Value of 1 unit of cash per price date (application/cash_rates.py); None = cash earns 0%.
    cash_index: pd.Series | None = None


@dataclass
class Mode3ParameterSweepReport:
    summary: pd.DataFrame
    walk_forward_reports: dict[Mode3ParameterSet, WalkForwardReport]
    conclusion: str
    data_report: dict[str, Any]


def build_mode3_parameter_grid(
    *,
    stock_counts: Iterable[int] = (10, 30, 50, 70, 90, 110, 130, 150, 170, 190, 200),
    k_months: Iterable[int] = range(1, 13),
    B_values: Iterable[float] = (-0.10, -0.20),
    k_prior_months: Iterable[int] | None = None,
    prediction_months: int = 2,
    k_target_fraction: float = 0.10,
    k_target_minimum: int = 3,
    lambda_risk_values: Iterable[float] = (1.0,),
    kappa_ldp_values: Iterable[float] = (0.5,),
    transaction_cost_bps_values: Iterable[float] = (5.0,),
    max_parameter_sets: int = 1000,
) -> list[Mode3ParameterSet]:
    """Build the Cartesian grid; by default K_prior equals K for every case.

    The default grid has 11 stock counts x 12 K values x 2 barriers = 264
    settings. ``k_target`` scales with portfolio size (10%, at least 3 stocks)
    so it does not stay fixed at 3 for both 10-stock and 200-stock universes.
    """
    counts = _integers("stock_counts", stock_counts, minimum=3)
    ks = _integers("k_months", k_months, minimum=1)
    priors = None if k_prior_months is None else _integers("k_prior_months", k_prior_months, minimum=1)
    barriers = _numbers("B_values", B_values)
    prediction = _positive_int("prediction_months", prediction_months)
    fraction = _number("k_target_fraction", k_target_fraction)
    if not 0 < fraction <= 1:
        raise ValueError("k_target_fraction must be greater than 0 and at most 1.")
    minimum_target = _positive_int("k_target_minimum", k_target_minimum)
    lambdas = _numbers("lambda_risk_values", lambda_risk_values, minimum=0)
    kappas = _numbers("kappa_ldp_values", kappa_ldp_values, minimum=0)
    costs = _numbers("transaction_cost_bps_values", transaction_cost_bps_values, minimum=0)
    if any(cost >= 10_000 for cost in costs):
        raise ValueError("transaction costs must be less than 10,000 basis points.")
    limit = _positive_int("max_parameter_sets", max_parameter_sets)
    if priors is None:
        k_pairs = [(k, k) for k in ks]
    else:
        k_pairs = list(product(ks, priors))
    count = math.prod(map(len, (counts, k_pairs, barriers, lambdas, kappas, costs)))
    if count > limit:
        raise ValueError(f"This grid has {count} settings, above max_parameter_sets={limit}.")
    return [
        Mode3ParameterSet(
            stock_count=n,
            k_months=k,
            k_prior_months=kp,
            B=b,
            k_target=min(n, max(minimum_target, math.ceil(n * fraction))),
            lambda_risk=lam,
            kappa_ldp=kap,
            transaction_cost_bps=cost,
        )
        for n, (k, kp), b, lam, kap, cost in product(counts, k_pairs, barriers, lambdas, kappas, costs)
    ]


def make_mode3_parameter_sweep_sample(
    tickers: Iterable[str],
    *,
    first_cutoff: Any,
    last_cutoff: Any,
    holdout_start: Any,
    parameter_sets: Iterable[Mode3ParameterSet] | None = None,
    prediction_months: int = 2,
    market_data_loader: Callable[..., pd.DataFrame] | None = None,
) -> Mode3ParameterSweepSample:
    """Fetch one real daily adjusted-price panel sized for the entire sweep."""
    symbols = _tickers(tickers)
    cases = list(parameter_sets) if parameter_sets is not None else build_mode3_parameter_grid()
    if not cases:
        raise ValueError("Provide at least one parameter setting.")
    max_count = max(case.stock_count for case in cases)
    if max_count > len(symbols):
        raise ValueError(f"The sweep needs {max_count} tickers; only {len(symbols)} were provided.")
    if any(case.k_target > case.stock_count for case in cases):
        raise ValueError("k_target cannot exceed the stock count in a parameter setting.")
    horizon = _positive_int("prediction_months", prediction_months) * TRADING_DAYS_PER_MONTH
    max_prior = max(case.k_prior_steps for case in cases)
    max_active = max(case.k_steps for case in cases)
    shared = make_walk_forward_sample(
        symbols[:max_count],
        first_cutoff=first_cutoff,
        last_cutoff=last_cutoff,
        holdout_start=holdout_start,
        k_prior=max_prior,
        k=max_active,
        k_target=min(max_count, max(case.k_target for case in cases)),
        horizon=horizon,
        transaction_cost_bps=max(case.transaction_cost_bps for case in cases),
        market_data_loader=market_data_loader,
    )
    cutoffs = [config.cutoff for config in shared.configurations]
    report = dict(shared.data_report)
    report.update({
        "parameter_set_count": len(cases),
        "stock_count_range": [min(case.stock_count for case in cases), max_count],
        "K_month_range": [min(case.k_months for case in cases), max(case.k_months for case in cases)],
        "K_prior_rule": "equal to K for each case" if all(case.k_prior_months == case.k_months for case in cases) else "varied independently",
        "B_values": sorted({case.B for case in cases}),
        "trading_days_per_month": TRADING_DAYS_PER_MONTH,
        "prediction_horizon_days": horizon,
        "cutoffs": cutoffs,
    })
    return Mode3ParameterSweepSample(
        prices=shared.prices,
        parameter_sets=cases,
        cutoffs=cutoffs,
        holdout_start=pd.Timestamp(holdout_start).normalize(),
        prediction_horizon=horizon,
        tickers=symbols[:max_count],
        data_report=report,
    )


def run_mode3_parameter_sweep(
    sample: Mode3ParameterSweepSample,
    *,
    algorithm_runner: Callable[..., dict] | None = None,
    progress_callback: Callable[[int, int, Mode3ParameterSet, dict[str, Any]], None] | None = None,
) -> Mode3ParameterSweepReport:
    """Run each setting over identical walk-forward dates and build a report."""
    summaries: list[dict[str, Any]] = []
    reports: dict[Mode3ParameterSet, WalkForwardReport] = {}
    total = len(sample.parameter_sets)
    for completed, case in enumerate(sample.parameter_sets, start=1):
        configs = build_walk_forward_configurations(
            sample.prices,
            tickers=sample.tickers[:case.stock_count],
            first_cutoff=sample.cutoffs[0],
            last_cutoff=sample.cutoffs[-1],
            holdout_start=sample.holdout_start,
            k_prior=case.k_prior_steps,
            k=case.k_steps,
            k_target=case.k_target,
            horizon=sample.prediction_horizon,
            lambda_risk=case.lambda_risk,
            kappa_ldp=case.kappa_ldp,
            transaction_cost_bps=case.transaction_cost_bps,
            B=case.B,
        )
        report = run_walk_forward_backtest(
            sample.prices,
            configs,
            holdout_start=sample.holdout_start,
            algorithm_runner=algorithm_runner,
            cash_index=sample.cash_index,
        )
        reports[case] = report
        row = _summary_row(case, report)
        summaries.append(row)
        if progress_callback is not None:
            progress_callback(completed, total, case, row)
    summary = pd.DataFrame(summaries)
    conclusion = conclude_parameter_sweep(summary)
    return Mode3ParameterSweepReport(summary, reports, conclusion, sample.data_report)


def conclude_parameter_sweep(summary: pd.DataFrame) -> str:
    """Create a cautious plain-language result from holdout comparisons."""
    required = {"holdout_mode3_return", "holdout_equal_weight_return", "failed_holdout_runs"}
    if summary.empty or not required.issubset(summary.columns):
        return "No conclusion: the summary has no usable holdout results."
    usable = summary.loc[
        (summary["failed_holdout_runs"] == 0)
        & summary["holdout_mode3_return"].notna()
        & summary["holdout_equal_weight_return"].notna()
    ]
    if usable.empty:
        return "No conclusion: every setting has failed or incomplete holdout results."
    wins = int((usable["holdout_mode3_return"] > usable["holdout_equal_weight_return"]).sum())
    best = usable.loc[usable["holdout_mode3_return"].idxmax()]
    equal = float(best["holdout_equal_weight_return"])
    mode3 = float(best["holdout_mode3_return"])
    winner = "higher" if mode3 > equal else "lower" if mode3 < equal else "the same"
    return (
        f"Mode 3 beat equal weight in {wins} of {len(usable)} complete holdout settings. "
        f"The highest-return tested setting used {int(best['stock_count'])} stocks, "
        f"K={int(best['k_months'])} months, K_prior={int(best['k_prior_months'])} months, "
        f"and B={best['B']:.2f}; its holdout return was {mode3:.1%} versus "
        f"{equal:.1%} for equal weight ({winner}). This identifies the best setting in this tested grid, "
        "not a guarantee that it will perform better in future data."
    )


def save_mode3_parameter_sweep_report(report: Mode3ParameterSweepReport, path: str | Path) -> Path:
    """Write the settings and holdout/development metrics to a CSV file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report.summary.to_csv(destination, index=False)
    return destination


def _summary_row(case: Mode3ParameterSet, report: WalkForwardReport) -> dict[str, Any]:
    dev = report.development_mode3_metrics
    dev_eq = report.development_equal_weight_metrics
    hold = report.holdout_mode3_metrics
    hold_eq = report.holdout_equal_weight_metrics
    return {
        "stock_count": case.stock_count,
        "k_months": case.k_months,
        "k_prior_months": case.k_prior_months,
        "k_trading_days": case.k_steps,
        "k_prior_trading_days": case.k_prior_steps,
        "prediction_trading_days": report.results[0].config.horizon if report.results else None,
        "B": case.B,
        "k_target": case.k_target,
        "lambda_risk": case.lambda_risk,
        "kappa_ldp": case.kappa_ldp,
        "transaction_cost_bps_per_side": case.transaction_cost_bps,
        "development_mode3_return": dev.total_return if dev else np.nan,
        "development_equal_weight_return": dev_eq.total_return if dev_eq else np.nan,
        "holdout_mode3_return": hold.total_return if hold else np.nan,
        "holdout_equal_weight_return": hold_eq.total_return if hold_eq else np.nan,
        "holdout_mode3_volatility": hold.annualized_volatility if hold else np.nan,
        "holdout_equal_weight_volatility": hold_eq.annualized_volatility if hold_eq else np.nan,
        "holdout_mode3_max_drawdown": hold.maximum_drawdown if hold else np.nan,
        "holdout_equal_weight_max_drawdown": hold_eq.maximum_drawdown if hold_eq else np.nan,
        "holdout_win_rate_vs_equal_weight": hold.win_rate_vs_equal_weight if hold else np.nan,
        "average_effective_stocks": hold.average_effective_stock_count if hold else np.nan,
        "average_largest_stock_weight": hold.average_max_stock_weight if hold else np.nan,
        "development_failed_runs": report.development_failed_runs,
        "failed_holdout_runs": report.holdout_failed_runs,
        "purged_cutoffs": len(report.purged_cutoffs),
        "development_failure_details": _failure_details(report, development=True),
        "holdout_failure_details": _failure_details(report, development=False),
        **_diagnostic_summary(report),
    }


def _diagnostic_summary(report: WalkForwardReport) -> dict[str, Any]:
    """Calibration / model diagnostics over all cutoffs of one setting.

    Only runners that return diagnostics (Mode 3 v2) produce these columns, so the
    CSVs of the original and capped variants keep their old layout.  The
    calibration failure rate is reported BEFORE any return comparison is read.
    """
    results = report.results
    if not any(result.diagnostics is not None for result in results):
        return {}
    failed_calibration = [r for r in results if not r.succeeded and r.failure_reason is not None]
    reasons: dict[str, int] = {}
    for result in failed_calibration:
        reasons[result.failure_reason] = reasons.get(result.failure_reason, 0) + 1
    ok = pd.DataFrame([r.diagnostics for r in results if r.succeeded and r.diagnostics is not None])

    def column(name: str) -> pd.Series:
        return pd.to_numeric(ok[name], errors="coerce") if name in ok.columns else pd.Series(dtype=float)

    tau = column("tau")
    return {
        "cutoffs_total": len(results),
        "calibration_failed_runs": len(failed_calibration),
        "calibration_failure_rate": len(failed_calibration) / len(results) if results else np.nan,
        "calibration_failure_reasons": "; ".join(f"{k}: {v}" for k, v in sorted(reasons.items())),
        "tau_median": tau.median() if len(tau) else np.nan,
        "share_tau_negative": float((tau < 0).mean()) if len(tau) else np.nan,
        "share_in_null_band": float(column("in_null_band").mean()) if len(ok) else np.nan,
        "share_at_tau_cap": float(column("at_tau_cap").mean()) if len(ok) else np.nan,
        "mean_p0": column("p0").mean(),
        "mean_p_star": column("p_star").mean(),
        "mean_I_q": column("I_q").mean(),
        "mean_kappa": column("kappa").mean(),
        "mean_lambda_eff": column("lambda_eff").mean(),
        "mean_return_shrinkage": column("return_shrinkage").mean(),
        "mean_covariance_shrinkage": column("covariance_shrinkage").mean(),
        "mean_cash_weight": column("cash_weight").mean(),
        "share_all_cash": float((column("cash_weight") > 1 - 1e-9).mean()) if len(ok) else np.nan,
        "mean_stocks_held": column("stocks_held").mean(),
        "mean_effective_holdings": column("effective_holdings").mean(),
        "mean_crash_penalty": column("mean_crash_penalty").mean(),
        "max_kkt_residual": column("kkt_residual").max(),
    }


def cutoff_diagnostics_frame(report: Mode3ParameterSweepReport) -> pd.DataFrame:
    """One row per (setting, cutoff): phase, success, failure reason, returns and diagnostics.

    This is the table for the paired comparison d_t = R_t(Mode 3) - R_t(equal weight)
    and for checking calibration cutoff by cutoff.
    """
    rows = []
    for case, wf_report in report.walk_forward_reports.items():
        for result in wf_report.results:
            cutoff = pd.Timestamp(result.config.cutoff)
            row = {
                "stock_count": case.stock_count, "k_months": case.k_months,
                "k_prior_months": case.k_prior_months, "B": case.B, "k_target": case.k_target,
                "lambda_risk": case.lambda_risk, "kappa_ldp": case.kappa_ldp,
                "cutoff": cutoff.date(),
                "phase": "holdout" if cutoff >= wf_report.holdout_start else "development",
                "purged": cutoff in wf_report.purged_cutoffs,
                "succeeded": result.succeeded,
                "error_type": result.error_type, "failure_reason": result.failure_reason,
                "mode3_return": result.mode3_return,
                "equal_weight_return": result.equal_weight_return,
                "return_difference": (result.mode3_return - result.equal_weight_return
                                      if result.succeeded else np.nan),
                "cash_weight": result.cash_weight,
                "cash_return": result.cash_return,
            }
            for key, value in (result.diagnostics or {}).items():
                # A model value whose name is already taken (e.g. the calibrated barrier "B"
                # versus the grid's B) is kept under "model_<name>" instead of being dropped.
                row["model_" + key if key in row else key] = value
            rows.append(row)
    return pd.DataFrame(rows)


def save_mode3_cutoff_diagnostics(report: Mode3ParameterSweepReport, path: str | Path) -> Path:
    """Write the per-cutoff table of ``cutoff_diagnostics_frame`` to a CSV file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cutoff_diagnostics_frame(report).to_csv(destination, index=False)
    return destination


def _failure_details(report: WalkForwardReport, *, development: bool) -> str:
    """Return concise per-cutoff errors so incomplete phases can be diagnosed."""
    failures = []
    for result in report.results:
        is_development = pd.Timestamp(result.config.cutoff) < report.holdout_start
        if result.succeeded or is_development != development:
            continue
        cutoff = pd.Timestamp(result.config.cutoff).date().isoformat()
        error = result.error_type or "Error"
        message = result.error_message or "No error message was recorded."
        failures.append(f"{cutoff}: {error}: {message}")
    return " | ".join(failures)


def _integers(name: str, values: Iterable[int], *, minimum: int) -> list[int]:
    result = list(values)
    if not result or any(isinstance(v, bool) or not isinstance(v, Integral) or v < minimum for v in result):
        raise ValueError(f"{name} must contain whole numbers at least {minimum}.")
    return list(dict.fromkeys(int(v) for v in result))


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive whole number.")
    return int(value)


def _numbers(name: str, values: Iterable[Real], *, minimum: float | None = None) -> list[float]:
    result = list(values)
    if not result:
        raise ValueError(f"Choose at least one value for {name}.")
    normalized = [_number(name, value) for value in result]
    if minimum is not None and any(value < minimum for value in normalized):
        raise ValueError(f"Every {name} value must be at least {minimum}.")
    return list(dict.fromkeys(normalized))


def _number(name: str, value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} values must be finite numbers.")
    return float(value)
