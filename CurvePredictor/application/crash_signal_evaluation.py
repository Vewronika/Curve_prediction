"""Out-of-sample evaluation of the Mode 3 v2 crash signal (pre-registered test).

The test plan is in TEST_PLAN_mode3_crash_signal.md.  In short:

Test A - does the crash probability forecast crashes?
    For every cutoff t the model states P_t = P(at least k_target of the N assets
    "crash" in the next K trading days).  An asset crashes when its cumulative log
    return, measured from the cutoff, touches its barrier b_i at any point in the
    next K days.  b_i is the model's own barrier at the cutoff,
    b_i = B * sigma_i / sigma_avg (B = -z * average total volatility), computed with
    the same function the model uses (prepare_real_data), from prices up to the
    cutoff only.  The realized outcome Y_t is 1 when at least k_target assets crash.
    P_t is scored with the Brier score (mean of (P_t - Y_t)^2) against
      * the calm-market forecast P0_t = binomial tail at p0 (the model with the
        stress signal switched off: the same formula with tau = 0), and
      * climatology: the share of crashes among earlier cutoffs whose outcome was
        already known at t.
Test B - does the crash module earn money?
    Paired per-cutoff returns of the run with the crash module (systemic penalty)
    minus the run without it (kappa_ldp = 0, rate cap 0), and versus equal weight.

No price after a cutoff is used to build anything that is dated at that cutoff.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from data_acess.math_adapter import df_to_math_inputs
from method.algorithm_mode3_v2 import binomial_tail_probability, prepare_real_data

TRADING_DAYS_PER_MONTH = 21


def usable_cutoffs(cutoffs: pd.DataFrame) -> pd.DataFrame:
    """Cutoffs that ran successfully and were not purged at the development/holdout boundary."""
    table = cutoffs.copy()
    table["cutoff"] = pd.to_datetime(table["cutoff"])
    keep = table["succeeded"].astype(bool)
    if "purged" in table.columns:
        keep &= ~table["purged"].astype(bool)
    return table.loc[keep].sort_values("cutoff").reset_index(drop=True)


def realized_crash_table(
    prices: pd.DataFrame,
    cutoffs: pd.DataFrame,
    *,
    barrier_sigma_multiple: float,
) -> pd.DataFrame:
    """One row per usable cutoff: the model's barriers at the cutoff and what happened next.

    ``prices`` must be the panel the sweep used (first N tickers, in the same order).
    Window lengths K_prior, K and the crash target come from the cutoff table.
    """
    table = usable_cutoffs(cutoffs)
    panel = prices.copy()
    panel.index = pd.to_datetime(panel.index)
    rows = []
    for _, row in table.iterrows():
        n = int(row["stock_count"])
        kp = int(row["k_prior_months"]) * TRADING_DAYS_PER_MONTH
        k = int(row["k_months"]) * TRADING_DAYS_PER_MONTH
        k_target = int(row["k_target"])
        # The drift rule the model used (empty = the original prior-window estimate).
        drift = row.get("calibration_drift_per_step", np.nan)
        drift = None if drift is None or pd.isna(drift) else float(drift)
        assets = panel.iloc[:, :n]
        if row["cutoff"] not in assets.index:
            raise ValueError(f"Cutoff {row['cutoff'].date()} is not in the price index.")
        pos = int(assets.index.get_loc(row["cutoff"]))
        if pos < kp + k:
            raise ValueError(f"Not enough history before cutoff {row['cutoff'].date()}.")

        # Barriers from information up to the cutoff only (same code path as the model).
        prior, active, _ = df_to_math_inputs(assets.iloc[pos - kp - k: pos + 1], kp, k)
        real = prepare_real_data(prior, active, n, kp, k, -0.10,
                                 barrier_sigma_multiple=barrier_sigma_multiple, drift_per_step=drift)
        barriers = real["B"] * real["sigma_hat"] / real["sigma_avg"]

        future = assets.iloc[pos: pos + k + 1].to_numpy(dtype=float)
        complete = future.shape[0] == k + 1 and np.isfinite(future).all() and (future > 0).all()
        if complete:
            path = np.log(future / future[0])           # cumulative log return from the cutoff
            crashed = path.min(axis=0) <= barriers
            count = int(crashed.sum())
            outcome: float = float(count >= k_target)
            end = assets.index[pos + k]
            market = float(np.mean(future[-1] / future[0]) - 1.0)
        else:
            count, outcome, end, market = -1, np.nan, pd.NaT, np.nan
        rows.append({
            "cutoff": row["cutoff"],
            "recomputed_B": float(real["B"]),
            "realized_crash_count": count,
            "realized_systemic_crash": outcome,
            "outcome_end": end,
            "realized_equal_weight_return_K": market,
        })
    return pd.DataFrame(rows)


def build_forecast_table(cutoffs: pd.DataFrame, realized: pd.DataFrame, *, burn_in: int = 8) -> pd.DataFrame:
    """Join the model forecast, the two benchmark forecasts and the realized outcome.

    Rows before ``burn_in`` known outcomes are marked ``scored = False`` (climatology
    needs some history); they are left out of every score so all forecasts are
    compared on the same cutoffs.
    """
    table = usable_cutoffs(cutoffs).merge(realized, on="cutoff", how="inner", validate="one_to_one")
    table = table.dropna(subset=["realized_systemic_crash"]).reset_index(drop=True)
    table["model_forecast"] = pd.to_numeric(table["crash_probability"], errors="coerce")
    table["calm_forecast"] = [
        binomial_tail_probability(int(kt), int(n), float(p0))
        for kt, n, p0 in zip(table["k_target"], table["stock_count"], table["p0"])
    ]
    table["flagged"] = pd.to_numeric(table["tau"], errors="coerce") < 0

    climatology, known_counts = [], []
    for cutoff in table["cutoff"]:
        known = table.loc[table["outcome_end"] <= cutoff, "realized_systemic_crash"]
        known_counts.append(len(known))
        climatology.append(float(known.mean()) if len(known) else np.nan)
    table["climatology_forecast"] = climatology
    table["known_outcomes"] = known_counts
    table["scored"] = table["known_outcomes"] >= burn_in
    return table


def _one_sided_paired(difference: pd.Series) -> dict[str, float]:
    """Mean of a paired difference, its t statistic and the one-sided p-value for mean < 0."""
    d = pd.to_numeric(difference, errors="coerce").dropna()
    n = len(d)
    if n < 2:
        return {"n": n, "mean": float(d.mean()) if n else np.nan, "t": np.nan, "p_one_sided": np.nan}
    sd = float(d.std(ddof=1))
    if sd == 0.0:
        return {"n": n, "mean": float(d.mean()), "t": np.nan, "p_one_sided": np.nan}
    t = float(d.mean()) / (sd / math.sqrt(n))
    return {"n": n, "mean": float(d.mean()), "t": t, "p_one_sided": float(stats.t.cdf(t, df=n - 1))}


def forecast_scores(table: pd.DataFrame) -> dict[str, Any]:
    """Test A on the scored rows: Brier scores, skill and the flagged-versus-not crash rates."""
    scored = table.loc[table["scored"]]
    y = scored["realized_systemic_crash"].astype(float)
    result: dict[str, Any] = {"cutoffs_scored": len(scored), "crashes": int(y.sum()),
                              "base_rate": float(y.mean()) if len(y) else np.nan}
    loss = {}
    for name in ("model", "calm", "climatology"):
        loss[name] = (scored[f"{name}_forecast"].astype(float) - y) ** 2
        result[f"brier_{name}"] = float(loss[name].mean()) if len(y) else np.nan
        result[f"mean_forecast_{name}"] = float(scored[f"{name}_forecast"].mean()) if len(y) else np.nan
    for benchmark in ("calm", "climatology"):
        base = result[f"brier_{benchmark}"]
        result[f"skill_vs_{benchmark}"] = 1.0 - result["brier_model"] / base if base else np.nan
        # Negative mean loss difference = the model is better; p is for "model better".
        test = _one_sided_paired(loss["model"] - loss[benchmark])
        result[f"loss_diff_vs_{benchmark}"] = test["mean"]
        result[f"t_vs_{benchmark}"] = test["t"]
        result[f"p_model_better_than_{benchmark}"] = test["p_one_sided"]

    flagged = scored["flagged"].astype(bool)
    hits = int(y[flagged].sum())
    misses = int(y[~flagged].sum())
    result.update({
        "flagged_cutoffs": int(flagged.sum()),
        "crash_rate_when_flagged": float(y[flagged].mean()) if flagged.any() else np.nan,
        "crash_rate_when_not_flagged": float(y[~flagged].mean()) if (~flagged).any() else np.nan,
        "crashes_caught": hits,
        "crashes_missed": misses,
        "false_alarms": int(flagged.sum()) - hits,
    })
    contingency = [[hits, int(flagged.sum()) - hits], [misses, int((~flagged).sum()) - misses]]
    result["fisher_p_flag_raises_crash_rate"] = float(
        stats.fisher_exact(contingency, alternative="greater").pvalue) if len(y) else np.nan
    return result


def compare_runs(with_crash: pd.DataFrame, without_crash: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Test B: paired per-cutoff returns, crash module on versus off, and versus equal weight."""
    columns = ["cutoff", "phase", "tau", "cash_weight", "mode3_return", "equal_weight_return"]
    with_table = usable_cutoffs(with_crash)
    if "cash_return" in with_table.columns:
        columns.append("cash_return")              # T-bill return of the period (absent in old files)
    on = with_table[columns]
    off = usable_cutoffs(without_crash)[["cutoff", "cash_weight", "mode3_return"]]
    paired = on.merge(off, on="cutoff", how="inner", suffixes=("_on", "_off"), validate="one_to_one")
    paired = paired.rename(columns={"mode3_return_on": "return_on", "mode3_return_off": "return_off"})
    paired["flagged"] = pd.to_numeric(paired["tau"], errors="coerce") < 0
    paired["on_minus_off"] = paired["return_on"] - paired["return_off"]
    paired["on_minus_equal_weight"] = paired["return_on"] - paired["equal_weight_return"]
    paired["off_minus_equal_weight"] = paired["return_off"] - paired["equal_weight_return"]

    summary: dict[str, Any] = {"paired_cutoffs": len(paired)}
    for column in ("on_minus_off", "on_minus_equal_weight", "off_minus_equal_weight"):
        # p for "first one is better" = one-sided test of the reversed difference.
        test = _one_sided_paired(-paired[column])
        summary[f"{column}_mean"] = -test["mean"]
        summary[f"{column}_t"] = -test["t"] if not math.isnan(test["t"]) else np.nan
        summary[f"{column}_p_first_better"] = test["p_one_sided"]
        summary[f"{column}_wins"] = int((paired[column] > 0).sum())
    stress = paired.loc[paired["flagged"]]
    summary["flagged_cutoffs"] = len(stress)
    summary["flagged_on_minus_off_mean"] = float(stress["on_minus_off"].mean()) if len(stress) else np.nan
    summary["flagged_extra_cash_mean"] = (float((stress["cash_weight_on"] - stress["cash_weight_off"]).mean())
                                          if len(stress) else np.nan)
    for name, column in (("on", "return_on"), ("off", "return_off"), ("equal_weight", "equal_weight_return")):
        wealth = (1.0 + paired[column]).cumprod()
        summary[f"{name}_compounded"] = float(wealth.iloc[-1] - 1.0) if len(wealth) else np.nan
        summary[f"{name}_worst_period"] = float(paired[column].min()) if len(paired) else np.nan
        # Drawdown measured at cutoff dates only (one point per holding period).
        summary[f"{name}_max_drawdown_at_cutoffs"] = (float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())
                                                      if len(wealth) else np.nan)
    return paired, summary


def sharpe_difference_test(a: pd.Series, b: pd.Series) -> dict[str, float]:
    """Jobson-Korkie test with Memmel's (2003) correction: is the Sharpe ratio of a above b's?

    Uses per-period returns of the same periods (paired); pass EXCESS returns (minus the
    T-bill return) when they are known.  Returns both per-period Sharpe ratios, the z
    statistic and the one-sided p-value for "a is higher".
    """
    frame = pd.concat([pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")], axis=1).dropna()
    n = len(frame)
    if n < 3:
        return {"sharpe_a": np.nan, "sharpe_b": np.nan, "z": np.nan, "p_a_higher": np.nan}
    x, y = frame.iloc[:, 0], frame.iloc[:, 1]
    sa, sb = float(x.mean() / x.std(ddof=1)), float(y.mean() / y.std(ddof=1))
    rho = float(np.corrcoef(x, y)[0, 1])
    variance = (2.0 - 2.0 * rho + 0.5 * (sa ** 2 + sb ** 2 - 2.0 * sa * sb * rho ** 2)) / n
    z = (sa - sb) / math.sqrt(variance) if variance > 0 else np.nan
    return {"sharpe_a": sa, "sharpe_b": sb, "z": z,
            "p_a_higher": float(1.0 - stats.norm.cdf(z)) if not math.isnan(z) else np.nan}


def risk_comparison(paired: pd.DataFrame, *, periods_per_year: float) -> dict[str, Any]:
    """Test C: return, volatility, Sharpe ratio and drawdown of each strategy (annualized).

    When the table has the period's T-bill return (column ``cash_return``, written by runs
    with --cash-rate tbill) the Sharpe ratios use excess returns; otherwise rf = 0.
    """
    rf = (pd.to_numeric(paired["cash_return"], errors="coerce").fillna(0.0)
          if "cash_return" in paired.columns else pd.Series(0.0, index=paired.index))
    has_rf = "cash_return" in paired.columns and bool((rf != 0.0).any())
    result: dict[str, Any] = {"periods_per_year": periods_per_year, "sharpe_uses_tbill": has_rf,
                              "tbill_annual_return": float((1.0 + rf).prod() ** (periods_per_year / len(rf)) - 1.0)
                              if len(rf) else np.nan}
    for name, column in (("on", "return_on"), ("off", "return_off"), ("equal_weight", "equal_weight_return")):
        r = pd.to_numeric(paired[column], errors="coerce").dropna()
        result[f"{name}_annual_return"] = float((1.0 + r).prod() ** (periods_per_year / len(r)) - 1.0) if len(r) else np.nan
        result[f"{name}_annual_volatility"] = float(r.std(ddof=1) * math.sqrt(periods_per_year)) if len(r) > 1 else np.nan
        excess = r - rf.reindex(r.index)
        result[f"{name}_sharpe_annual"] = (float(excess.mean() / excess.std(ddof=1) * math.sqrt(periods_per_year))
                                           if len(r) > 1 else np.nan)
    for name, column in (("on", "return_on"), ("off", "return_off")):
        test = sharpe_difference_test(paired[column] - rf, paired["equal_weight_return"] - rf)
        result[f"{name}_vs_equal_weight_sharpe_z"] = test["z"]
        result[f"{name}_vs_equal_weight_sharpe_p"] = test["p_a_higher"]
    return result
