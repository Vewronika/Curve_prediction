"""Compare the market-level options of the v2 expected-return step by forecast accuracy.

The question: which estimate of next-period returns is closest to what really
happened?  Portfolio backtest returns are too noisy for this (21 cutoffs), so the
options are compared on forecast errors instead.

Test 1 (index_forecast_table): one stock index with a long history (default the
S&P 500 total-return index, no survivorship problem).  Each non-overlapping
period gives one forecast per method and one realized return.

Test 2 (stock_forecast_table): the stocks and cutoffs of the Mode 3 sweep.  Each
cutoff gives one forecast per stock and method.  The error is split exactly into
  market part:          mean_i realized - mean_i forecast           (the level)
  cross-sectional part: deviations of realized and forecast from their means
with  mean_i error_i^2 = market^2 + mean_i cross_i^2.

The deciding criterion (fixed before running): lower mean squared forecast error.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

from method.algorithm_mode3_v2 import (
    DEFAULT_ANCHOR_ANNUAL_RETURN,
    DEFAULT_ANCHOR_UNCERTAINTY,
    RETURN_TARGETS,
    TRADING_DAYS_PER_YEAR,
    expected_returns,
    return_forecast_inputs,
)

INDEX_METHODS = ("cross_mean", "recent_mean", "historical_mean", "zero", "anchor", "bayes")


def index_forecast_table(prices: pd.Series, *, k_prior: int, k: int, horizon: int,
                         anchor_annual_return: float = DEFAULT_ANCHOR_ANNUAL_RETURN,
                         anchor_uncertainty: float = DEFAULT_ANCHOR_UNCERTAINTY) -> pd.DataFrame:
    """One row per non-overlapping period of one index: forecasts and the realized return.

    Forecasts of the simple return over ``horizon`` days, made at cutoff t:
      cross_mean       exp(m + V/2) - 1, m = H * mean daily log-return of the prior window
                       [t-k-k_prior, t-k] (what v2 option (a) does for the market level)
      recent_mean      the same with the most recent k_prior days [t-k_prior, t] (extra check)
      historical_mean  the same with every day from the start of the data to t (no look-ahead)
      zero             exp(V/2) - 1
      anchor           (1 + A)^(H/252) - 1
      bayes            exp(w m + (1-w)(log anchor - V/2) + V/2) - 1, w as in expected_returns
    V = H * daily variance of the active window [t-k, t].
    """
    series = pd.Series(prices, dtype=float).dropna()
    if (series <= 0).any():
        raise ValueError("Index prices must be positive.")
    for name, value in (("k_prior", k_prior), ("k", k), ("horizon", horizon)):
        if not isinstance(value, (int, np.integer)) or value < 2:
            raise ValueError(f"{name} must be a whole number of at least 2.")
    log_p = np.log(series.to_numpy())
    x = np.diff(log_p)
    H = int(horizon)
    log_anchor = H / TRADING_DAYS_PER_YEAR * math.log1p(anchor_annual_return)
    tau_h2 = (anchor_uncertainty * H / TRADING_DAYS_PER_YEAR) ** 2
    rows = []
    t = k_prior + k
    while t + H < len(log_p):
        prior_x = x[t - k - k_prior:t - k]
        active_x = x[t - k:t]
        V = H * float(active_x.var())
        m_prior = H * float(prior_x.mean())
        se2 = H * H * float(prior_x.var()) / k_prior
        w = tau_h2 / (tau_h2 + se2) if tau_h2 > 0.0 else 0.0
        forecasts = {
            "cross_mean": m_prior,
            "recent_mean": H * float(x[t - k_prior:t].mean()),
            "historical_mean": H * float(x[:t].mean()),
            "zero": 0.0,
            "bayes": w * m_prior + (1.0 - w) * (log_anchor - 0.5 * V),
        }
        row = {"cutoff": series.index[t], "realized": math.exp(log_p[t + H] - log_p[t]) - 1.0,
               "bayes_weight": w}
        row.update({name: math.exp(level + 0.5 * V) - 1.0 for name, level in forecasts.items()})
        row["anchor"] = math.expm1(log_anchor)
        rows.append(row)
        t += H
    if not rows:
        raise ValueError("The index history is too short for even one period.")
    return pd.DataFrame(rows)[["cutoff", "realized", *INDEX_METHODS, "bayes_weight"]]


def forecast_error_summary(table: pd.DataFrame, methods: Iterable[str], *, baseline: str = "anchor",
                           realized: str = "realized") -> pd.DataFrame:
    """Mean squared error per method, and a paired comparison with ``baseline``.

    r2_vs_baseline = 1 - SSE(method) / SSE(baseline): above 0 means the method
    forecasts better than the baseline.  t_vs_baseline is the t-statistic of the
    per-period difference of squared errors (method - baseline); negative = better.
    """
    methods = list(methods)
    errors = {name: (table[realized] - table[name]).to_numpy(dtype=float) for name in methods}
    base = errors[baseline] ** 2
    rows = []
    for name in methods:
        sq = errors[name] ** 2
        diff = sq - base
        n = len(diff)
        sd = float(diff.std(ddof=1)) if n > 1 else math.nan
        rows.append({
            "method": name,
            "periods": n,
            "mean_error": float(errors[name].mean()),
            "rmse": math.sqrt(float(sq.mean())),
            "mse": float(sq.mean()),
            "r2_vs_" + baseline: 1.0 - float(sq.sum()) / float(base.sum()) if base.sum() > 0 else math.nan,
            "t_vs_" + baseline: (float(diff.mean()) / (sd / math.sqrt(n))) if sd and sd > 0 else math.nan,
        })
    return pd.DataFrame(rows)


def stock_forecast_table(prices: pd.DataFrame, cutoffs: Iterable, *, k_prior: int, k: int, horizon: int,
                         targets: Iterable[str] = RETURN_TARGETS, return_shrinkage="estimated",
                         anchor_annual_return: float = DEFAULT_ANCHOR_ANNUAL_RETURN,
                         anchor_uncertainty: float = DEFAULT_ANCHOR_UNCERTAINTY) -> pd.DataFrame:
    """One row per (cutoff, stock): realized return over the horizon and r_hat per target.

    The windows are the ones the backtest gives the model: prior = rows
    [c-k-k_prior, c-k], active = rows [c-k, c], realized = P[c+H] / P[c] - 1.
    """
    panel = prices.apply(pd.to_numeric, errors="coerce")
    targets = list(targets)
    values = panel.to_numpy(dtype=float)
    rows = []
    for cutoff in cutoffs:
        c = panel.index.get_loc(pd.Timestamp(cutoff))
        if c - k - k_prior < 0 or c + horizon >= len(panel):
            raise ValueError(f"Not enough rows around cutoff {pd.Timestamp(cutoff).date()}.")
        window = panel.iloc[c - k - k_prior:c + horizon + 1].to_numpy(dtype=float)
        if not np.isfinite(window).all() or (window <= 0).any():
            raise ValueError(f"Missing or non-positive prices around cutoff {pd.Timestamp(cutoff).date()}.")
        prior = values[c - k - k_prior:c - k + 1].T
        active = values[c - k:c + 1].T
        inputs = return_forecast_inputs(prior, active, k_prior, horizon)
        realized = values[c + horizon] / values[c] - 1.0
        forecasts = {}
        weights = {}
        for target in targets:
            r_hat, _, info = expected_returns(
                inputs["m"], inputs["V_h"], inputs["v_bar"], inputs["market_se2"], horizon, target=target,
                shrinkage=return_shrinkage, anchor_annual_return=anchor_annual_return,
                anchor_uncertainty=anchor_uncertainty)
            forecasts[target] = r_hat
            weights[target] = info["market_level_weight"]
        for i, ticker in enumerate(panel.columns):
            row = {"cutoff": panel.index[c], "ticker": ticker, "realized": realized[i]}
            row.update({target: forecasts[target][i] for target in targets})
            row["bayes_weight"] = weights.get("bayes", math.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def stock_error_decomposition(table: pd.DataFrame, targets: Iterable[str], *,
                              baseline: str = "cross_mean") -> pd.DataFrame:
    """Per target: market and cross-sectional parts of the mean squared error.

    total_mse = market_mse + cross_mse (exactly).  The market part has one value
    per cutoff, so t_market_vs_baseline is a paired t-test over cutoffs.
    """
    targets = list(targets)
    per_cutoff = {}
    for target in targets:
        frame = table[["cutoff", "realized", target]].copy()
        frame["error"] = frame["realized"] - frame[target]
        grouped = frame.groupby("cutoff")
        market = grouped["error"].mean()
        total = grouped["error"].apply(lambda e: float(np.mean(e ** 2)))
        rank_ic = grouped.apply(lambda g: g["realized"].rank().corr(g[target].rank()), include_groups=False)
        per_cutoff[target] = pd.DataFrame({"market": market, "total": total, "rank_ic": rank_ic})
    base = per_cutoff[baseline]["market"] ** 2
    rows = []
    for target in targets:
        pc = per_cutoff[target]
        market_mse = float((pc["market"] ** 2).mean())
        total_mse = float(pc["total"].mean())
        diff = (pc["market"] ** 2 - base).to_numpy()
        n = len(diff)
        sd = float(diff.std(ddof=1)) if n > 1 else math.nan
        rows.append({
            "target": target,
            "cutoffs": n,
            "total_mse": total_mse,
            "market_mse": market_mse,
            "cross_mse": total_mse - market_mse,
            "mean_market_error": float(pc["market"].mean()),
            "mean_rank_ic": float(pc["rank_ic"].mean()),
            "t_market_vs_" + baseline: (float(diff.mean()) / (sd / math.sqrt(n))) if sd and sd > 0 else math.nan,
        })
    return pd.DataFrame(rows)
