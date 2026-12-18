"""Model inputs that mean the same thing for any portfolio and setup.

The research history tables mix portfolios of 4 to 95 assets, windows of
different lengths, barriers from -5% to -50%, and daily or weekly data. To
learn one model from all of them, the inputs are made scale-free: for example
the barrier is measured in units of the assets' own volatility over the
horizon (``barrier_z``), and returns are measured relative to the barrier.

Two entry points produce the same columns:

* :func:`model_features` for rows of a history table (training, backtests);
* :func:`run_feature_row` for one live run from its price panel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from machine_learning.dataset import window_features
from machine_learning.history_dataset import INTERVALS, market_features

# Market and setup features used by the ML models (not the algorithm outputs).
FEATURE_COLUMNS = [
    "q",
    "log_n",
    "log_horizon_days",
    "step_days",
    "prior_window_ratio",
    "barrier",
    "barrier_z",
    "prior_barrier_z",
    "market_barrier_z",
    "volatility_ratio",
    "active_return_rel",
    "active_dispersion_rel",
    "min_residual_rel",
    "drawdown_rel",
    "prior_drift_rel",
    "market_return_rel",
    "market_drawdown_rel",
    "active_fraction_below_barrier",
    "share_assets_down",
    "mean_pairwise_correlation",
]

# The few context features the meta-model sees next to the model probabilities.
CONTEXT_COLUMNS = ["q", "log_n", "log_horizon_days", "barrier_z", "market_barrier_z", "mean_pairwise_correlation"]

# Raw columns of a history table that the features are made from.
RAW_COLUMNS = [
    "k_prior", "k_active", "horizon", "b_percent", "k_target", "N", "q",
    "prior_mean_return", "prior_return_dispersion", "prior_mean_volatility",
    "active_mean_return", "active_return_dispersion", "active_mean_volatility",
    "active_mean_min_residual", "active_mean_drawdown", "active_fraction_below_barrier",
    "market_return", "market_volatility", "market_drawdown", "mean_pairwise_correlation",
    "share_assets_down",
]

_TINY = 1e-9


def model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Scale-free model inputs for history-table rows (same index as ``frame``)."""
    missing = [c for c in RAW_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"The table is missing columns needed for the ML features: {missing}")
    f = frame
    step_days = f["step_days"].astype(float) if "step_days" in f else pd.Series(1.0, index=f.index)
    horizon = f["horizon"].astype(float)
    barrier = f["b_percent"].astype(float) / 100.0
    size = barrier.abs().clip(lower=_TINY)
    root_h = np.sqrt(horizon)
    asset_vol = (f["active_mean_volatility"] * root_h).clip(lower=_TINY)
    prior_vol = (f["prior_mean_volatility"] * root_h).clip(lower=_TINY)
    market_vol = (f["market_volatility"] * root_h).clip(lower=_TINY)

    out = pd.DataFrame(index=f.index)
    out["q"] = f["k_target"].astype(float) / f["N"].astype(float)
    out["log_n"] = np.log(f["N"].astype(float))
    out["log_horizon_days"] = np.log(horizon * step_days)
    out["step_days"] = step_days
    out["prior_window_ratio"] = f["k_prior"].astype(float) / f["k_active"].astype(float)
    out["barrier"] = barrier
    out["barrier_z"] = barrier / asset_vol
    out["prior_barrier_z"] = barrier / prior_vol
    out["market_barrier_z"] = barrier / market_vol
    out["volatility_ratio"] = f["active_mean_volatility"] / f["prior_mean_volatility"].clip(lower=_TINY)
    out["active_return_rel"] = f["active_mean_return"] / size
    out["active_dispersion_rel"] = f["active_return_dispersion"] / size
    out["min_residual_rel"] = f["active_mean_min_residual"] / size
    out["drawdown_rel"] = f["active_mean_drawdown"] / size
    out["prior_drift_rel"] = f["prior_mean_return"] * horizon / size
    out["market_return_rel"] = f["market_return"] / size
    out["market_drawdown_rel"] = f["market_drawdown"] / size
    out["active_fraction_below_barrier"] = f["active_fraction_below_barrier"].astype(float)
    out["share_assets_down"] = f["share_assets_down"].astype(float)
    out["mean_pairwise_correlation"] = f["mean_pairwise_correlation"].astype(float).fillna(0.0)
    # Extreme ratios (a nearly flat window) would dominate scaled models; clip them.
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e3, 1e3)[FEATURE_COLUMNS]


def run_feature_row(
    prices: pd.DataFrame,
    *,
    k_prior: int,
    k: int,
    k_target: int,
    b_percent: float,
    interval: str = "1d",
) -> pd.DataFrame:
    """One history-table-style row for a live run (raw columns, setup and features).

    The windows are taken from the last ``k_prior + k + 1`` prices exactly as
    the history builder does at a cutoff, so a live run and a table row on
    the same date give the same features.
    """
    needed = k_prior + k + 1
    if len(prices) < needed:
        raise ValueError(f"{needed} price rows are needed; the run has {len(prices)}.")
    matrix = prices.iloc[-needed:].to_numpy(dtype=float)
    prior = matrix[: k_prior + 1]
    active = matrix[k_prior:]
    n_assets = matrix.shape[1]
    step_days = INTERVALS.get(interval, 1.0 / 7.0 if interval == "1h" else 1.0)
    raw = {
        "k_prior": k_prior, "k_active": k, "horizon": k, "b_percent": float(b_percent),
        "k_target": k_target, "N": n_assets, "q": k_target / n_assets, "step_days": step_days,
        **window_features(prior, active, b_percent / 100.0),
        **market_features(active),
    }
    return pd.DataFrame([raw], index=pd.DatetimeIndex([prices.index[-1]], name="cutoff"))


def logit(probability, eps: float = 1e-9):
    """Log-odds with clipping, so probabilities of exactly 0 or 1 stay finite."""
    p = np.clip(np.asarray(probability, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def setup_range(frame: pd.DataFrame) -> dict:
    """The range of setups a model was trained on (to warn about extrapolation)."""
    def span(column):
        values = frame[column].astype(float)
        return [float(values.min()), float(values.max())]
    intervals = sorted(frame["interval"].unique()) if "interval" in frame else ["1d"]
    return {
        "N": span("N"), "K": span("k_active"), "K_prior": span("k_prior"),
        "B": span("b_percent"), "q": span("q"), "intervals": [str(i) for i in intervals],
    }


def outside_training_range(row: dict, trained: dict) -> list[str]:
    """Plain-language notes where a run lies outside the training range."""
    notes = []
    interval = row.get("interval", "1d")
    if trained.get("intervals") and interval not in trained["intervals"]:
        names = {"1d": "daily", "1wk": "weekly", "1h": "hourly"}
        notes.append(
            f"The models were trained on {', '.join(names.get(i, i) for i in trained['intervals'])} data, "
            f"not {names.get(interval, interval)}."
        )
    labels = {"N": "portfolio size N", "K": "window K", "K_prior": "prior window K_prior", "B": "barrier B", "q": "share k/N"}
    for key, label in labels.items():
        if key not in trained or key not in row:
            continue
        low, high = trained[key]
        value = float(row[key])
        if value < low - 1e-9 or value > high + 1e-9:
            shown = (lambda v: f"{v:g}%") if key == "B" else (lambda v: f"{v:.2f}" if key == "q" else f"{v:g}")
            notes.append(f"{label} = {shown(value)} is outside the training range {shown(low)} to {shown(high)}.")
    return notes


__all__ = [
    "CONTEXT_COLUMNS", "FEATURE_COLUMNS", "RAW_COLUMNS", "logit", "model_features",
    "outside_training_range", "run_feature_row", "setup_range",
]
