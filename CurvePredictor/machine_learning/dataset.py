"""Leakage-aware examples for the algorithm's drift-adjusted crash event.

Each row represents a historical prediction cutoff. Features use prices up to
that cutoff; the binary label uses only the following ``horizon`` observations.
The barrier is in the same decimal log-return scale passed to the current
algorithm (for example, ``-20`` percent is ``-0.20``).
"""
from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def build_labeled_examples(
    prices: pd.DataFrame,
    *,
    k_prior: int,
    k_active: int,
    horizon: int,
    k_target: int,
    b_percent: float,
    stride: int = 1,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build rolling, parameterized features and future event labels.

    ``k_prior`` and ``k_active`` are the two historical windows used by the
    current application. They share their boundary observation, as in
    ``data_acess.math_adapter``. ``horizon`` is the number of observations after
    the cutoff over which the label is measured; it defaults to ``k_active``
    at the caller's discretion but can differ.

    An asset crosses the barrier when its future cumulative log return,
    adjusted by the per-step drift estimated from the prior window, reaches
    ``b_percent / 100`` or lower at any point in the horizon. The row label is
    one when at least ``k_target`` assets cross.
    """
    _positive_integer("k_prior", k_prior)
    _positive_integer("k_active", k_active)
    _positive_integer("horizon", horizon)
    _positive_integer("stride", stride)

    if isinstance(k_target, bool) or not isinstance(k_target, Integral):
        raise ValueError("k_target must be a whole number.")
    n_assets = prices.shape[1]
    if not 1 <= int(k_target) <= n_assets:
        raise ValueError(f"k_target must be between 1 and N={n_assets}.")
    if isinstance(b_percent, bool) or not isinstance(b_percent, Real):
        raise ValueError("b_percent must be a finite number between -100 and 0.")
    b_percent = float(b_percent)
    if not np.isfinite(b_percent) or not -100 <= b_percent <= 0:
        raise ValueError("b_percent must be a finite number between -100 and 0.")

    matrix = _validate_prices(prices)
    barrier = b_percent / 100.0
    first_cutoff = k_prior + k_active
    last_cutoff = len(matrix) - horizon - 1
    if last_cutoff < first_cutoff:
        raise ValueError(
            "Not enough observations for the historical windows and future horizon."
        )

    feature_rows: list[dict[str, float]] = []
    labels: list[int] = []
    cutoffs: list[pd.Timestamp] = []

    for cutoff in range(first_cutoff, last_cutoff + 1, stride):
        prior_start = cutoff - k_active - k_prior
        active_start = cutoff - k_active
        prior = matrix[prior_start : active_start + 1]
        active = matrix[active_start : cutoff + 1]

        prior_returns = np.diff(np.log(prior), axis=0)
        drift = np.log(prior[-1] / prior[0]) / k_prior
        active_log_returns = np.log(active / active[0])
        steps = np.arange(k_active + 1, dtype=float)[:, None]
        active_residuals = active_log_returns - steps * drift[None, :]
        active_increments = np.diff(active_residuals, axis=0)

        future = matrix[cutoff + 1 : cutoff + horizon + 1]
        future_log_returns = np.log(future / matrix[cutoff])
        future_steps = np.arange(1, horizon + 1, dtype=float)[:, None]
        future_residuals = future_log_returns - future_steps * drift[None, :]
        asset_crossings = np.min(future_residuals, axis=0) <= barrier

        prior_volatility = np.std(prior_returns, axis=0, ddof=0)
        active_volatility = np.std(active_increments, axis=0, ddof=0)
        active_min = np.min(active_residuals, axis=0)
        active_peak = np.maximum.accumulate(active_log_returns, axis=0)
        active_drawdown = np.min(active_log_returns - active_peak, axis=0)
        active_total_return = active_log_returns[-1]

        row = {
            "k_prior": float(k_prior),
            "k_active": float(k_active),
            "horizon": float(horizon),
            "b_percent": b_percent,
            "k_target": float(k_target),
            "N": float(n_assets),
            "prior_mean_return": float(np.mean(drift)),
            "prior_return_dispersion": float(np.std(drift)),
            "prior_mean_volatility": float(np.mean(prior_volatility)),
            "active_mean_return": float(np.mean(active_total_return)),
            "active_return_dispersion": float(np.std(active_total_return)),
            "active_mean_volatility": float(np.mean(active_volatility)),
            "active_mean_min_residual": float(np.mean(active_min)),
            "active_mean_drawdown": float(np.mean(active_drawdown)),
            "active_fraction_below_barrier": float(np.mean(active_min <= barrier)),
        }
        feature_rows.append(row)
        labels.append(int(np.count_nonzero(asset_crossings) >= int(k_target)))
        cutoffs.append(prices.index[cutoff])

    X = pd.DataFrame(feature_rows, index=pd.DatetimeIndex(cutoffs, name="cutoff"))
    y = pd.Series(labels, index=X.index, name="systemic_crash")
    return X, y


def build_parameter_grid_examples(
    prices: pd.DataFrame,
    *,
    window_triples: Iterable[Sequence[int]] = ((30, 30, 30),),
    b_percents: Iterable[float] = (-10.0, -20.0, -30.0),
    target_fractions: Iterable[float] = (0.05, 0.10, 0.20),
    stride: int = 1,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build one combined dataset across a grid of run configurations.

    Each window triple is ``(k_prior, k_active, horizon)``. For every triple,
    barrier, and target fraction, this calls :func:`build_labeled_examples` on
    the same historical price panel. The systemic count threshold is
    ``ceil(target_fraction * N)``, with a floor of 3 to match the current app's
    minimum systemic threshold. Duplicate configurations caused by rounding
    are emitted only once.

    The result uses a ``(cutoff, config_id)`` MultiIndex. Keep all rows sharing
    a cutoff in the same chronological split; the rows are related because
    they share the same market history. Configuration values remain ordinary
    feature columns in ``X``.
    """
    if isinstance(stride, bool) or not isinstance(stride, Integral) or stride < 1:
        raise ValueError("stride must be a whole number of at least 1.")

    try:
        windows = [tuple(triple) for triple in window_triples]
    except TypeError as exc:
        raise ValueError("Each window configuration must contain three values.") from exc
    if not windows:
        raise ValueError("Choose at least one window configuration.")
    for triple in windows:
        if len(triple) != 3:
            raise ValueError("Each window configuration must be (k_prior, k_active, horizon).")
        for name, value in zip(("k_prior", "k_active", "horizon"), triple):
            _positive_integer(name, value)

    barriers = list(b_percents)
    fractions = list(target_fractions)
    if not barriers or not fractions:
        raise ValueError("Choose at least one barrier and target fraction.")
    for fraction in fractions:
        if isinstance(fraction, bool) or not isinstance(fraction, Real):
            raise ValueError("Target fractions must be finite numbers in (0, 1].")
        if not np.isfinite(float(fraction)) or not 0 < float(fraction) <= 1:
            raise ValueError("Target fractions must be finite numbers in (0, 1].")

    n_assets = prices.shape[1]
    if n_assets < 3:
        raise ValueError("At least 3 assets are required for the systemic event grid.")

    configurations: list[tuple[int, int, int, float, int]] = []
    seen: set[tuple[int, int, int, float, int]] = set()
    for k_prior, k_active, horizon in windows:
        for b_percent in barriers:
            for fraction in fractions:
                k_target = max(3, math.ceil(float(fraction) * n_assets))
                if k_target > n_assets:
                    raise ValueError(
                        f"Target fraction {fraction} requires k_target={k_target}, "
                        f"but N={n_assets}."
                    )
                config = (int(k_prior), int(k_active), int(horizon), float(b_percent), k_target)
                if config not in seen:
                    configurations.append(config)
                    seen.add(config)

    feature_frames: list[pd.DataFrame] = []
    label_frames: list[pd.Series] = []
    for config_number, (k_prior, k_active, horizon, b_percent, k_target) in enumerate(
        configurations, start=1
    ):
        X_config, y_config = build_labeled_examples(
            prices,
            k_prior=k_prior,
            k_active=k_active,
            horizon=horizon,
            k_target=k_target,
            b_percent=b_percent,
            stride=int(stride),
        )
        config_id = f"config_{config_number:03d}"
        X_config.index = pd.MultiIndex.from_arrays(
            [X_config.index, [config_id] * len(X_config)], names=("cutoff", "config_id")
        )
        y_config.index = X_config.index
        feature_frames.append(X_config)
        label_frames.append(y_config)

    return pd.concat(feature_frames), pd.concat(label_frames)


def build_prediction_features(
    prices: pd.DataFrame,
    *,
    k_prior: int,
    k_active: int,
    horizon: int,
    k_target: int,
    b_percent: float,
) -> pd.DataFrame:
    """Build the single feature row used for a prediction at the latest cutoff.

    Unlike ``build_labeled_examples``, this function needs no future prices and
    produces no label. Its columns match the historical training feature schema.
    """
    _positive_integer("k_prior", k_prior)
    _positive_integer("k_active", k_active)
    _positive_integer("horizon", horizon)
    matrix = _validate_prices(prices)
    if len(matrix) < k_prior + k_active + 1:
        raise ValueError("Not enough historical observations for the configured windows.")
    if isinstance(k_target, bool) or not isinstance(k_target, Integral):
        raise ValueError("k_target must be a whole number.")
    if not 1 <= int(k_target) <= matrix.shape[1]:
        raise ValueError(f"k_target must be between 1 and N={matrix.shape[1]}.")
    if isinstance(b_percent, bool) or not isinstance(b_percent, Real):
        raise ValueError("b_percent must be a finite number between -100 and 0.")
    b_percent = float(b_percent)
    if not np.isfinite(b_percent) or not -100 <= b_percent <= 0:
        raise ValueError("b_percent must be a finite number between -100 and 0.")

    cutoff = len(matrix) - 1
    active_start = cutoff - k_active
    prior_start = active_start - k_prior
    prior = matrix[prior_start : active_start + 1]
    active = matrix[active_start : cutoff + 1]
    prior_returns = np.diff(np.log(prior), axis=0)
    drift = np.log(prior[-1] / prior[0]) / k_prior
    active_log_returns = np.log(active / active[0])
    active_steps = np.arange(k_active + 1, dtype=float)[:, None]
    active_residuals = active_log_returns - active_steps * drift[None, :]
    active_increments = np.diff(active_residuals, axis=0)
    prior_volatility = np.std(prior_returns, axis=0, ddof=0)
    active_volatility = np.std(active_increments, axis=0, ddof=0)
    active_min = np.min(active_residuals, axis=0)
    active_peak = np.maximum.accumulate(active_log_returns, axis=0)
    active_drawdown = np.min(active_log_returns - active_peak, axis=0)
    active_total_return = active_log_returns[-1]
    barrier = b_percent / 100.0

    return pd.DataFrame(
        [
            {
                "k_prior": float(k_prior),
                "k_active": float(k_active),
                "horizon": float(horizon),
                "b_percent": b_percent,
                "k_target": float(k_target),
                "N": float(matrix.shape[1]),
                "prior_mean_return": float(np.mean(drift)),
                "prior_return_dispersion": float(np.std(drift)),
                "prior_mean_volatility": float(np.mean(prior_volatility)),
                "active_mean_return": float(np.mean(active_total_return)),
                "active_return_dispersion": float(np.std(active_total_return)),
                "active_mean_volatility": float(np.mean(active_volatility)),
                "active_mean_min_residual": float(np.mean(active_min)),
                "active_mean_drawdown": float(np.mean(active_drawdown)),
                "active_fraction_below_barrier": float(np.mean(active_min <= barrier)),
            }
        ],
        index=pd.DatetimeIndex([prices.index[-1]], name="cutoff"),
    )


def _positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a whole number of at least 1.")


def _validate_prices(prices: pd.DataFrame) -> np.ndarray:
    if not isinstance(prices, pd.DataFrame) or prices.empty or prices.shape[1] == 0:
        raise ValueError("prices must be a non-empty DataFrame with asset columns.")
    if not prices.columns.is_unique:
        raise ValueError("Asset columns must be unique.")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("Price observations must have unique, chronological timestamps.")
    try:
        values = prices.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Prices must be numeric.") from exc
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Prices must be finite, positive, and complete; no imputation is applied.")
    return values

