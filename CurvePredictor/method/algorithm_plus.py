"""Mode 1+ and Mode 2+: Modes 1 and 2 with three fixes for underestimated risk.

``method/algorithm.py`` (and its fast copy ``algorithm_fast.py``) stay
unchanged. These variants keep every stage of the original (centred paths,
synthetic Brownian paths, Gibbs weights, beta* calibration, p* = sum w* d) and
change only three pieces. The reasons and the tests on 1926-2026 data are in
``research/mode12_underestimation/README.md``.

1. **Total volatility for the synthetic paths.** The original removes the
   cross-sectional average from the increments before estimating sigma, so
   the synthetic paths carry only the company-specific risk. The market
   movement, which drives crashes, is left out. Here sigma comes from the
   full increments of the centred paths.

2. **Error of the estimated trend.** The crash event subtracts the drift
   ``mu_hat`` estimated from ``K_prior`` steps. That estimate has a standard
   error of about ``sigma_step / sqrt(K_prior)`` per step, and its effect
   grows with time. Each synthetic path gets one random trend error of that
   size (``m * sigma_step / sqrt(K_prior) * Z``, Z standard normal, fixed seed).

3. **Assets fall together.** The original final step is a binomial tail,
   i.e. assets cross the barrier independently with probability p*. Here a
   one-factor Gaussian model (Vasicek) is used instead. A common market
   factor Z moves every asset's crossing probability together:

       p(Z) = Phi((Phi^-1(p*) - sqrt(rho) Z) / sqrt(1 - rho))
       P(at least k crash) = E_Z[ P(Binomial(N, p(Z)) >= k) ]

   ``rho`` is the average pairwise correlation of the assets' returns in the
   active window, cut to [0, 0.99]. With rho = 0 this is exactly the
   original binomial tail.

``I(q)`` is still computed and returned, as in the original, where it only
sets the underflow flag.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import binom, norm

from method import algorithm_fast as base

DRIFT_SEED = 7  # seed of the per-path trend errors (same as in the research scripts)
RHO_MAX = 0.99
# Expectation over the standard normal factor on a fine grid (trapezoid rule).
# A fine grid is needed because for large N the integrand is almost a step.
_NODES = np.linspace(-8.5, 8.5, 1701)
_WEIGHTS = norm.pdf(_NODES)
_WEIGHTS[[0, -1]] *= 0.5
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


@dataclass
class PlusCalibration(base.Calibration):
    """Stages 1-3 of Mode 1+/2+; like ``Calibration`` plus the factor correlation."""

    rho: float = 0.0


# ---------------------------------------------------------------------------
# Public entry points (same arguments as algorithm.py, extra output keys)
# ---------------------------------------------------------------------------
def run_algorithm_mode1_plus(P_prior, P, N, K_prior, K, k_target, B):
    return predict_plus(calibrate_mode1_plus(P_prior, P, N, K_prior, K, B), k_target)


def run_algorithm_mode2_plus(P_prior, P, N, K_prior, K, k_target, B):
    return predict_plus(calibrate_mode2_plus(P_prior, P, N, K_prior, K, B), k_target)


def calibrate_mode1_plus(P_prior, P, N, K_prior, K, B):
    """Mode 1 Stages 1-3 with total volatility and trend error in the paths."""
    P_prior, P = base._as_price_arrays(P_prior, P, N, K_prior, K)
    dt = 1.0 / K

    mu_hat = base._prior_drift(P_prior, K_prior)
    omega = base._centred_paths(P, mu_hat, K)
    d_omega = np.diff(omega, axis=1)
    sigma_0 = math.sqrt(float(np.sum(d_omega ** 2)) / (N * K * dt))  # fix 1: total, not idiosyncratic

    H_real = base._realised_energy(omega, B, base.ALPHA, base.GAMMA, dt)

    omega_tilde = _synthetic_paths_with_trend_error(K, K_prior, sigma_0 * math.sqrt(dt))
    L, d, W = base._synthetic_loss_and_interaction(omega_tilde, B, base.ALPHA, base.GAMMA, dt)
    beta_star, w_star = base.find_beta_star(H_real, L, W)
    return PlusCalibration(N, beta_star, w_star, d, L, W, rho=active_correlation(P))


def calibrate_mode2_plus(P_prior, P, N, K_prior, K, B):
    """Mode 2 Stages 1-3 with per-asset total volatility and trend error in the paths."""
    P_prior, P = base._as_price_arrays(P_prior, P, N, K_prior, K)
    dt = 1.0 / K

    mu_hat = base._prior_drift(P_prior, K_prior)
    omega = base._centred_paths(P, mu_hat, K)
    d_omega = np.diff(omega, axis=1)
    sigma_hat = np.maximum(np.sqrt(np.sum(d_omega ** 2, axis=1) / (K * dt)), 1e-8)  # fix 1
    sigma_avg = float(np.sum(sigma_hat)) / N
    B_tilde = B / sigma_avg
    omega = omega / sigma_hat[:, None]

    alpha_eff = base.ALPHA
    gamma_eff = base.GAMMA
    if K_prior > 0:
        y_prior = np.log(P_prior / P_prior[:, :1])
        steps = np.arange(K_prior + 1, dtype=float)
        xi_prior = (y_prior - steps[None, :] * mu_hat[:, None]) / sigma_hat[:, None]
        D_prior = float(np.sum(xi_prior.min(axis=1) <= B_tilde)) / N
        rho_prior_plus = _prior_correlation_as_in_mode2(np.diff(xi_prior, axis=1))
        alpha_eff = base.ALPHA * (1.0 + D_prior)
        gamma_eff = base.GAMMA * (1.0 + rho_prior_plus)

    H_real = base._realised_energy(omega, B_tilde, alpha_eff, gamma_eff, dt)

    omega_tilde = _synthetic_paths_with_trend_error(K, K_prior, math.sqrt(dt))
    L, d, W = base._synthetic_loss_and_interaction(omega_tilde, B_tilde, alpha_eff, gamma_eff, dt)
    beta_star, w_star = base.find_beta_star(H_real, L, W)
    return PlusCalibration(N, beta_star, w_star, d, L, W, rho=active_correlation(P))


def predict_plus(calibration: PlusCalibration, k_target: int) -> dict:
    """Stage 4 with the one-factor tail. Output keys of algorithm.py plus
    ``rho`` and ``crash_probability_independent`` (the original binomial tail)."""
    c = calibration
    result = base.predict_systemic_crash(k_target, c.N, c.w_star, c.d, c.L, c.W, c.beta_star)
    independent = result["crash_probability"]
    probability = factor_tail_probability(k_target, c.N, result["p_star"], c.rho)
    result.update(
        rho=c.rho,
        crash_probability_independent=independent,
        crash_probability=probability,
        log_crash_probability=math.log(probability) if probability > 0.0 else result["log_crash_probability"],
    )
    return result


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------
def factor_tail_probability(k: int, N: int, p: float, rho: float) -> float:
    """P(at least k of N assets cross) in a one-factor Gaussian model.

    With rho = 0 it is the binomial tail; p = 0 or 1 give 0 or 1 exactly.
    """
    if k <= 0:
        return 1.0
    if k > N or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    rho = min(max(float(rho), 0.0), RHO_MAX)
    if rho == 0.0:
        return float(binom.sf(k - 1, N, p))
    p_z = norm.cdf((norm.ppf(p) - math.sqrt(rho) * _NODES) / math.sqrt(1.0 - rho))
    return float(np.clip(_WEIGHTS @ binom.sf(k - 1, N, p_z), 0.0, 1.0))


def active_correlation(P: np.ndarray) -> float:
    """Average pairwise correlation of the assets' log returns (rows = assets)."""
    return _mean_pairwise_correlation(np.diff(np.log(P), axis=1))


def _mean_pairwise_correlation(increments: np.ndarray) -> float:
    N = increments.shape[0]
    if N < 2 or increments.shape[1] < 2:
        return 0.0
    centred = increments - increments.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.sum(centred ** 2, axis=1))
    valid = scale > 1e-12
    if valid.sum() < 2:
        return 0.0
    normalised = centred[valid] / scale[valid, None]
    corr = normalised @ normalised.T
    return float(np.mean(corr[np.triu_indices(corr.shape[0], k=1)]))


def _prior_correlation_as_in_mode2(increments: np.ndarray) -> float:
    """rho_prior_plus exactly as Mode 2 computes it (pairs without variance count as 0)."""
    N = increments.shape[0]
    centred = increments - increments.mean(axis=1, keepdims=True)
    covariance = centred @ centred.T
    squares = np.diag(covariance)
    denominator = np.sqrt(np.outer(squares, squares))
    upper = np.triu_indices(N, k=1)
    pair_den = denominator[upper]
    safe_den = np.where(pair_den > 1e-12, pair_den, 1.0)
    correlations = np.where(pair_den > 1e-12, covariance[upper] / safe_den, 0.0)
    return max(0.0, float(np.mean(correlations))) if len(correlations) else 0.0


def _synthetic_paths_with_trend_error(K: int, K_prior: int, step_std: float) -> np.ndarray:
    """The original synthetic Brownian paths plus one random trend error per path."""
    paths = base._synthetic_paths(K, step_std)
    if K_prior <= 0:
        return paths
    errors = _trend_error_draws(paths.shape[0])
    return paths + np.arange(K + 1, dtype=float)[None, :] * (step_std / math.sqrt(K_prior)) * errors[:, None]


@lru_cache(maxsize=4)
def _trend_error_draws(n_paths: int) -> np.ndarray:
    draws = np.random.default_rng(DRIFT_SEED).standard_normal(n_paths)
    draws.flags.writeable = False
    return draws


__all__ = [
    "PlusCalibration",
    "active_correlation",
    "calibrate_mode1_plus",
    "calibrate_mode2_plus",
    "factor_tail_probability",
    "predict_plus",
    "run_algorithm_mode1_plus",
    "run_algorithm_mode2_plus",
]
