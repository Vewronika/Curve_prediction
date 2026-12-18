"""Fast numpy version of algorithm Modes 1 and 2.

Same formulas, same synthetic paths and same outputs as ``method/algorithm.py``.
Only the arithmetic is different: whole arrays are processed at once instead of
one number at a time in Python loops. This makes one run roughly 10-100x
faster, which is what long backtests and ML training-data generation need.

``method/algorithm.py`` stays the reference implementation. The test file
``tests/test_algorithm_fast.py`` checks that both versions agree.

Differences in behaviour (none change a result):
* No progress messages are printed.
* The synthetic paths use a private random generator seeded with 42, so the
  global ``random`` state is not changed. The numbers drawn are identical to
  ``random.seed(42)`` followed by ``random.gauss`` calls in the same order.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

ALPHA = 1.0
GAMMA = 0.5
N_PATHS = 200
SEED = 42


@dataclass
class Calibration:
    """Result of Stages 1-3. It does not depend on the crash count k.

    One calibration can therefore be reused for several k values with
    :func:`predict_from_calibration`, which is what the dataset builder does.
    """

    N: int
    beta_star: float
    w_star: np.ndarray
    d: np.ndarray
    L: np.ndarray
    W: np.ndarray


# ---------------------------------------------------------------------------
# Public entry points (same arguments and output keys as algorithm.py)
# ---------------------------------------------------------------------------
def run_algorithm_fast(P_prior, P, N, K_prior, K, k_target, B):
    """Mode 1: one common volatility sigma_0 for all assets."""
    return predict_from_calibration(calibrate_mode1(P_prior, P, N, K_prior, K, B), k_target)


def run_algorithm_mode2_fast(P_prior, P, N, K_prior, K, k_target, B):
    """Mode 2: per-asset volatilities and regime-adjusted alpha/gamma."""
    return predict_from_calibration(calibrate_mode2(P_prior, P, N, K_prior, K, B), k_target)


def predict_from_calibration(calibration, k_target):
    """Stage 4 for one crash count k (same output keys as algorithm.py)."""
    c = calibration
    return predict_systemic_crash(k_target, c.N, c.w_star, c.d, c.L, c.W, c.beta_star)


def calibrate_mode1(P_prior, P, N, K_prior, K, B):
    """Mode 1, Stages 1-3."""
    P_prior, P = _as_price_arrays(P_prior, P, N, K_prior, K)
    dt = 1.0 / K

    # Stage 1: centred trajectories omega_i(t_m) = Y_i(t_m) - m * mu_hat_i
    mu_hat = _prior_drift(P_prior, K_prior)
    omega = _centred_paths(P, mu_hat, K)

    # Idiosyncratic residuals: increments minus their cross-sectional average
    d_omega = np.diff(omega, axis=1)
    epsilon = d_omega - d_omega.mean(axis=0, keepdims=True)
    sigma_0 = math.sqrt(float(np.sum(epsilon ** 2)) / (N * K * dt))

    H_real = _realised_energy(omega, B, ALPHA, GAMMA, dt)

    # Stage 2: synthetic Brownian paths with volatility sigma_0
    omega_tilde = _synthetic_paths(K, sigma_0 * math.sqrt(dt))
    L, d, W = _synthetic_loss_and_interaction(omega_tilde, B, ALPHA, GAMMA, dt)

    # Stage 3: calibrate beta* so that the model energy matches H_real
    beta_star, w_star = find_beta_star(H_real, L, W)
    return Calibration(N, beta_star, w_star, d, L, W)


def calibrate_mode2(P_prior, P, N, K_prior, K, B):
    """Mode 2, Stages 1-3."""
    P_prior, P = _as_price_arrays(P_prior, P, N, K_prior, K)
    dt = 1.0 / K

    mu_hat = _prior_drift(P_prior, K_prior)
    omega = _centred_paths(P, mu_hat, K)

    d_omega = np.diff(omega, axis=1)
    epsilon = d_omega - d_omega.mean(axis=0, keepdims=True)
    sigma_hat = np.maximum(np.sqrt(np.sum(epsilon ** 2, axis=1) / (K * dt)), 1e-8)
    sigma_avg = float(np.sum(sigma_hat)) / N
    B_tilde = B / sigma_avg
    omega = omega / sigma_hat[:, None]

    # Prior-window regime statistics (share of crossings, average correlation)
    alpha_eff = ALPHA
    gamma_eff = GAMMA
    if K_prior > 0:
        y_prior = np.log(P_prior / P_prior[:, :1])
        steps = np.arange(K_prior + 1, dtype=float)
        xi_prior = (y_prior - steps[None, :] * mu_hat[:, None]) / sigma_hat[:, None]
        D_prior = float(np.sum(xi_prior.min(axis=1) <= B_tilde)) / N

        increments = np.diff(xi_prior, axis=1)
        centred = increments - increments.mean(axis=1, keepdims=True)
        covariance = centred @ centred.T
        squares = np.diag(covariance)
        denominator = np.sqrt(np.outer(squares, squares))
        upper = np.triu_indices(N, k=1)
        pair_cov = covariance[upper]
        pair_den = denominator[upper]
        safe_den = np.where(pair_den > 1e-12, pair_den, 1.0)
        correlations = np.where(pair_den > 1e-12, pair_cov / safe_den, 0.0)
        pairs = len(correlations)
        rho_prior_plus = max(0.0, float(np.sum(correlations)) / pairs) if pairs > 0 else 0.0

        alpha_eff = ALPHA * (1.0 + D_prior)
        gamma_eff = GAMMA * (1.0 + rho_prior_plus)

    H_real = _realised_energy(omega, B_tilde, alpha_eff, gamma_eff, dt)

    # Unit-variance synthetic paths (sigma_0 = 1)
    omega_tilde = _synthetic_paths(K, math.sqrt(dt))
    L, d, W = _synthetic_loss_and_interaction(omega_tilde, B_tilde, alpha_eff, gamma_eff, dt)

    beta_star, w_star = find_beta_star(H_real, L, W)
    return Calibration(N, beta_star, w_star, d, L, W)


# ---------------------------------------------------------------------------
# Stage 1 helpers
# ---------------------------------------------------------------------------
def _as_price_arrays(P_prior, P, N, K_prior, K):
    prior = np.asarray(P_prior, dtype=float)
    active = np.asarray(P, dtype=float)
    if prior.shape[0] != N or active.shape[0] != N:
        raise ValueError("Price arrays must have N rows (one per asset).")
    if prior.shape[1] < K_prior + 1 or active.shape[1] < K + 1:
        raise ValueError("Price arrays are shorter than the requested windows.")
    return prior[:, : K_prior + 1], active[:, : K + 1]


def _prior_drift(P_prior, K_prior):
    """mu_hat_i = log(P_prior_i(K_prior) / P_prior_i(0)) / K_prior."""
    if K_prior <= 0:
        return np.zeros(P_prior.shape[0])
    return np.log(P_prior[:, K_prior] / P_prior[:, 0]) / K_prior


def _centred_paths(P, mu_hat, K):
    """omega_i(t_m) = log(P_i(t_m) / P_i(0)) - m * mu_hat_i."""
    Y = np.log(P / P[:, :1])
    steps = np.arange(K + 1, dtype=float)
    return Y - steps[None, :] * mu_hat[:, None]


def _realised_energy(omega, barrier, alpha, gamma, dt):
    """H_real = average individual loss + 0.5 * average pairwise interaction."""
    N = omega.shape[0]
    individual = alpha * float(np.sum(omega.min(axis=1) <= barrier)) / N
    # sum_i sum_j sum_m omega_i(m) * omega_j(m) * dt = dt * sum_m (sum_i omega_i(m))^2
    column_sums = omega[:, 1:].sum(axis=0)
    pairwise = gamma * dt * float(np.sum(column_sums ** 2)) / (N ** 2)
    return individual + 0.5 * pairwise


# ---------------------------------------------------------------------------
# Stage 2 helpers
# ---------------------------------------------------------------------------
def _synthetic_paths(K, step_std, n_paths=N_PATHS, seed=SEED):
    """S Brownian paths, drawing gauss numbers in the original's order."""
    shocks = _gauss_shocks(K, n_paths, seed)
    paths = np.zeros((n_paths, K + 1))
    paths[:, 1:] = np.cumsum(step_std * shocks, axis=1)
    return paths


@lru_cache(maxsize=64)
def _gauss_shocks(K, n_paths, seed):
    """Standard normal draws, path by path, as random.seed(seed); random.gauss does.

    They depend only on K, so they are drawn once per K and reused.
    """
    generator = random.Random(seed)
    gauss = generator.gauss
    shocks = np.array(
        [[gauss(0.0, 1.0) for _ in range(K)] for _ in range(n_paths)], dtype=float
    )
    shocks.flags.writeable = False
    return shocks


def _synthetic_loss_and_interaction(omega_tilde, barrier, alpha, gamma, dt):
    defaulted = omega_tilde.min(axis=1) <= barrier
    d = defaulted.astype(float)
    L = alpha * d
    increments = omega_tilde[:, 1:]
    W = gamma * dt * (increments @ increments.T)
    return L, d, W


# ---------------------------------------------------------------------------
# Stages 3-4 (same iterations and tolerances as algorithm.py)
# ---------------------------------------------------------------------------
def solve_weights_and_energy(beta, L, W, tolerance=1e-8, max_iterations=500):
    """Damped fixed point for the equilibrium weights w*(beta) and E(beta)."""
    S = len(L)
    w = np.full(S, 1.0 / S)
    for _ in range(max_iterations):
        exponents = -(L + W @ w) / beta
        w_tilde = np.exp(exponents - exponents.max())
        w_new = w_tilde / w_tilde.sum()
        damped = 0.5 * w + 0.5 * w_new
        max_diff = float(np.max(np.abs(damped - w)))
        w = damped
        if max_diff < tolerance:
            break
    h_star = W @ w
    E_beta = float(w @ L) + 0.5 * float(w @ h_star)
    return E_beta, w


def find_beta_star(H_real, L, W, tolerance=1e-6, max_bisection_steps=60):
    """Bisection for E(beta*) = H_real."""
    beta_low = 1e-4
    beta_high = 1.0
    E_high, _ = solve_weights_and_energy(beta_high, L, W)
    while E_high < H_real:
        beta_high *= 2.0
        E_high, _ = solve_weights_and_energy(beta_high, L, W)
        if beta_high > 1e5:
            break

    beta_mid = 0.5 * (beta_low + beta_high)
    w_star = np.array([])
    for _ in range(max_bisection_steps):
        beta_mid = 0.5 * (beta_low + beta_high)
        E_mid, w_star = solve_weights_and_energy(beta_mid, L, W)
        error = E_mid - H_real
        if abs(error) < tolerance:
            break
        if error < 0.0:
            beta_low = beta_mid
        else:
            beta_high = beta_mid
    return beta_mid, w_star


def compute_free_energy(weights, L, W, beta_star):
    """F(v) = KL(v || uniform) + (v^T L + 0.5 v^T W v) / beta*."""
    S = len(weights)
    positive = weights > 0.0
    kl_div = float(np.sum(weights[positive] * np.log(S * weights[positive])))
    expected_L = float(weights @ L)
    expected_W = 0.5 * float(weights @ (W @ weights))
    return kl_div + (expected_L + expected_W) / beta_star


def solve_tilted_weights(theta, d, L, W, beta_star):
    _, v_theta = solve_weights_and_energy(beta_star, L - beta_star * theta * d, W)
    return v_theta


def find_rate_function_I(q, p_star, w_star, d, L, W, beta_star, tolerance=1e-6, max_steps=60):
    """Bisection on theta so that the tilted default share equals q; returns I*(q)."""
    if q <= p_star:
        return 0.0, w_star
    if p_star <= 0.0:
        # No synthetic path crossed: no tilt reaches q, the rate is infinite
        # (same as algorithm.py).
        return math.inf, w_star

    theta_low = 0.0
    theta_high = 0.5
    p_high = float(solve_tilted_weights(theta_high, d, L, W, beta_star) @ d)
    while p_high < q:
        theta_high *= 2.0
        p_high = float(solve_tilted_weights(theta_high, d, L, W, beta_star) @ d)
        if theta_high > 1e4:
            break

    v_star = w_star
    for _ in range(max_steps):
        theta_mid = 0.5 * (theta_low + theta_high)
        v_star = solve_tilted_weights(theta_mid, d, L, W, beta_star)
        error = float(v_star @ d) - q
        if abs(error) < tolerance:
            break
        if error < 0.0:
            theta_low = theta_mid
        else:
            theta_high = theta_mid

    F_min = compute_free_energy(w_star, L, W, beta_star)
    F_tilted = compute_free_energy(v_star, L, W, beta_star)
    return max(0.0, F_tilted - F_min), v_star


def binomial_tail_probability(k, N, p_star):
    """Exact binomial upper tail P(X >= k), X ~ Binomial(N, p*)."""
    total = 0.0
    for j in range(k, N + 1):
        total += math.comb(N, j) * (p_star ** j) * ((1.0 - p_star) ** (N - j))
    return total


def predict_systemic_crash(k, N, w_star, d, L, W, beta_star):
    q = k / N
    p_star = float(w_star @ d)
    I_q, _ = find_rate_function_I(q, p_star, w_star, d, L, W, beta_star)
    exponent = N * I_q
    if exponent < 700.0:
        underflow_flag = False
        crash_prob = binomial_tail_probability(k, N, p_star)
        log_crash_prob = math.log(crash_prob) if crash_prob > 0.0 else -exponent
    else:
        underflow_flag = True
        crash_prob = 0.0
        log_crash_prob = -exponent
    return {
        "k": k,
        "N": N,
        "q": q,
        "p_star": p_star,
        "I_q": I_q,
        "exponent": exponent,
        "underflow_flag": underflow_flag,
        "crash_probability": crash_prob,
        "log_crash_probability": log_crash_prob,
    }
