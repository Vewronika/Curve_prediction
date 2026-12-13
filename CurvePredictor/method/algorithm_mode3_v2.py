"""Mode 3, version 2 -- PART 1: repaired calibration (spec changes C1-C4, C8).

This file is experimental. ``method/algorithm.py`` and
``method/algorithm_mode3_capped.py`` are NOT modified and NOT imported.

What changed compared with the original calibration
---------------------------------------------------
C1  The calibration multiplier tau = 1/beta may be NEGATIVE.
    The old code only allowed beta > 0, which can only describe data that is
    calmer than the synthetic ensemble (E(beta) <= E(inf)).  A negative tau
    tilts the synthetic ensemble towards crash paths and common movement, so
    stressed data become reachable.
C2  Synthetic paths get the same quadratic variation as the standardized real
    paths (factor kappa).  Real paths still contain the market factor after
    division by the idiosyncratic volatility, so their variance is above 1.
C3  The self-consistent problem is solved for the K-dimensional mean path
    mu = Omega^T v instead of building the S x S matrix W.  NumPy is used.
C4  Continuation from tau = 0, a local stability test for tau < 0, and an
    explicit ``CalibrationInfeasible`` error with diagnostics.  Nothing is
    ever clipped or forced.
C8  One crash event is used consistently (see ``prepare_real_data``).

Null band (option ``null_band``, decided 13 Dec 2026, needs supervisor approval)
    H_real is a noisy statistic of only N stocks.  ``null_energy_distribution``
    simulates the SAME statistic on many fake markets in which nothing special
    happens (independent null paths, drift estimated from a prior window exactly
    as for the real data).  If H_real lies between the chosen quantiles of that
    distribution, the data cannot be told apart from the null and tau = 0 is
    used instead of an exact calibration (flag ``in_null_band``).  Outside the
    band the calibration is exactly the same as without the option.  This is a
    hypothesis-test rule, not a clip: an exact solution may exist, it is just not
    used because the data do not reject the null.

Part 2 (portfolio step, ``run_algorithm_mode3_v2``) sits at the end of the file:
C5  Ledoit-Wolf shrinkage covariance of daily log-returns in the variance term,
    so total volatility (market factor included) and diversification count.
C6  Positive-part James-Stein shrinkage of the trailing returns toward their
    cross-sectional mean (or a fixed shrinkage weight for ablations).
C7  Crash penalty in return units: kappa_ldp * |B| * p_i, where p_i is the
    stock's crash probability under the stress-tilted measure v*.  No regime
    mixing with (1 - wp).  The influence of I*(q) on risk aversion is bounded:
    lambda_eff = lambda_risk / (1 + min(I_q, rate_cap)).
C8  Holding horizon H (default K): drift scaled by H, covariance by H.
The weights maximize J(pi) = pi.r_tilde - 0.5*lambda_eff*pi'Sigma_h pi subject to
0 <= pi_i <= cap and sum(pi) <= 1 (cash = remainder).  The answer is checked with
the KKT conditions; if the check fails an error is raised.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = [
    "CalibrationInfeasible",
    "prepare_real_data",
    "generate_synthetic_paths",
    "null_energy_distribution",
    "solve_equilibrium",
    "stability_margin",
    "calibrate_tau",
    "free_energy",
    "find_rate_function_I",
    "binomial_tail_probability",
    "run_calibration_v2",
    "PortfolioOptimizationError",
    "RETURN_TARGETS",
    "CRASH_PENALTIES",
    "CALIBRATION_DRIFTS",
    "return_forecast_inputs",
    "expected_returns",
    "ledoit_wolf_covariance",
    "james_stein_shrinkage",
    "stock_crash_probabilities",
    "solve_portfolio_qp",
    "kkt_residual",
    "run_algorithm_mode3_v2",
]

ALPHA = 1.0
GAMMA = 0.5
T_HORIZON = 1.0


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class CalibrationInfeasible(ValueError):
    """Raised when no valid calibrated state exists (never silently ignored).

    ``reason`` is one of:
      above_E_inf          H_real > E(inf) and negative tau was not allowed
      above_stable_branch  H_real is not reachable on the stable branch (tau < 0)
      below_minimum        H_real is below the lowest reachable energy (tau > 0)
      non_monotone         E(tau) was not monotone -> branch jump suspected
      no_convergence       fixed-point or bisection did not converge
      tilt_no_convergence  fixed point failed in the Sanov (theta) tilt
      tilt_unstable        tilted state left the stable branch
      target_unreachable   crash fraction q cannot be reached by tilting
      non_global_minimizer free-energy check failed (rate function negative)
    """

    def __init__(self, reason: str, message: str, diagnostics: dict[str, Any] | None = None):
        super().__init__(f"[{reason}] {message}")
        self.reason = reason
        self.diagnostics = dict(diagnostics or {})


# ---------------------------------------------------------------------------
# Stage 1: real data
# ---------------------------------------------------------------------------
def _as_price_matrix(name: str, values: Any, rows: int, cols: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != (rows, cols):
        raise ValueError(f"{name} must have shape ({rows}, {cols}); got {array.shape}.")
    if not np.isfinite(array).all() or (array <= 0).any():
        raise ValueError(f"{name} must contain finite positive prices.")
    return array


def prepare_real_data(
    P_prior,
    P,
    N: int,
    K_prior: int,
    K: int,
    B: float,
    *,
    match_variance: bool = True,
    bias_correct_sigma: bool = False,
    barrier_sigma_multiple: float | None = None,
    downside_only: bool = False,
    drift_per_step: float | None = None,
) -> dict[str, Any]:
    """Standardized real paths, realized energy H_real and its two components.

    Same formulas as the capped Mode 3 file, vectorized, plus:
      * H_real split into H_loss and H_pair,
      * kappa (mean quadratic variation of the standardized paths), used by C2.

    ``drift_per_step``: the "normal" drift removed from every path before stress is
    measured.  None (default, the original rule) estimates it per stock from the prior
    window.  After a strong rally that estimate is large, so ordinary growth in the
    active window then looks like a fall (late, false stress flags).  A fixed number,
    e.g. the long-run market drift, removes the same drift from every stock.
    """
    if not isinstance(N, (int, np.integer)) or N < 3:
        raise ValueError("N must be a whole number of at least 3.")
    if K_prior < 1 or K < 2:
        raise ValueError("K_prior must be >= 1 and K must be >= 2.")
    if barrier_sigma_multiple is None:
        if not math.isfinite(B) or B >= 0.0:
            raise ValueError("B must be a negative, finite barrier.")
    elif not math.isfinite(barrier_sigma_multiple) or barrier_sigma_multiple <= 0.0:
        raise ValueError("barrier_sigma_multiple must be a positive, finite number.")

    prior = _as_price_matrix("P_prior", P_prior, N, K_prior + 1)
    active = _as_price_matrix("P", P, N, K + 1)
    dt = T_HORIZON / K

    # 1.1 drift per step: estimated from the prior window (default) or a fixed value
    if drift_per_step is None:
        mu_hat = np.log(prior[:, K_prior] / prior[:, 0]) / K_prior
    else:
        if not math.isfinite(drift_per_step):
            raise ValueError("drift_per_step must be None or a finite number.")
        mu_hat = np.full(N, float(drift_per_step))

    # 1.2-1.3 cumulative log-returns of the active window, prior drift removed
    steps = np.arange(K + 1)
    cum_log = np.log(active / active[:, [0]])
    omega = cum_log - np.outer(mu_hat, steps)

    # 1.4-1.5 increments, then idiosyncratic residuals (market average removed)
    d_omega = np.diff(omega, axis=1)
    eps = d_omega - d_omega.mean(axis=0, keepdims=True)

    # 1.6 idiosyncratic volatility per stock
    sum_sq = np.sum(eps ** 2, axis=1)
    if bias_correct_sigma:
        sum_sq = sum_sq * (N / (N - 1.0))
    sigma_hat = np.maximum(np.sqrt(sum_sq / (K * dt)), 1e-8)
    sigma_avg = float(sigma_hat.mean())

    omega_std = omega / sigma_hat[:, None]          # standardized real paths

    # Quadratic variation of the standardized paths (>= about 1); used by C2.
    kappa_sq = float(np.mean(np.sum(np.diff(omega_std, axis=1) ** 2, axis=1)))
    kappa_data = math.sqrt(kappa_sq)

    # Barrier.  Either the absolute B given by the caller, or a multiple z of the
    # average TOTAL volatility, B = -z * sigma_avg * kappa_data, which keeps the
    # single-stock crash probability of the null near 2*Phi(-z) on every date.
    B_input = float(B)
    if barrier_sigma_multiple is not None:
        B = -float(barrier_sigma_multiple) * sigma_avg * kappa_data
    B_tilde = B / sigma_avg

    # 1.6b prior-window regime statistics
    prior_steps = np.arange(K_prior + 1)
    xi_prior = (np.log(prior / prior[:, [0]]) - np.outer(mu_hat, prior_steps)) / sigma_hat[:, None]
    D_prior = float(np.mean(xi_prior.min(axis=1) <= B_tilde))

    inc = np.diff(xi_prior, axis=1)
    inc = inc - inc.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.sum(inc ** 2, axis=1))
    denom = np.outer(norms, norms)
    cov = inc @ inc.T
    corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 1e-12)
    np.fill_diagonal(corr, 0.0)
    rho_prior_plus = max(0.0, float(corr.sum() / (N * (N - 1))))

    alpha_eff = ALPHA * (1.0 + D_prior)
    gamma_eff = GAMMA * (1.0 + rho_prior_plus)

    # 1.7 realized energy: H_real = alpha_eff*D + 0.5*gamma_eff*dt*sum_m mbar(m)^2
    D = float(np.mean(omega_std.min(axis=1) <= B_tilde))
    mbar = omega_std.mean(axis=0)
    H_loss = alpha_eff * D
    # The pair energy is blind to the SIGN of the mean path: a rally and a crash of the
    # same size give the same value.  Both parts are reported; with downside_only=True
    # only the negative part of the mean path counts (see the module notes).
    H_pair_down = 0.5 * gamma_eff * dt * float(np.sum(np.minimum(mbar[1:], 0.0) ** 2))
    H_pair_up = 0.5 * gamma_eff * dt * float(np.sum(np.maximum(mbar[1:], 0.0) ** 2))
    H_pair = H_pair_down if downside_only else H_pair_down + H_pair_up

    kappa = kappa_data if match_variance else 1.0

    return {
        "N": int(N), "K": int(K), "K_prior": int(K_prior), "dt": dt,
        "B": float(B), "B_input": B_input, "barrier_sigma_multiple": barrier_sigma_multiple,
        "mu_hat": mu_hat, "sigma_hat": sigma_hat, "sigma_avg": sigma_avg, "B_tilde": B_tilde,
        "omega_std": omega_std,
        "D": D, "D_prior": D_prior, "rho_prior_plus": rho_prior_plus,
        "alpha_eff": alpha_eff, "gamma_eff": gamma_eff,
        "H_loss": H_loss, "H_pair": H_pair, "H_real": H_loss + H_pair,
        "H_pair_down": H_pair_down, "H_pair_up": H_pair_up, "downside_only": bool(downside_only),
        "drift_per_step": drift_per_step,
        "mbar_end": float(mbar[-1]), "mbar_min": float(mbar.min()), "mbar_max": float(mbar.max()),
        "kappa": kappa, "kappa_data": kappa_data,
    }


# ---------------------------------------------------------------------------
# Stage 2: synthetic ensemble
# ---------------------------------------------------------------------------
def generate_synthetic_paths(S: int, K: int, dt: float, kappa: float, B_tilde: float,
                             alpha_eff: float, seed: int):
    """Return (omega_plus, L, d).

    omega_plus has shape (S, K): the path values at steps m = 1..K
    (the value at m = 0 is always 0 and is left out of the sums).
    """
    if isinstance(S, bool) or not isinstance(S, (int, np.integer)) or S < 2:
        raise ValueError("simulation_paths must be a whole number of at least 2.")
    rng = np.random.default_rng(seed)
    increments = rng.standard_normal((S, K)) * (kappa * math.sqrt(dt))
    omega_plus = np.cumsum(increments, axis=1)
    running_min = np.minimum(omega_plus.min(axis=1), 0.0)     # includes m = 0
    crashed = running_min <= B_tilde
    d = crashed.astype(float)
    L = alpha_eff * d
    return omega_plus, L, d


def null_energy_distribution(N: int, K: int, dt: float, kappa: float, B_tilde: float,
                             alpha_eff: float, gamma_eff: float, *, K_prior: int | None = None,
                             replicates: int = 2000, seed=0, downside_only: bool = False,
                             max_chunk_values: int = 4_000_000) -> np.ndarray:
    """Distribution of the REAL-data statistic H_real when nothing special happens.

    One replicate is a fake market of N independent stocks.  Each standardized
    path has step standard deviation kappa*sqrt(dt), the same null as the
    synthetic ensemble.  The statistic is then built exactly as in
    ``prepare_real_data``:

        H = alpha_eff * D + 0.5 * gamma_eff * dt * sum_{m=1..K} mbar(m)^2
        (with ``downside_only`` only min(mbar, 0) counts)

    If ``K_prior`` is given, every fake stock also gets a prior window of
    K_prior steps; its average step is subtracted from the active path, just as
    the real code subtracts mu_hat.  This copies the drift-estimation error of
    the real statistic (without it the band would be too narrow).

    alpha_eff and gamma_eff are kept at the real date's values.  Returns an array
    with one H value per replicate.
    """
    if isinstance(replicates, bool) or not isinstance(replicates, (int, np.integer)) or replicates < 20:
        raise ValueError("null_band_replicates must be a whole number of at least 20.")
    if K_prior is not None and K_prior < 1:
        raise ValueError("K_prior must be None or at least 1.")
    rng = np.random.default_rng(seed)
    steps_total = K + (K_prior or 0)
    chunk = max(1, int(max_chunk_values) // (N * steps_total))
    step_sd = kappa * math.sqrt(dt)
    m = np.arange(1, K + 1)
    out = np.empty(replicates)
    for start in range(0, replicates, chunk):
        n = min(chunk, replicates - start)
        inc = rng.standard_normal((n, N, steps_total)) * step_sd
        if K_prior:
            drift = inc[:, :, :K_prior].sum(axis=2, keepdims=True) / K_prior     # estimated drift per step
            paths = np.cumsum(inc[:, :, K_prior:], axis=2) - drift * m
        else:
            paths = np.cumsum(inc, axis=2)
        running_min = np.minimum(paths.min(axis=2), 0.0)                       # includes m = 0
        D = np.mean(running_min <= B_tilde, axis=1)
        mbar = paths.mean(axis=1)                                              # shape (n, K)
        if downside_only:
            mbar = np.minimum(mbar, 0.0)
        out[start:start + n] = alpha_eff * D + 0.5 * gamma_eff * dt * np.sum(mbar ** 2, axis=1)
    return out


def _check_null_band(null_band) -> tuple[float, float]:
    try:
        lower, upper = (float(x) for x in null_band)
    except (TypeError, ValueError):
        raise ValueError("null_band must be a pair (lower, upper) of quantile levels.") from None
    if not (0.0 <= lower < upper <= 1.0):
        raise ValueError("null_band must satisfy 0 <= lower < upper <= 1.")
    return lower, upper


# ---------------------------------------------------------------------------
# Stage 3: equilibrium, stability, calibration
# ---------------------------------------------------------------------------
def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    weights = np.exp(shifted)
    return weights / weights.sum()


def solve_equilibrium(tau: float, L: np.ndarray, Om: np.ndarray, g: float, *,
                      d: np.ndarray | None = None, theta: float = 0.0,
                      mu_start: np.ndarray | None = None, downside_only: bool = False,
                      tol: float = 1e-10, max_iter: int = 20000) -> dict[str, Any]:
    """Self-consistent weights v for  v_s ~ exp(-tau*(L_s + g*Om_s.mu) + theta*d_s).

    mu = Om^T v is the v-weighted mean path (length K).  The pair energy is
    0.5*g*|mu|^2, so W = g*Om*Om^T is never formed.  With ``downside_only`` the
    pair energy is 0.5*g*|min(mu, 0)|^2 and the field uses min(mu, 0).  ``theta``/``d`` give the
    Sanov tilt used by the rate function (theta = 0 means no tilt).
    """
    S, K = Om.shape
    shift = theta * d if (d is not None and theta != 0.0) else 0.0
    row_sq = np.einsum("sk,sk->s", Om, Om)
    mu = np.zeros(K) if mu_start is None else np.array(mu_start, dtype=float)
    converged = False
    v = np.full(S, 1.0 / S)
    iterations = 0
    for iterations in range(1, max_iter + 1):
        mu_field = np.minimum(mu, 0.0) if downside_only else mu
        v = _softmax(-tau * (L + g * (Om @ mu_field)) + shift)
        mu_new = Om.T @ v
        error = float(np.max(np.abs(mu_new - mu)))
        if error < tol:
            mu = mu_new
            converged = True
            break
        if tau > 0.0:
            trace_bound = float(v @ row_sq - mu_new @ mu_new)    # >= lambda_max of C_v
            eta = min(1.0, 1.5 / (1.0 + tau * g * max(trace_bound, 0.0)))
        else:
            eta = 1.0
        mu = (1.0 - eta) * mu + eta * mu_new
    E_loss = float(v @ L)
    mu_energy = np.minimum(mu, 0.0) if downside_only else mu
    E_pair = 0.5 * g * float(mu_energy @ mu_energy)
    return {"v": v, "mu": mu, "E": E_loss + E_pair, "E_loss": E_loss, "E_pair": E_pair,
            "converged": converged, "iterations": iterations}


def stability_margin(tau: float, v: np.ndarray, mu: np.ndarray, Om: np.ndarray, g: float,
                     downside_only: bool = False) -> float:
    """1 + tau*g*lambda_max(C_v) for tau < 0, where C_v is the v-weighted
    covariance matrix of the synthetic paths.  The state is a strict local
    minimizer of F_tau iff the margin is > 0.  For tau >= 0 it returns 1.0.
    """
    if tau >= 0.0:
        return 1.0
    cov = (Om.T * v) @ Om - np.outer(mu, mu)
    if downside_only:
        active = mu < 0.0                   # only these coordinates feel the pair energy
        if not active.any():
            return 1.0
        cov = cov[np.ix_(active, active)]
    lam_max = float(np.linalg.eigvalsh(cov)[-1])
    return 1.0 + tau * g * lam_max


def calibrate_tau(H_real: float, L: np.ndarray, Om: np.ndarray, g: float, *,
                  allow_negative_tau: bool = True, downside_only: bool = False,
                  calm_tolerance: float = 0.0, tol_energy: float = 1e-8,
                  tau_first: float = 0.25, tau_max: float = 200.0,
                  stability_eps: float = 1e-3, max_bisection: int = 100) -> dict[str, Any]:
    """Find tau (either sign) with Phi(v_tau) = H_real by continuation + bisection."""
    if not math.isfinite(H_real):
        raise ValueError("H_real must be finite.")
    S, K = Om.shape
    mu0 = Om.mean(axis=0)                                   # Om^T u
    E0_loss = float(L.mean())
    mu0_energy = np.minimum(mu0, 0.0) if downside_only else mu0
    E0_pair = 0.5 * g * float(mu0_energy @ mu0_energy)
    E0 = E0_loss + E0_pair
    scale = max(1.0, abs(H_real), abs(E0))
    diag = {"H_real": H_real, "E0": E0, "E0_loss": E0_loss, "E0_pair": E0_pair}

    def finish(tau, sol, margin):
        out = dict(diag)
        out.update({"tau": tau, "v": sol["v"], "mu": sol["mu"], "E": sol["E"], "at_tau_cap": False,
                    "E_loss": sol["E_loss"], "E_pair": sol["E_pair"],
                    "stability_margin": margin, "iterations": sol["iterations"]})
        return out

    if abs(H_real - E0) <= tol_energy * scale:
        uniform = np.full(S, 1.0 / S)
        sol = {"v": uniform, "mu": mu0, "E": E0, "E_loss": E0_loss, "E_pair": E0_pair, "iterations": 0}
        return finish(0.0, sol, 1.0)

    s = 1.0 if H_real < E0 else -1.0
    if s < 0 and not allow_negative_tau:
        raise CalibrationInfeasible(
            "above_E_inf",
            f"H_real={H_real:.6g} exceeds E(inf)={E0:.6g} and negative tau is disabled.",
            diag)

    def attempt(tau, mu_start, E_prev):
        sol = solve_equilibrium(tau, L, Om, g, mu_start=mu_start, downside_only=downside_only)
        if not sol["converged"]:
            return None, "no_convergence", None
        margin = stability_margin(tau, sol["v"], sol["mu"], Om, g, downside_only)
        if s < 0 and margin <= stability_eps:
            return None, "unstable", margin
        if (sol["E"] - E_prev) * s > 1e-9 * scale:
            return None, "non_monotone", margin
        return sol, None, margin

    # --- continuation: walk away from tau = 0 until E passes H_real ---------
    tau_prev, mu_prev, E_prev = 0.0, mu0, E0
    step = tau_first
    fail_tau = None
    fail_kind = None
    bracket = None
    for _ in range(400):
        tau_try = tau_prev + s * step
        if abs(tau_try) > tau_max:
            tau_try = s * tau_max
            if abs(tau_try - tau_prev) < 1e-12:
                fail_tau, fail_kind = tau_try, "tau_cap"
                break
        if fail_tau is not None and abs(tau_try) >= abs(fail_tau):
            step = 0.5 * abs(fail_tau - tau_prev)
            tau_try = tau_prev + s * step
        if fail_tau is not None and abs(fail_tau - tau_prev) < 1e-4:
            break
        sol, problem, margin = attempt(tau_try, mu_prev, E_prev)
        if sol is None:
            fail_tau, fail_kind = tau_try, problem
            step = 0.5 * abs(tau_try - tau_prev)
            continue
        if (sol["E"] - H_real) * s <= 0.0:
            bracket = (tau_prev, mu_prev, tau_try, sol, margin)
            break
        tau_prev, mu_prev, E_prev = tau_try, sol["mu"], sol["E"]
        step *= 2.0

    if bracket is None:
        diag.update({"tau_last": tau_prev, "E_last": E_prev, "tau_fail": fail_tau, "fail_kind": fail_kind})
        # Calm boundary case: H_real is below the lowest energy the model reaches, but only
        # by at most `calm_tolerance`.  The state at the tau cap is then the calmest state
        # of the model; it is returned with at_tau_cap=True so it is never mistaken for an
        # exact calibration.
        if (s > 0 and calm_tolerance > 0.0 and fail_kind in (None, "tau_cap")
                and abs(tau_prev) >= tau_max - 1e-12 and (E_prev - H_real) <= calm_tolerance):
            sol = solve_equilibrium(tau_prev, L, Om, g, mu_start=mu_prev, downside_only=downside_only)
            if sol["converged"]:
                out = finish(tau_prev, sol, 1.0)
                out["at_tau_cap"] = True
                return out
        if s > 0:
            if fail_kind in (None, "tau_cap"):
                raise CalibrationInfeasible(
                    "below_minimum",
                    f"H_real={H_real:.6g} is below the lowest energy reached up to tau={tau_prev:.4g} "
                    f"(E={E_prev:.6g}).", diag)
            raise CalibrationInfeasible(
                "non_monotone" if fail_kind == "non_monotone" else "no_convergence",
                f"Continuation stopped at tau={tau_prev:.4g}: {fail_kind}.", diag)
        reason = "non_monotone" if fail_kind == "non_monotone" else "above_stable_branch"
        raise CalibrationInfeasible(
            reason,
            f"H_real={H_real:.6g} is not reachable on the stable branch: E reached {E_prev:.6g} "
            f"at tau={tau_prev:.4g} ({fail_kind or 'tau cap'}).", diag)

    lo, mu_lo, hi, sol_hi, margin_hi = bracket
    best = sol_hi
    best_tau = hi
    best_margin = margin_hi
    for _ in range(max_bisection):
        mid = 0.5 * (lo + hi)
        sol = solve_equilibrium(mid, L, Om, g, mu_start=mu_lo, downside_only=downside_only)
        if not sol["converged"]:
            diag.update({"tau_last": mid})
            raise CalibrationInfeasible("no_convergence", f"Fixed point failed during bisection at tau={mid:.6g}.", diag)
        margin = stability_margin(mid, sol["v"], sol["mu"], Om, g, downside_only)
        if s < 0 and margin <= stability_eps:
            diag.update({"tau_last": mid})
            raise CalibrationInfeasible("above_stable_branch", f"Bisection reached the stability limit at tau={mid:.6g}.", diag)
        best, best_tau, best_margin = sol, mid, margin
        if abs(sol["E"] - H_real) <= tol_energy * scale:
            return finish(mid, sol, margin)
        if (sol["E"] - H_real) * s <= 0.0:
            hi = mid
        else:
            lo, mu_lo = mid, sol["mu"]
        if abs(hi - lo) < 1e-15:
            break
    diag.update({"tau_last": best_tau, "E_last": best["E"]})
    raise CalibrationInfeasible("no_convergence",
                                f"Bisection ended with |E-H_real|={abs(best['E'] - H_real):.3g}.", diag)


# ---------------------------------------------------------------------------
# Stage 4: free energy, rate function, crash probability
# ---------------------------------------------------------------------------
def free_energy(v: np.ndarray, tau: float, L: np.ndarray, Om: np.ndarray, g: float,
                downside_only: bool = False) -> float:
    """F_tau(v) = KL(v || uniform) + tau * Phi(v)."""
    S = v.size
    positive = v > 0.0
    kl = float(np.sum(v[positive] * np.log(S * v[positive])))
    mu = Om.T @ v
    if downside_only:
        mu = np.minimum(mu, 0.0)
    phi = float(v @ L) + 0.5 * g * float(mu @ mu)
    return kl + tau * phi


def find_rate_function_I(q: float, p_star: float, w_star: np.ndarray, mu_star: np.ndarray,
                         d: np.ndarray, L: np.ndarray, Om: np.ndarray, g: float, tau: float, *,
                         tolerance: float = 1e-6, max_steps: int = 60, theta_cap: float = 1e4,
                         stability_eps: float = 1e-3, downside_only: bool = False) -> tuple[float, np.ndarray, float]:
    """Return (I*(q), v*, theta*).  I*(q) = F(v*) - F(w*) for q > p*, else 0."""
    if q <= p_star:
        return 0.0, w_star, 0.0

    def tilted(theta, mu_start):
        sol = solve_equilibrium(tau, L, Om, g, d=d, theta=theta, mu_start=mu_start,
                                downside_only=downside_only)
        if not sol["converged"]:
            raise CalibrationInfeasible("tilt_no_convergence", f"Tilted fixed point failed at theta={theta:.6g}.")
        if tau < 0.0:
            margin = stability_margin(tau, sol["v"], sol["mu"], Om, g, downside_only)
            if margin <= stability_eps:
                raise CalibrationInfeasible("tilt_unstable", f"Tilted state is unstable at theta={theta:.6g}.")
        return sol

    theta_low, theta_high = 0.0, 0.5
    sol_high = tilted(theta_high, mu_star)
    p_high = float(sol_high["v"] @ d)
    while p_high < q:
        theta_low = theta_high
        theta_high *= 2.0
        if theta_high > theta_cap:
            raise CalibrationInfeasible(
                "target_unreachable",
                f"Crash fraction q={q:.4g} cannot be reached by tilting (p reached {p_high:.4g}).")
        sol_high = tilted(theta_high, sol_high["mu"])
        p_high = float(sol_high["v"] @ d)

    mu_ws = mu_star
    v_star = sol_high["v"]
    theta_mid = theta_high
    for _ in range(max_steps):
        theta_mid = 0.5 * (theta_low + theta_high)
        sol = tilted(theta_mid, mu_ws)
        v_star = sol["v"]
        mu_ws = sol["mu"]
        p_mid = float(v_star @ d)
        if abs(p_mid - q) < tolerance:
            break
        if p_mid < q:
            theta_low = theta_mid
        else:
            theta_high = theta_mid

    F_min = free_energy(w_star, tau, L, Om, g, downside_only)
    F_tilted = free_energy(v_star, tau, L, Om, g, downside_only)
    I_raw = F_tilted - F_min
    if I_raw < -1e-9 * (1.0 + abs(F_min)):
        raise CalibrationInfeasible(
            "non_global_minimizer",
            f"F(v*) - F(w*) = {I_raw:.3g} < 0: the calibrated state is not the global minimizer.")
    return max(0.0, I_raw), v_star, theta_mid


def binomial_tail_probability(k: int, N: int, p_star: float) -> float:
    """Exact upper tail P(Binomial(N, p*) >= k)."""
    total = 0.0
    for j in range(k, N + 1):
        total += math.comb(N, j) * (p_star ** j) * ((1.0 - p_star) ** (N - j))
    return total


# ---------------------------------------------------------------------------
# Part 1 entry point
# ---------------------------------------------------------------------------
def run_calibration_v2(
    P_prior,
    P,
    N: int,
    K_prior: int,
    K: int,
    k_target: int,
    *,
    B: float = -0.10,
    simulation_paths: int = 200,
    simulation_seed: int = 42,
    allow_negative_tau: bool = True,
    match_variance: bool = True,
    bias_correct_sigma: bool = False,
    barrier_sigma_multiple: float | None = None,
    downside_only: bool = False,
    calm_tolerance: float = 0.0,
    null_band: tuple[float, float] | None = None,
    null_band_replicates: int = 2000,
    null_band_seed: int | None = None,
    drift_per_step: float | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Stages 1-4 of Mode 3 v2: calibrate tau, compute p*, I*(q), crash probability.

    ``allow_negative_tau=False`` and ``match_variance=False`` reproduce the old
    behaviour piece by piece, so the effect of C1 and C2 can be measured
    separately.  On failure a ``CalibrationInfeasible`` is raised whose
    ``diagnostics`` dictionary contains H_loss, H_pair, E0, kappa, ... so every
    failed date can still be analysed.

    ``barrier_sigma_multiple=z`` replaces the absolute barrier B by
    B = -z * sigma_avg * kappa_data (z times the average total volatility), so the
    single-stock crash probability of the null stays near 2*Phi(-z) on every date.
    The barrier actually used is returned as ``result['B']``.

    ``null_band=(lower, upper)``, e.g. (0.05, 0.95), switches on the null-band rule:
    if H_real lies between these quantiles of ``null_energy_distribution`` (simulated
    with ``null_band_replicates`` fake markets), tau = 0 is used and
    ``in_null_band`` is True.  Otherwise the calibration is unchanged.  The null
    simulation uses its own random stream (``null_band_seed``, by default derived
    from ``simulation_seed``), so it never changes the synthetic paths.

    ``drift_per_step`` (see ``prepare_real_data``): None estimates the drift from the
    prior window (original rule); a fixed number is removed from every stock instead.
    The null band then copies that choice (no drift-estimation error is added).
    """
    if isinstance(k_target, bool) or not isinstance(k_target, (int, np.integer)) or not 1 <= k_target <= N:
        raise ValueError("k_target must be a whole number between 1 and N.")
    if null_band is not None:
        band_lower, band_upper = _check_null_band(null_band)

    real = prepare_real_data(P_prior, P, N, K_prior, K, B,
                             match_variance=match_variance, bias_correct_sigma=bias_correct_sigma,
                             barrier_sigma_multiple=barrier_sigma_multiple, downside_only=downside_only,
                             drift_per_step=drift_per_step)
    dt = real["dt"]
    g = real["gamma_eff"] * dt
    omega_plus, L, d = generate_synthetic_paths(
        simulation_paths, K, dt, real["kappa"], real["B_tilde"], real["alpha_eff"], simulation_seed)

    real_diag = {key: real[key] for key in (
        "H_real", "H_loss", "H_pair", "D", "D_prior", "rho_prior_plus", "alpha_eff", "gamma_eff",
        "kappa", "kappa_data", "sigma_avg", "B_tilde", "B", "H_pair_down", "H_pair_up",
        "mbar_end", "mbar_min", "mbar_max")}
    real_diag["p0"] = float(d.mean())

    # --- null band: can H_real be told apart from a market where nothing happens? ---
    real_diag.update({"in_null_band": False, "null_band_lo": None, "null_band_hi": None,
                      "null_percentile": None, "H_null_mean": None, "null_share_zero": None})
    if null_band is not None:
        seed = null_band_seed if null_band_seed is not None else np.random.SeedSequence([int(simulation_seed), 1])
        H_null = null_energy_distribution(
            N, K, dt, real["kappa"], real["B_tilde"], real["alpha_eff"], real["gamma_eff"],
            K_prior=K_prior if drift_per_step is None else None,
            replicates=null_band_replicates, seed=seed, downside_only=downside_only)
        band_lo, band_hi = (float(x) for x in np.quantile(H_null, [band_lower, band_upper]))
        # lower = 0 means "no lower bound" (one-sided stress test): H is never negative.
        # upper = 1 means "no upper bound".  Both are exact, not the sample min/max.
        if band_lower == 0.0:
            band_lo = 0.0
        if band_upper == 1.0:
            band_hi = math.inf
        H = real["H_real"]
        real_diag.update({
            "in_null_band": bool(band_lo <= H <= band_hi),
            "null_band_lo": band_lo, "null_band_hi": band_hi,
            # share of fake markets below H_real (ties count half)
            "null_percentile": float(np.mean(H_null < H) + 0.5 * np.mean(H_null == H)),
            "H_null_mean": float(H_null.mean()),
            "null_share_zero": float(np.mean(H_null == 0.0)),
        })

    if real_diag["in_null_band"]:
        # The data do not reject the null: use tau = 0 (uniform weights) instead of calibrating.
        mu0 = omega_plus.mean(axis=0)
        mu0_energy = np.minimum(mu0, 0.0) if downside_only else mu0
        E0_loss = float(L.mean())
        E0_pair = 0.5 * g * float(mu0_energy @ mu0_energy)
        cal = {"tau": 0.0, "v": np.full(omega_plus.shape[0], 1.0 / omega_plus.shape[0]), "mu": mu0,
               "E": E0_loss + E0_pair, "E_loss": E0_loss, "E_pair": E0_pair,
               "E0": E0_loss + E0_pair, "E0_loss": E0_loss, "E0_pair": E0_pair,
               "stability_margin": 1.0, "at_tau_cap": False, "iterations": 0}
    else:
        try:
            cal = calibrate_tau(real["H_real"], L, omega_plus, g, allow_negative_tau=allow_negative_tau,
                                downside_only=downside_only, calm_tolerance=calm_tolerance)
        except CalibrationInfeasible as exc:
            exc.diagnostics.update(real_diag)
            raise

    tau, w_star, mu_star = cal["tau"], cal["v"], cal["mu"]
    p_star = float(w_star @ d)
    q = k_target / N
    try:
        I_q, v_star, theta_star = find_rate_function_I(q, p_star, w_star, mu_star, d, L, omega_plus, g, tau,
                                                       downside_only=downside_only)
    except CalibrationInfeasible as exc:
        exc.diagnostics.update(real_diag)
        exc.diagnostics.update({"tau": tau, "p_star": p_star, "E0": cal["E0"],
                                "E0_loss": cal["E0_loss"], "E0_pair": cal["E0_pair"]})
        raise

    exponent = N * I_q
    if exponent < 700.0:
        underflow_flag = False
        crash_probability = binomial_tail_probability(int(k_target), int(N), p_star)
        log_crash_probability = math.log(crash_probability) if crash_probability > 0.0 else -exponent
    else:
        underflow_flag = True
        crash_probability = 0.0
        log_crash_probability = -exponent

    omega_full = np.hstack([np.zeros((omega_plus.shape[0], 1)), omega_plus])   # include m = 0

    result = dict(real_diag)
    result.update({
        "tau": tau,
        "beta": (1.0 / tau) if tau > 0.0 else None,
        "E0": cal["E0"], "E0_loss": cal["E0_loss"], "E0_pair": cal["E0_pair"],
        "E_calibrated": cal["E"], "stability_margin": cal["stability_margin"],
        "at_tau_cap": cal["at_tau_cap"],
        "calibration_rule": "null_band" if real_diag["in_null_band"] else "calibrated",
        "calibration_iterations": cal["iterations"],
        "p_star": p_star, "q": q, "k_target": int(k_target), "I_q": I_q,
        "theta_star": theta_star, "exponent": exponent, "underflow_flag": underflow_flag,
        "crash_probability": crash_probability, "log_crash_probability": log_crash_probability,
        # Objects needed by Part 2 (portfolio step):
        "mu_hat": real["mu_hat"], "sigma_hat": real["sigma_hat"], "omega_tilde": omega_full,
        "v_star": v_star, "w_star": w_star, "d": d, "L": L, "dt": dt, "K": K, "T": T_HORIZON,
        "settings": {"B": real["B"], "B_input": B, "barrier_sigma_multiple": barrier_sigma_multiple,
                     "simulation_paths": simulation_paths, "simulation_seed": simulation_seed,
                     "allow_negative_tau": allow_negative_tau, "match_variance": match_variance,
                     "bias_correct_sigma": bias_correct_sigma, "downside_only": downside_only,
                     "calm_tolerance": calm_tolerance, "null_band": null_band,
                     "null_band_replicates": null_band_replicates, "null_band_seed": null_band_seed,
                     "drift_per_step": drift_per_step},
    })

    if verbose:
        print(f"H_real={real['H_real']:.6f} (loss {real['H_loss']:.4f} + pair {real['H_pair']:.4f}); "
              f"E0={cal['E0']:.6f} (loss {cal['E0_loss']:.4f} + pair {cal['E0_pair']:.4f}); kappa={real['kappa']:.4f}")
        if null_band is not None:
            print(f"null band [{real_diag['null_band_lo']:.6f}, {real_diag['null_band_hi']:.6f}], "
                  f"H_real percentile={real_diag['null_percentile']:.3f}, in band={real_diag['in_null_band']}")
        print(f"tau*={tau:.6f}  E(tau*)={cal['E']:.6f}  stability margin={cal['stability_margin']:.4f}")
        print(f"p0={real_diag['p0']:.4f}  p*={p_star:.4f}  q={q:.4f}  I*(q)={I_q:.6f}  "
              f"crash probability={crash_probability:.6e}")
    return result


# ===========================================================================
# PART 2: portfolio step (spec C5-C8)
# ===========================================================================
class PortfolioOptimizationError(RuntimeError):
    """Raised when the optimizer cannot produce weights that satisfy the KKT conditions."""


def ledoit_wolf_covariance(returns) -> tuple[np.ndarray, float, np.ndarray]:
    """Ledoit-Wolf shrinkage of the sample covariance toward (tr S / N) * I.  (C5)

    ``returns`` has shape (N, n): one row per stock, one column per day.
    Returns (Sigma_shrunk, delta, S) with S the sample covariance (divided by n,
    as in Ledoit and Wolf) and delta in [0, 1] the shrinkage intensity:

        F   = (tr S / N) I
        d^2 = ||S - F||^2,   b_bar^2 = (1/n^2) sum_k ||x_k x_k' - S||^2,   b^2 = min(b_bar^2, d^2)
        delta = b^2 / d^2,   Sigma_shrunk = delta F + (1 - delta) S

    (||A||^2 = trace(A A') / N; the 1/N cancels in delta.)
    """
    R = np.asarray(returns, dtype=float)
    if R.ndim != 2 or R.shape[0] < 1 or R.shape[1] < 2 or not np.isfinite(R).all():
        raise ValueError("returns must be a finite (N, n) array with n >= 2 observations.")
    N, n = R.shape
    X = (R - R.mean(axis=1, keepdims=True)).T                   # (n, N), demeaned
    S = X.T @ X / n
    F = (np.trace(S) / N) * np.eye(N)
    d2 = float(np.sum((S - F) ** 2)) / N
    # sum_k ||x_k x_k' - S||^2 = sum_k ||x_k||^4 - n ||S||^2   (exact identity)
    b_bar2 = max(0.0, float(np.sum(np.sum(X ** 2, axis=1) ** 2)) - n * float(np.sum(S ** 2))) / (n ** 2 * N)
    delta = 1.0 if d2 <= 0.0 else min(b_bar2, d2) / d2
    return delta * F + (1.0 - delta) * S, float(delta), S


def james_stein_shrinkage(m, v_bar: float, shrinkage="estimated") -> tuple[np.ndarray, float]:
    """Positive-part James-Stein shrinkage of m toward its cross-sectional mean.  (C6)

    s = max(0, 1 - (N - 3) * v_bar / sum_i (m_i - m_bar)^2),  m_shr = m_bar + s (m - m_bar).
    ``shrinkage`` may instead be a fixed number s in [0, 1] (ablation: 0 = all
    stocks get the same expected log-return, 1 = no shrinkage).
    """
    m = np.asarray(m, dtype=float)
    m_bar = float(m.mean())
    spread = float(np.sum((m - m_bar) ** 2))
    if isinstance(shrinkage, str):
        if shrinkage != "estimated":
            raise ValueError("return_shrinkage must be 'estimated' or a number in [0, 1].")
        if m.size < 4:
            raise ValueError("Estimated James-Stein shrinkage needs at least 4 stocks.")
        if not math.isfinite(v_bar) or v_bar < 0.0:
            raise ValueError("v_bar must be a finite, non-negative number.")
        s = 0.0 if spread <= 0.0 else max(0.0, 1.0 - (m.size - 3) * v_bar / spread)
    else:
        s = float(shrinkage)
        if not 0.0 <= s <= 1.0:
            raise ValueError("return_shrinkage must be 'estimated' or a number in [0, 1].")
    return m_bar + s * (m - m_bar), s


RETURN_TARGETS = ("cross_mean", "zero", "anchor", "bayes")
# How the crash penalty kappa_ldp * |B| * c_i is built (c_i per stock):
#   conditional  c_i = p_i(v*)                       spec C7 as written: crash chance of stock i
#                                                    GIVEN that a systemic crash happens
#   systemic     c_i = P(systemic crash) * p_i(v*)   the same, times how likely that crash is now
#                                                    (expected loss = probability x loss given crash)
#   excess       c_i = max(0, p_i(w*) - p_i(uniform)) extra crash chance of stock i in today's
#                                                    calibrated market compared with a calm market
CRASH_PENALTIES = ("conditional", "systemic", "excess")
# Drift removed from each path before stress is measured (calibration step 1.2):
#   prior   estimated per stock from the prior window (original rule; after a rally it is large,
#           so normal growth looks like a fall: found 13 Dec 2026 on the sector-ETF test)
#   zero    no drift removed
#   anchor  the long-run market drift log(1 + anchor_annual_return) per year, same for all stocks
CALIBRATION_DRIFTS = ("prior", "zero", "anchor")
TRADING_DAYS_PER_YEAR = 252
# Fixed before any comparison was run (13 Dec 2026): long-run US stock return with
# dividends, about 10% a year (stock prices here are dividend-adjusted).  Not tuned.
DEFAULT_ANCHOR_ANNUAL_RETURN = 0.10
# How much the true expected market return is assumed to vary over time (standard
# deviation, per year).  Used only by return_target="bayes".  Fixed in advance.
DEFAULT_ANCHOR_UNCERTAINTY = 0.04


def return_forecast_inputs(P_prior, P, K_prior: int, H: int) -> dict[str, Any]:
    """Data needed for the expected-return step, from the two price windows.

    m        = H * mu_hat, mu_hat = log(P_prior[:, -1] / P_prior[:, 0]) / K_prior (prior window, as in the calibration)
    V_h      = H * daily variance in the active window (divided by n, as in Ledoit-Wolf)
    v_bar    = mean_i H^2 var_prior_i / K_prior      (sampling variance of one stock's m_i)
    market_se2 = H^2 var(equal-weight daily market return, prior window) / K_prior
               (sampling variance of the market level m_bar; stocks move together, so
                this does NOT shrink like v_bar / N)
    """
    prior = np.asarray(P_prior, dtype=float)
    active = np.asarray(P, dtype=float)
    x_prior = np.diff(np.log(prior), axis=1)
    x_active = np.diff(np.log(active), axis=1)
    mu_hat = np.log(prior[:, K_prior] / prior[:, 0]) / K_prior
    var_daily = x_active.var(axis=1)
    return {
        "m": H * mu_hat,
        "V_h": H * var_daily,
        "v_bar": float(np.mean(H * H * x_prior.var(axis=1) / K_prior)),
        "market_se2": float(H * H * x_prior.mean(axis=0).var() / K_prior),
    }


def expected_returns(m, V_h, v_bar: float, market_se2: float, H: int, *, target: str = "cross_mean",
                     shrinkage="estimated", anchor_annual_return: float = DEFAULT_ANCHOR_ANNUAL_RETURN,
                     anchor_uncertainty: float = DEFAULT_ANCHOR_UNCERTAINTY) -> tuple[np.ndarray, np.ndarray, dict]:
    """Expected simple returns over the horizon, r_hat = exp(m_shr + V_h / 2) - 1.

    The estimate is split into a market level (common to all stocks) and each
    stock's deviation from it.  The deviation is always shrunk by James-Stein (C6).
    ``target`` says what happens to the market level:

      cross_mean  level = m_bar, the prior-window average (option a, the original C6)
      zero        whole vector shrunk toward 0: m_shr = s0 m, s0 = max(0, 1 - (N-2) v_bar / sum m_i^2)
      anchor      level chosen so that the average r_hat equals the long-run anchor
                  (1 + A)^(H/252) - 1; the data level is ignored
      bayes       level = w m_bar + (1 - w) L_anchor, w = tau_h^2 / (tau_h^2 + market_se2),
                  tau_h = anchor_uncertainty * H / 252

    Returns (r_hat, m_shr, info) with info = {"s_hat", "market_level_weight", "market_level"}.
    """
    if target not in RETURN_TARGETS:
        raise ValueError(f"return_target must be one of {RETURN_TARGETS}.")
    m = np.asarray(m, dtype=float)
    V_h = np.asarray(V_h, dtype=float)
    if V_h.shape != m.shape:
        raise ValueError("V_h must have one variance per stock.")
    for name, value in (("anchor_annual_return", anchor_annual_return), ("anchor_uncertainty", anchor_uncertainty)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
    if anchor_annual_return <= -1.0 or anchor_uncertainty < 0.0:
        raise ValueError("anchor_annual_return must be above -100% and anchor_uncertainty non-negative.")
    if not (math.isfinite(market_se2) and market_se2 >= 0.0):
        raise ValueError("market_se2 must be a finite, non-negative number.")

    if target == "zero":
        if isinstance(shrinkage, str):
            if shrinkage != "estimated":
                raise ValueError("return_shrinkage must be 'estimated' or a number in [0, 1].")
            if m.size < 3:
                raise ValueError("James-Stein shrinkage toward zero needs at least 3 stocks.")
            total = float(np.sum(m ** 2))
            s = 0.0 if total <= 0.0 else max(0.0, 1.0 - (m.size - 2) * v_bar / total)
        else:
            s = float(shrinkage)
            if not 0.0 <= s <= 1.0:
                raise ValueError("return_shrinkage must be 'estimated' or a number in [0, 1].")
        m_shr = s * m
        weight = math.nan
    else:
        cross, s = james_stein_shrinkage(m, v_bar, shrinkage)
        m_bar = float(m.mean())
        deviation = cross - m_bar
        if target == "cross_mean":
            m_shr, weight = cross, 1.0
        else:
            # level L with mean_i exp(L + deviation_i + V_i / 2) = (1 + A)^(H/252)
            log_anchor = H / TRADING_DAYS_PER_YEAR * math.log1p(anchor_annual_return)
            level_anchor = log_anchor - math.log(float(np.mean(np.exp(deviation + 0.5 * V_h))))
            if target == "anchor":
                weight = 0.0
            else:
                tau_h2 = (anchor_uncertainty * H / TRADING_DAYS_PER_YEAR) ** 2
                weight = 0.0 if tau_h2 == 0.0 else tau_h2 / (tau_h2 + market_se2)
            m_shr = weight * m_bar + (1.0 - weight) * level_anchor + deviation
    r_hat = np.exp(m_shr + 0.5 * V_h) - 1.0
    return r_hat, m_shr, {"s_hat": float(s), "market_level_weight": weight, "market_level": float(m_shr.mean())}


def stock_crash_probabilities(drift_per_step, sigma_window, omega_tilde, kappa: float, weights,
                              B: float) -> np.ndarray:
    """p_i = sum_s v_s * 1{ min_m X_{i,s}(m) <= B }   (C7)

    X_{i,s}(m) = drift_i * m + sigma_i * omega_tilde_s(m) / kappa.  omega_tilde
    (shape S x (K+1), column 0 is the start) has variance kappa^2 per unit time,
    so omega_tilde / kappa is a unit Brownian path and X has volatility sigma_i
    over the K-step window.  B is the physical (negative) barrier.
    """
    drift = np.asarray(drift_per_step, dtype=float)
    sigma = np.asarray(sigma_window, dtype=float)
    unit = np.asarray(omega_tilde, dtype=float) / kappa
    v = np.asarray(weights, dtype=float)
    steps = np.arange(unit.shape[1])
    p = np.empty(drift.size)
    for i in range(drift.size):
        crashed = (drift[i] * steps + sigma[i] * unit).min(axis=1) <= B
        p[i] = float(v @ crashed)
    return p


def kkt_residual(pi, r_tilde, Sigma, lam: float, cap: float, set_tol: float = 1e-9) -> tuple[float, float]:
    """Largest violation of the KKT conditions of  max pi.r - 0.5*lam*pi'Sigma pi
    s.t. 0 <= pi <= cap, sum(pi) <= 1.  Returns (residual, nu)."""
    pi = np.asarray(pi, dtype=float)
    g = np.asarray(r_tilde, dtype=float) - lam * (np.asarray(Sigma, dtype=float) @ pi)
    zero = pi <= set_tol
    capped = (pi >= cap - set_tol) & ~zero
    free = ~(zero | capped)
    slack = 1.0 - float(pi.sum())
    primal = max(0.0, -float(pi.min()), float(pi.max()) - cap, -slack)
    if slack > 1e-9:
        nu = 0.0                                    # budget not binding -> nu = 0
    elif free.any():
        nu = float(np.mean(g[free]))
    else:
        lo = max([0.0] + g[zero].tolist())
        hi = float(g[capped].min()) if capped.any() else math.inf
        nu = lo if lo <= hi else 0.5 * (lo + hi)
    nu = max(nu, 0.0)
    viol = [0.0]
    if free.any():
        viol.append(float(np.max(np.abs(g[free] - nu))))
    if zero.any():
        viol.append(float(np.max(g[zero] - nu)))
    if capped.any():
        viol.append(float(np.max(nu - g[capped])))
    return max(primal, max(viol)), nu


def _solve_on_active_set(r, Sigma, lam, cap, free, capped, budget):
    """Solve the KKT equations with a fixed guess of which weights are 0, free or at the cap."""
    pi = np.zeros(r.size)
    pi[capped] = cap
    F = np.flatnonzero(free)
    C = np.flatnonzero(capped)
    if F.size == 0:
        return pi, None
    rhs = r[F] - lam * (Sigma[np.ix_(F, C)] @ np.full(C.size, cap))
    A = lam * Sigma[np.ix_(F, F)]
    if budget:
        M = np.zeros((F.size + 1, F.size + 1))
        M[:F.size, :F.size] = A
        M[:F.size, F.size] = 1.0
        M[F.size, :F.size] = 1.0
        sol = np.linalg.solve(M, np.append(rhs, 1.0 - cap * C.size))
        pi[F] = sol[:F.size]
        return pi, float(sol[F.size])
    pi[F] = np.linalg.solve(A, rhs)
    return pi, 0.0


def solve_portfolio_qp(r_tilde, Sigma, lam: float, cap: float, *, kkt_tol: float = 1e-6,
                       max_active_set_steps: int | None = None) -> tuple[np.ndarray, float, float]:
    """Maximize J(pi) = pi.r_tilde - 0.5*lam*pi'Sigma pi  s.t. 0 <= pi_i <= cap, sum(pi) <= 1.

    Sigma must be symmetric positive definite and lam > 0, so the maximizer is
    unique.  Step 1: scipy SLSQP with the analytic gradient gives a close answer.
    Step 2: an active-set refinement solves the KKT equations exactly for the set
    of weights that are 0 / free / at the cap.  Step 3: the KKT residual is
    checked; above ``kkt_tol`` a PortfolioOptimizationError is raised.
    Returns (pi, nu, residual).
    """
    from scipy.optimize import minimize

    r = np.asarray(r_tilde, dtype=float)
    Sigma = np.asarray(Sigma, dtype=float)
    N = r.size
    if Sigma.shape != (N, N) or not np.isfinite(Sigma).all() or not np.isfinite(r).all():
        raise ValueError("r_tilde and Sigma must be finite with matching sizes.")
    if not (math.isfinite(lam) and lam > 0.0):
        raise ValueError("lambda_eff must be positive.")
    if not (math.isfinite(cap) and 0.0 < cap <= 1.0):
        raise ValueError("max_stock_weight must be greater than 0 and at most 1.")
    if not np.allclose(Sigma, Sigma.T, atol=1e-12) or float(np.linalg.eigvalsh(Sigma)[0]) <= 0.0:
        raise ValueError("Sigma must be symmetric positive definite.")

    def negative_J(x):
        return -(x @ r - 0.5 * lam * x @ Sigma @ x)

    def negative_grad(x):
        return -(r - lam * Sigma @ x)

    x0 = np.full(N, min(cap, 1.0 / N))
    res = minimize(negative_J, x0, jac=negative_grad, method="SLSQP",
                   bounds=[(0.0, cap)] * N,
                   constraints=[{"type": "ineq", "fun": lambda x: 1.0 - x.sum(),
                                 "jac": lambda x: -np.ones_like(x)}],
                   options={"ftol": 1e-15, "maxiter": 2000})
    x = np.clip(res.x, 0.0, cap)

    set_tol = 1e-7
    zero = x <= set_tol
    capped = (x >= cap - set_tol) & ~zero
    free = ~(zero | capped)
    budget = x.sum() >= 1.0 - 1e-7
    eps = 1e-12
    pi = x
    for _ in range(max_active_set_steps or 20 * N + 20):
        pi, nu = _solve_on_active_set(r, Sigma, lam, cap, free, capped, budget)
        if free.any() and pi[free].min() < -eps:                 # a free weight went negative
            j = np.flatnonzero(free)[np.argmin(pi[free])]
            free[j], zero[j] = False, True
            continue
        if free.any() and pi[free].max() > cap + eps:            # a free weight exceeds the cap
            j = np.flatnonzero(free)[np.argmax(pi[free])]
            free[j], capped[j] = False, True
            continue
        if not budget and pi.sum() > 1.0 + eps:                  # budget must bind
            budget = True
            continue
        if budget and nu is not None and nu < -eps:              # budget should not bind
            budget = False
            continue
        g = r - lam * (Sigma @ pi)
        nu_now = (nu if nu is not None else kkt_residual(pi, r, Sigma, lam, cap)[1]) if budget else 0.0
        if zero.any() and float(np.max(g[zero] - nu_now)) > eps:  # a zero weight wants to be bought
            j = np.flatnonzero(zero)[np.argmax(g[zero])]
            zero[j], free[j] = False, True
            continue
        if capped.any() and float(np.max(nu_now - g[capped])) > eps:   # a capped weight wants to shrink
            j = np.flatnonzero(capped)[np.argmin(g[capped])]
            capped[j], free[j] = False, True
            continue
        break
    pi = np.clip(pi, 0.0, cap)
    residual, nu = kkt_residual(pi, r, Sigma, lam, cap)
    if residual > kkt_tol:
        raise PortfolioOptimizationError(
            f"Portfolio optimizer did not satisfy the KKT conditions (residual {residual:.3g} > {kkt_tol:g}).")
    return pi, nu, residual


def run_algorithm_mode3_v2(
    P_prior,
    P,
    N: int,
    K_prior: int,
    K: int,
    k_target: int,
    lambda_risk: float = 5.0,
    kappa_ldp: float = 0.5,
    B: float = -0.10,
    *,
    max_stock_weight: float = 0.10,
    horizon_steps: int | None = None,
    return_shrinkage="estimated",
    return_target: str = "cross_mean",
    anchor_annual_return: float = DEFAULT_ANCHOR_ANNUAL_RETURN,
    anchor_uncertainty: float = DEFAULT_ANCHOR_UNCERTAINTY,
    rate_cap: float | None = 2.0,
    crash_penalty: str = "conditional",
    calibration_drift: str = "prior",
    simulation_paths: int = 1000,
    simulation_seed: int = 42,
    barrier_sigma_multiple: float | None = 2.0,
    downside_only: bool = True,
    null_band: tuple[float, float] | None = (0.0, 0.95),
    null_band_replicates: int = 2000,
    allow_negative_tau: bool = True,
    match_variance: bool = True,
    calm_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Mode 3 v2: repaired calibration (Part 1) + repaired portfolio step (Part 2).

    Same call signature and the same 'pi_star' / 'pi_cash' outputs as the capped
    Mode 3, so it can be passed as ``algorithm_runner`` to the backtest.  The
    defaults are the candidate setup of 13 Dec 2026 (to be approved by the
    supervisor): barrier = 2 x total volatility, downside co-movement energy,
    one-sided null band (only significant stress gives tau < 0).

    A calibration failure raises CalibrationInfeasible; an optimizer failure
    raises PortfolioOptimizationError.  Nothing is printed.
    """
    for name, value in (("lambda_risk", lambda_risk), ("kappa_ldp", kappa_ldp)):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
                or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
    if lambda_risk <= 0.0:
        raise ValueError("lambda_risk must be positive (the optimizer needs a strictly concave objective).")
    if kappa_ldp < 0.0:
        raise ValueError("kappa_ldp must not be negative.")
    cap = float(max_stock_weight)
    if not (math.isfinite(cap) and 0.0 < cap <= 1.0):
        raise ValueError("max_stock_weight must be greater than 0 and at most 1.")
    H = K if horizon_steps is None else horizon_steps
    if isinstance(H, bool) or not isinstance(H, (int, np.integer)) or H < 1:
        raise ValueError("horizon_steps must be a whole number of at least 1.")
    if rate_cap is not None and not (math.isfinite(rate_cap) and rate_cap >= 0.0):
        raise ValueError("rate_cap must be None or a non-negative number.")
    if return_target not in RETURN_TARGETS:
        raise ValueError(f"return_target must be one of {RETURN_TARGETS}.")
    if crash_penalty not in CRASH_PENALTIES:
        raise ValueError(f"crash_penalty must be one of {CRASH_PENALTIES}.")
    if calibration_drift not in CALIBRATION_DRIFTS:
        raise ValueError(f"calibration_drift must be one of {CALIBRATION_DRIFTS}.")
    # Drift removed before stress is measured: prior-window estimate (original), none,
    # or the long-run market drift that the anchor return target also uses.
    drift_per_step = {"prior": None, "zero": 0.0,
                      "anchor": math.log1p(anchor_annual_return) / TRADING_DAYS_PER_YEAR}[calibration_drift]

    # ---- Part 1: calibration (raises CalibrationInfeasible on failure) ----
    cal = run_calibration_v2(
        P_prior, P, N, K_prior, K, k_target, B=B,
        simulation_paths=simulation_paths, simulation_seed=simulation_seed,
        allow_negative_tau=allow_negative_tau, match_variance=match_variance,
        barrier_sigma_multiple=barrier_sigma_multiple, downside_only=downside_only,
        calm_tolerance=calm_tolerance, null_band=null_band, null_band_replicates=null_band_replicates,
        drift_per_step=drift_per_step)

    prior = np.asarray(P_prior, dtype=float)
    active = np.asarray(P, dtype=float)
    x_active = np.diff(np.log(active), axis=1)                  # (N, K) daily log-returns

    # ---- C5: covariance of the active window, shrunk, scaled to the horizon ----
    Sigma_daily, lw_delta, S_daily = ledoit_wolf_covariance(x_active)
    Sigma_h = H * Sigma_daily
    var_daily = np.diag(S_daily).copy()                         # sample variance per day (total, not idiosyncratic)
    V_h = H * var_daily                                         # total variance over the horizon

    # ---- C6: expected returns: James-Stein deviations + chosen market level ----
    inputs = return_forecast_inputs(prior, active, K_prior, H)   # m = H * mu_hat (same mu_hat as the calibration)
    r_hat, m_shr, level_info = expected_returns(
        inputs["m"], V_h, inputs["v_bar"], inputs["market_se2"], H, target=return_target,
        shrinkage=return_shrinkage, anchor_annual_return=anchor_annual_return,
        anchor_uncertainty=anchor_uncertainty)
    s_hat = level_info["s_hat"]

    # ---- C7: crash penalty in return units ----
    sigma_window = np.sqrt(K * var_daily)                       # volatility over the K-step window (T = 1)
    crash_args = (m_shr / H, sigma_window, cal["omega_tilde"], cal["kappa"])
    p_crash = stock_crash_probabilities(*crash_args, cal["v_star"], cal["B"])   # given a systemic crash
    systemic = float(cal["crash_probability"])                                 # P(>= k_target stocks crash)
    if crash_penalty == "conditional":
        crash_weight = p_crash
    elif crash_penalty == "systemic":
        crash_weight = systemic * p_crash
    else:
        S = cal["omega_tilde"].shape[0]
        p_now = stock_crash_probabilities(*crash_args, cal["w_star"], cal["B"])
        p_calm = stock_crash_probabilities(*crash_args, np.full(S, 1.0 / S), cal["B"])
        crash_weight = np.maximum(0.0, p_now - p_calm)
    loss_given_crash = abs(float(cal["B"]))
    r_tilde = r_hat - kappa_ldp * loss_given_crash * crash_weight
    I_used = cal["I_q"] if rate_cap is None else min(cal["I_q"], float(rate_cap))
    lambda_eff = float(lambda_risk) / (1.0 + I_used)

    # ---- optimizer ----
    pi, nu, residual = solve_portfolio_qp(r_tilde, Sigma_h, lambda_eff, cap)
    cash = max(0.0, 1.0 - float(pi.sum()))

    def objective(weights):
        return float(weights @ r_tilde - 0.5 * lambda_eff * weights @ Sigma_h @ weights)

    sum_sq = float(np.sum(pi ** 2))
    calibration_keys = ("tau", "p0", "p_star", "q", "I_q", "kappa", "H_real", "H_loss", "H_pair", "E0",
                        "stability_margin", "at_tau_cap", "in_null_band", "null_percentile",
                        "null_band_lo", "null_band_hi", "calibration_rule", "B", "crash_probability")
    effective_holdings = (float(pi.sum()) ** 2 / sum_sq) if sum_sq > 0.0 else 0.0
    # Flat scalar summary for the backtest / sweep CSV (one row per cutoff).
    diagnostics = {key: cal.get(key) for key in calibration_keys}
    diagnostics.update({
        "lambda_eff": lambda_eff, "I_q_used": I_used, "return_shrinkage": s_hat,
        "crash_penalty": crash_penalty, "systemic_crash_probability": systemic,
        "calibration_drift": calibration_drift, "calibration_drift_per_step": drift_per_step,
        "mean_crash_weight": float(np.mean(crash_weight)),
        "return_target": return_target, "market_level_weight": level_info["market_level_weight"],
        "market_level": level_info["market_level"],
        "covariance_shrinkage": lw_delta, "kkt_residual": residual, "cash_weight": cash,
        "stocks_held": int(np.sum(pi > 1e-6)), "effective_holdings": effective_holdings,
        "max_stock_weight_used": float(pi.max()), "mean_p_ldp": float(p_crash.mean()),
        "mean_r_hat": float(r_hat.mean()), "mean_crash_penalty": float(np.mean(r_hat - r_tilde)),
    })
    return {
        "diagnostics": diagnostics,
        "pi_star": pi.tolist(),
        "pi_cash": cash,
        "nu_star": nu,
        "kkt_residual": residual,
        "r_hat": r_hat.tolist(),
        "r_tilde": r_tilde.tolist(),
        "p_ldp": p_crash.tolist(),
        "lambda_eff": lambda_eff,
        "I_q_used": I_used,
        "return_shrinkage": s_hat,
        "covariance_shrinkage": lw_delta,
        "effective_holdings": effective_holdings,
        "score_optimal": objective(pi),
        "score_naive": objective(np.full(N, 1.0 / N)),
        "calibration": {key: cal.get(key) for key in calibration_keys},
        "settings": {"lambda_risk": lambda_risk, "kappa_ldp": kappa_ldp, "max_stock_weight": cap,
                     "horizon_steps": H, "return_shrinkage": return_shrinkage, "rate_cap": rate_cap,
                     "crash_penalty": crash_penalty, "calibration_drift": calibration_drift,
                     "return_target": return_target, "anchor_annual_return": anchor_annual_return,
                     "anchor_uncertainty": anchor_uncertainty,
                     **cal["settings"]},
    }
