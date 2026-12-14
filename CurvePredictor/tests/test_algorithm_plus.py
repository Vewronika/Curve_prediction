"""Tests for method/algorithm_plus.py (Mode 1+ and Mode 2+)."""
import math
import random
import unittest

import numpy as np
from scipy import integrate
from scipy.stats import binom, norm

from method import algorithm_fast as base
from method import algorithm_plus as plus


def _market(N=8, K_prior=30, K=30, seed=0, common=0.012, own=0.01, trend=0.0):
    rng = np.random.default_rng(seed)
    steps = K_prior + K
    market = rng.normal(0.0, common, (1, steps))
    shocks = market + rng.normal(0.0, own, (N, steps)) + trend
    log_prices = np.concatenate([np.zeros((N, 1)), np.cumsum(shocks, axis=1)], axis=1)
    prices = 100.0 * np.exp(log_prices)
    return prices[:, : K_prior + 1], prices[:, K_prior:]


class FactorTail(unittest.TestCase):
    def test_zero_correlation_is_the_binomial_tail(self):
        for k, N, p in ((3, 12, 0.1), (5, 20, 0.3), (1, 4, 0.02)):
            self.assertAlmostEqual(plus.factor_tail_probability(k, N, p, 0.0), base.binomial_tail_probability(k, N, p), places=12)

    def test_matches_direct_integration(self):
        def direct(k, N, p, rho):
            def integrand(z):
                p_z = norm.cdf((norm.ppf(p) - math.sqrt(rho) * z) / math.sqrt(1 - rho))
                return binom.sf(k - 1, N, p_z) * norm.pdf(z)
            return integrate.quad(integrand, -12, 12, limit=200)[0]

        for k, N, p, rho in ((3, 12, 0.05, 0.4), (6, 12, 0.1, 0.5), (32, 95, 0.08, 0.6), (3, 4, 0.2, 0.2)):
            self.assertAlmostEqual(plus.factor_tail_probability(k, N, p, rho), direct(k, N, p, rho), delta=2e-4)

    def test_correlation_raises_joint_crash_risk_and_edges(self):
        low = plus.factor_tail_probability(6, 12, 0.05, 0.0)
        high = plus.factor_tail_probability(6, 12, 0.05, 0.5)
        self.assertGreater(high, 20 * low)
        self.assertEqual(plus.factor_tail_probability(3, 12, 0.0, 0.5), 0.0)
        self.assertEqual(plus.factor_tail_probability(3, 12, 1.0, 0.5), 1.0)
        self.assertEqual(plus.factor_tail_probability(13, 12, 0.5, 0.5), 0.0)
        self.assertEqual(plus.factor_tail_probability(0, 12, 0.5, 0.5), 1.0)
        # negative correlation is treated as 0, very high is capped
        self.assertAlmostEqual(plus.factor_tail_probability(3, 12, 0.1, -0.3), plus.factor_tail_probability(3, 12, 0.1, 0.0))
        self.assertTrue(0.0 <= plus.factor_tail_probability(3, 12, 0.1, 1.5) <= 1.0)


class ModeOnePlus(unittest.TestCase):
    def test_same_as_research_construction(self):
        """Rebuild Mode 1+ step by step as research/mode12_underestimation/variants.py does."""
        P_prior, P = _market(N=12, seed=3)
        N, K_prior, K, B, k = 12, 30, 30, -0.10, 4
        dt = 1 / K
        mu = base._prior_drift(P_prior, K_prior)
        omega = base._centred_paths(P, mu, K)
        sig_total = math.sqrt(np.sum(np.diff(omega, axis=1) ** 2) / (N * K * dt))
        H_real = base._realised_energy(omega, B, base.ALPHA, base.GAMMA, dt)
        paths = base._synthetic_paths(K, sig_total * math.sqrt(dt))
        z = np.random.default_rng(7).standard_normal(base.N_PATHS)
        paths = paths + np.arange(K + 1)[None, :] * (sig_total * math.sqrt(dt) / math.sqrt(K_prior)) * z[:, None]
        L, d, W = base._synthetic_loss_and_interaction(paths, B, base.ALPHA, base.GAMMA, dt)
        _, w = base.find_beta_star(H_real, L, W)
        r = np.diff(np.log(P), axis=1)
        c = np.corrcoef(r)
        rho = float(np.mean(c[np.triu_indices(N, 1)]))
        expected = plus.factor_tail_probability(k, N, float(w @ d), rho)

        result = plus.run_algorithm_mode1_plus(P_prior, P, N, K_prior, K, k, B)
        self.assertAlmostEqual(result["crash_probability"], expected, places=12)
        self.assertAlmostEqual(result["rho"], rho, places=12)

    def test_higher_than_the_original_on_a_market_with_a_common_factor(self):
        P_prior, P = _market(N=12, seed=1, common=0.015, own=0.008)
        original = base.run_algorithm_fast(P_prior, P, 12, 30, 30, 4, -0.10)
        improved = plus.run_algorithm_mode1_plus(P_prior, P, 12, 30, 30, 4, -0.10)
        self.assertGreater(improved["p_star"], original["p_star"])
        self.assertGreater(improved["crash_probability"], original["crash_probability"])
        self.assertGreater(improved["crash_probability"], improved["crash_probability_independent"])

    def test_output_keys_and_k_monotonicity(self):
        P_prior, P = _market()
        calibration = plus.calibrate_mode1_plus(P_prior, P, 8, 30, 30, -0.08)
        probabilities = [plus.predict_plus(calibration, k)["crash_probability"] for k in range(3, 9)]
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(probabilities, probabilities[1:])))
        result = plus.predict_plus(calibration, 3)
        for key in ("k", "N", "q", "p_star", "I_q", "exponent", "underflow_flag", "crash_probability",
                    "log_crash_probability", "rho", "crash_probability_independent"):
            self.assertIn(key, result)
        self.assertTrue(0.0 <= result["crash_probability"] <= 1.0)

    def test_repeatable_and_leaves_global_random_state_alone(self):
        P_prior, P = _market(seed=5)
        random.seed(123)
        before = random.random()
        random.seed(123)
        first = plus.run_algorithm_mode1_plus(P_prior, P, 8, 30, 30, 3, -0.05)
        self.assertEqual(random.random(), before)
        second = plus.run_algorithm_mode1_plus(P_prior, P, 8, 30, 30, 3, -0.05)
        self.assertEqual(first["crash_probability"], second["crash_probability"])

    def test_without_prior_window_there_is_no_trend_error(self):
        paths = plus._synthetic_paths_with_trend_error(10, 0, 0.02)
        np.testing.assert_array_equal(paths, base._synthetic_paths(10, 0.02))


class ModeTwoPlus(unittest.TestCase):
    def test_runs_and_differs_from_mode_one_plus(self):
        P_prior, P = _market(N=10, seed=2)
        result = plus.run_algorithm_mode2_plus(P_prior, P, 10, 30, 30, 3, -0.10)
        self.assertTrue(0.0 <= result["crash_probability"] <= 1.0)
        self.assertGreater(result["rho"], 0.0)
        self.assertNotAlmostEqual(result["crash_probability"],
                                  plus.run_algorithm_mode1_plus(P_prior, P, 10, 30, 30, 3, -0.10)["crash_probability"])

    def test_prior_correlation_matches_original_mode2_formula(self):
        rng = np.random.default_rng(0)
        increments = rng.normal(size=(6, 30)) + rng.normal(size=(1, 30))
        c = np.corrcoef(increments)
        expected = max(0.0, float(np.mean(c[np.triu_indices(6, 1)])))
        self.assertAlmostEqual(plus._prior_correlation_as_in_mode2(increments), expected, places=12)

    def test_higher_than_the_original_on_a_market_with_a_common_factor(self):
        P_prior, P = _market(N=12, seed=1, common=0.015, own=0.008)
        original = base.run_algorithm_mode2_fast(P_prior, P, 12, 30, 30, 4, -0.10)
        improved = plus.run_algorithm_mode2_plus(P_prior, P, 12, 30, 30, 4, -0.10)
        self.assertGreater(improved["crash_probability"], original["crash_probability"])


if __name__ == "__main__":
    unittest.main()
