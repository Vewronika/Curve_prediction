"""Checks that method/algorithm_fast.py gives the same results as method/algorithm.py.

The fast version only changes how the arithmetic is done (numpy arrays instead
of Python loops), so every output must match the original up to tiny rounding
differences.
"""
import contextlib
import io
import math
import random
import unittest

import numpy as np

from method import algorithm
from method.algorithm_fast import run_algorithm_fast, run_algorithm_mode2_fast

# Rounding differences between the two versions are around 1e-12; the
# bisection tolerances inside the algorithm are 1e-6, so this is a safe margin.
PROBABILITY_TOLERANCE = 1e-6


def _quiet(function, *args, **kwargs):
    """Run the original algorithm without its progress printing."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _market(seed, N, K_prior, K, volatility, drift=0.0, common_share=0.0):
    """Random price paths: prior window and active window share one boundary day."""
    rng = np.random.default_rng(seed)
    steps = K_prior + K
    common = rng.normal(0.0, volatility, steps)
    own = rng.normal(0.0, volatility, (N, steps))
    asset_drifts = rng.normal(drift, abs(drift) + 0.002, N)
    log_returns = asset_drifts[:, None] + common_share * common[None, :] + own
    log_prices = np.concatenate([np.zeros((N, 1)), np.cumsum(log_returns, axis=1)], axis=1)
    prices = 100.0 * np.exp(log_prices)
    return prices[:, : K_prior + 1], prices[:, K_prior:]


CASES = [
    # (seed, N, K_prior, K, k_target, B, daily volatility, drift, common share)
    (1, 10, 30, 30, 3, -0.10, 0.02, 0.0, 0.0),
    (2, 10, 30, 30, 3, -0.10, 0.005, 0.001, 0.0),   # calm market, tiny probability
    (3, 20, 60, 30, 5, -0.20, 0.03, -0.002, 0.5),   # falling, correlated market
    (4, 30, 30, 30, 10, -0.10, 0.02, 0.0, 0.8),     # strongly correlated
    (5, 8, 20, 40, 3, -0.05, 0.015, 0.0005, 0.3),
    (6, 15, 30, 20, 8, -0.30, 0.04, -0.001, 0.2),
    (7, 5, 10, 10, 3, -0.10, 0.01, 0.0, 0.0),
    (8, 40, 30, 30, 20, -0.15, 0.025, 0.0, 0.6),
]


class FastMatchesOriginal(unittest.TestCase):
    def _compare(self, original, fast):
        self.assertEqual(set(original), set(fast))
        self.assertEqual(original["k"], fast["k"])
        self.assertEqual(original["N"], fast["N"])
        self.assertEqual(original["underflow_flag"], fast["underflow_flag"])
        for key in ("q", "p_star", "I_q", "exponent", "crash_probability"):
            self.assertTrue(
                math.isclose(original[key], fast[key], rel_tol=PROBABILITY_TOLERANCE, abs_tol=1e-9),
                f"{key}: original {original[key]!r} vs fast {fast[key]!r}",
            )

    def test_mode1_matches_original(self):
        for seed, N, K_prior, K, k_target, B, vol, drift, common in CASES:
            with self.subTest(seed=seed, N=N, K=K):
                prior, active = _market(seed, N, K_prior, K, vol, drift, common)
                original = _quiet(
                    algorithm.run_algorithm, prior.tolist(), active.tolist(), N, K_prior, K, k_target, B
                )
                fast = run_algorithm_fast(prior, active, N, K_prior, K, k_target, B)
                self._compare(original, fast)

    def test_mode2_matches_original(self):
        for seed, N, K_prior, K, k_target, B, vol, drift, common in CASES:
            with self.subTest(seed=seed, N=N, K=K):
                prior, active = _market(seed, N, K_prior, K, vol, drift, common)
                original = _quiet(
                    algorithm.run_algorithm_mode2, prior.tolist(), active.tolist(), N, K_prior, K, k_target, B
                )
                fast = run_algorithm_mode2_fast(prior, active, N, K_prior, K, k_target, B)
                self._compare(original, fast)

    def test_accepts_nested_lists_like_the_original(self):
        prior, active = _market(11, 6, 15, 15, 0.02)
        from_lists = run_algorithm_fast(prior.tolist(), active.tolist(), 6, 15, 15, 3, -0.1)
        from_arrays = run_algorithm_fast(prior, active, 6, 15, 15, 3, -0.1)
        self.assertEqual(from_lists, from_arrays)

    def test_does_not_change_global_random_state(self):
        prior, active = _market(12, 6, 15, 15, 0.02)
        random.seed(123)
        expected_next = random.random()
        random.seed(123)
        run_algorithm_fast(prior, active, 6, 15, 15, 3, -0.1)
        self.assertEqual(random.random(), expected_next)


class Mode1DriftFix(unittest.TestCase):
    """Mode 1 must remove each asset's own prior-window drift.

    If every asset gets an extra steady trend that continues through both
    windows, the estimated drift absorbs it and the centred paths do not
    change, so the crash probability must stay the same. Before the fix only
    the last asset's drift was removed and this test failed.
    """

    def _with_extra_trends(self, prior, active, K_prior, trends):
        N = prior.shape[0]
        total = np.concatenate([prior, active[:, 1:]], axis=1)
        steps = np.arange(total.shape[1], dtype=float)
        trended = total * np.exp(trends[:, None] * steps[None, :])
        return trended[:, : K_prior + 1], trended[:, K_prior:]

    def test_each_asset_trend_is_removed(self):
        N, K_prior, K = 10, 30, 30
        prior, active = _market(21, N, K_prior, K, 0.02)
        trends = np.linspace(-0.008, -0.002, N)
        trended_prior, trended_active = self._with_extra_trends(prior, active, K_prior, trends)

        for runner in (
            lambda p, a: _quiet(algorithm.run_algorithm, p.tolist(), a.tolist(), N, K_prior, K, 3, -0.1),
            lambda p, a: run_algorithm_fast(p, a, N, K_prior, K, 3, -0.1),
        ):
            base = runner(prior, active)
            shifted = runner(trended_prior, trended_active)
            self.assertTrue(
                math.isclose(base["crash_probability"], shifted["crash_probability"], rel_tol=1e-6, abs_tol=1e-9)
            )
            self.assertTrue(math.isclose(base["p_star"], shifted["p_star"], rel_tol=1e-6, abs_tol=1e-9))


class NoCrossingPaths(unittest.TestCase):
    """p* = 0 (no synthetic path crosses B): probability 0 and log probability -inf.

    Before the fix I*(q) came out as 0, so log_crash_probability = -N * I*(q) = 0,
    which reads as probability 1.
    """

    def test_all_modes_report_an_impossible_crash_consistently(self):
        from method import algorithm_plus

        P_prior, P = _market(11, 10, 30, 30, 0.005)
        args = (P_prior, P, 10, 30, 30, 3, -0.30)
        runs = {
            "mode1": _quiet(algorithm.run_algorithm, P_prior.tolist(), P.tolist(), *args[2:]),
            "mode2": _quiet(algorithm.run_algorithm_mode2, P_prior.tolist(), P.tolist(), *args[2:]),
            "mode1_fast": run_algorithm_fast(*args),
            "mode2_fast": run_algorithm_mode2_fast(*args),
            "mode1_plus": algorithm_plus.run_algorithm_mode1_plus(*args),
            "mode2_plus": algorithm_plus.run_algorithm_mode2_plus(*args),
        }
        for name, result in runs.items():
            with self.subTest(name):
                self.assertEqual(result["p_star"], 0.0)
                self.assertEqual(result["crash_probability"], 0.0)
                self.assertEqual(result["I_q"], math.inf)
                self.assertEqual(result["log_crash_probability"], -math.inf)
                self.assertTrue(result["underflow_flag"])

    def test_positive_p_star_is_unchanged_by_the_fix(self):
        P_prior, P = _market(1, 10, 30, 30, 0.02)
        result = run_algorithm_fast(P_prior, P, 10, 30, 30, 3, -0.10)
        self.assertGreater(result["p_star"], 0.0)
        self.assertTrue(math.isfinite(result["I_q"]))
        self.assertTrue(math.isfinite(result["log_crash_probability"]))


if __name__ == "__main__":
    unittest.main()
