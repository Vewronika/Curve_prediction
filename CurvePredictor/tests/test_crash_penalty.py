"""Tests for the crash_penalty option of run_algorithm_mode3_v2."""
import unittest

import numpy as np

from method import algorithm_mode3_v2 as v2

FAST = dict(simulation_paths=200, null_band_replicates=200, max_stock_weight=0.3, return_target="anchor")


def _windows(seed=3, N=8, K=40, common=0.0):
    """Independent stocks (common=0) or stocks with a shared factor."""
    rng = np.random.default_rng(seed)

    def prices(start):
        factor = rng.normal(0.0, 0.01, 2 * K)
        steps = 0.0003 + common * factor[None, :] + rng.normal(0.0, 0.015, (N, 2 * K))
        return np.exp(np.concatenate([np.zeros((N, 1)), np.cumsum(steps, axis=1)], axis=1)) * 100.0

    path = prices(0)
    return path[:, :K + 1], path[:, K:], N, K


class CrashPenaltyOption(unittest.TestCase):
    def test_default_is_the_spec_penalty(self):
        prior, active, N, K = _windows()
        default = v2.run_algorithm_mode3_v2(prior, active, N, K, K, 2, **FAST)
        explicit = v2.run_algorithm_mode3_v2(prior, active, N, K, K, 2, crash_penalty="conditional", **FAST)
        self.assertEqual(default["pi_star"], explicit["pi_star"])
        self.assertEqual(default["diagnostics"]["crash_penalty"], "conditional")
        self.assertAlmostEqual(default["diagnostics"]["mean_crash_weight"], float(np.mean(default["p_ldp"])))

    def test_systemic_multiplies_by_the_crash_probability(self):
        prior, active, N, K = _windows(4)
        cond = v2.run_algorithm_mode3_v2(prior, active, N, K, K, 2, crash_penalty="conditional", **FAST)
        syst = v2.run_algorithm_mode3_v2(prior, active, N, K, K, 2, crash_penalty="systemic", **FAST)
        P = syst["diagnostics"]["systemic_crash_probability"]
        self.assertTrue(0.0 <= P <= 1.0)
        self.assertAlmostEqual(P, syst["calibration"]["crash_probability"])
        np.testing.assert_allclose(syst["p_ldp"], cond["p_ldp"])          # same conditional p_i
        penalty_c = np.subtract(cond["r_hat"], cond["r_tilde"])
        penalty_s = np.subtract(syst["r_hat"], syst["r_tilde"])
        np.testing.assert_allclose(penalty_s, P * penalty_c, atol=1e-12)
        self.assertTrue(np.all(penalty_s <= penalty_c + 1e-12))

    def test_excess_is_zero_when_the_market_is_calm(self):
        prior, active, N, K = _windows(5)
        out = v2.run_algorithm_mode3_v2(prior, active, N, K, K, 2, crash_penalty="excess",
                                        null_band=(0.0, 1.0), **FAST)   # band (0, 1): always "calm"
        self.assertTrue(out["diagnostics"]["in_null_band"])
        self.assertEqual(out["diagnostics"]["tau"], 0.0)
        np.testing.assert_allclose(out["r_tilde"], out["r_hat"])
        self.assertEqual(out["diagnostics"]["mean_crash_weight"], 0.0)
        self.assertAlmostEqual(sum(out["pi_star"]) + out["pi_cash"], 1.0)

    def test_excess_is_never_negative(self):
        prior, active, N, K = _windows(6, common=1.5)
        out = v2.run_algorithm_mode3_v2(prior, active, N, K, K, 2, crash_penalty="excess", null_band=None, **FAST)
        self.assertTrue(np.all(np.subtract(out["r_hat"], out["r_tilde"]) >= 0.0))

    def test_invalid_choice(self):
        prior, active, N, K = _windows()
        with self.assertRaises(ValueError):
            v2.run_algorithm_mode3_v2(prior, active, N, K, K, 2, crash_penalty="always", **FAST)


if __name__ == "__main__":
    unittest.main()
