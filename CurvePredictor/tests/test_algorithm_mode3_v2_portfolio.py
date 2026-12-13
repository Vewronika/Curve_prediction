"""Tests for Part 2 (portfolio step) of Mode 3 v2.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m unittest tests.test_algorithm_mode3_v2_portfolio -v
"""
import functools
import math
import unittest

import numpy as np
import pandas as pd

from application.mode3_backtest import Mode3BacktestConfig, run_mode3_backtest
from method import algorithm_mode3_capped as old
from method import algorithm_mode3_v2 as v2


def _one_factor_prices(N, n, rho, vol, rng, drift=0.10, shock=0.0):
    dt = 1.0 / 252
    market = rng.standard_normal(n)
    idio = rng.standard_normal((N, n))
    drifts = drift + 0.3 * rng.standard_normal((N, 1))          # different trends per stock
    inc = vol * math.sqrt(dt) * (math.sqrt(rho) * market + math.sqrt(1 - rho) * idio) + drifts * dt
    inc[:, n // 2:] += shock * dt
    return 100.0 * np.exp(np.hstack([np.zeros((N, 1)), np.cumsum(inc, axis=1)]))


def _random_covariance(N, rng, rho=0.4):
    vols = rng.uniform(0.15, 0.5, N)
    corr = rho * np.ones((N, N)) + (1 - rho) * np.eye(N)
    return np.outer(vols, vols) * corr


class TestLedoitWolf(unittest.TestCase):
    def test_matches_explicit_formula(self):
        rng = np.random.default_rng(0)
        N, n = 6, 40
        R = rng.standard_normal((N, n)) * 0.02
        Sigma, delta, S = v2.ledoit_wolf_covariance(R)
        X = (R - R.mean(axis=1, keepdims=True)).T
        S_loop = sum(np.outer(x, x) for x in X) / n
        F = np.trace(S_loop) / N * np.eye(N)
        d2 = np.sum((S_loop - F) ** 2) / N
        b2 = sum(np.sum((np.outer(x, x) - S_loop) ** 2) / N for x in X) / n ** 2
        expected_delta = min(b2, d2) / d2
        np.testing.assert_allclose(S, S_loop, atol=1e-15)
        self.assertAlmostEqual(delta, expected_delta, places=12)
        np.testing.assert_allclose(Sigma, expected_delta * F + (1 - expected_delta) * S_loop, atol=1e-15)

    def test_positive_definite_even_with_more_stocks_than_days(self):
        rng = np.random.default_rng(1)
        Sigma, delta, S = v2.ledoit_wolf_covariance(rng.standard_normal((40, 20)) * 0.02)
        self.assertTrue(0.0 < delta <= 1.0)
        self.assertLess(np.linalg.eigvalsh(S)[0], 1e-12)          # sample covariance is singular
        self.assertGreater(np.linalg.eigvalsh(Sigma)[0], 0.0)     # shrunk covariance is not


class TestJamesStein(unittest.TestCase):
    def test_shrinkage_weight_is_in_unit_interval_and_fixed_values_work(self):
        m = np.array([0.30, -0.10, 0.05, 0.20, 0.00, 0.15])
        for v_bar in (0.0, 1e-4, 0.01, 1.0):
            m_shr, s = v2.james_stein_shrinkage(m, v_bar)
            self.assertTrue(0.0 <= s <= 1.0)
            np.testing.assert_allclose(m_shr, m.mean() + s * (m - m.mean()))
        self.assertEqual(v2.james_stein_shrinkage(m, 0.0)[1], 1.0)      # no noise: no shrinkage
        self.assertEqual(v2.james_stein_shrinkage(m, 10.0)[1], 0.0)     # pure noise: full shrinkage
        equal, s0 = v2.james_stein_shrinkage(m, 0.01, 0.0)
        np.testing.assert_allclose(equal, np.full(m.size, m.mean()))    # T7: s = 0 gives equal returns
        same, s1 = v2.james_stein_shrinkage(m, 0.01, 1.0)
        np.testing.assert_allclose(same, m)

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            v2.james_stein_shrinkage([0.1, 0.2, 0.3], 0.01)            # needs N >= 4
        for bad in (-0.1, 1.5, "half"):
            with self.assertRaises(ValueError):
                v2.james_stein_shrinkage([0.1, 0.2, 0.3, 0.4], 0.01, bad)


class TestStockCrashProbabilities(unittest.TestCase):
    def test_matches_plain_loops(self):
        rng = np.random.default_rng(2)
        S, K, kappa = 50, 30, 1.3
        omega = np.hstack([np.zeros((S, 1)), np.cumsum(rng.standard_normal((S, K)) * kappa / math.sqrt(K), axis=1)])
        v = rng.dirichlet(np.ones(S))
        drift = np.array([0.001, -0.002, 0.0])
        sigma = np.array([0.2, 0.3, 0.5])
        B = -0.15
        p = v2.stock_crash_probabilities(drift, sigma, omega, kappa, v, B)
        for i in range(3):
            expected = sum(v[s] for s in range(S)
                           if min(drift[i] * m + sigma[i] * omega[s, m] / kappa for m in range(K + 1)) <= B)
            self.assertAlmostEqual(p[i], expected, places=12)

    def test_more_volatility_means_more_crashes(self):
        rng = np.random.default_rng(3)
        S, K = 2000, 50
        omega = np.hstack([np.zeros((S, 1)), np.cumsum(rng.standard_normal((S, K)) / math.sqrt(K), axis=1)])
        p = v2.stock_crash_probabilities(np.zeros(3), np.array([0.1, 0.3, 0.6]), omega, 1.0,
                                         np.full(S, 1.0 / S), -0.3)
        self.assertLess(p[0], p[1])
        self.assertLess(p[1], p[2])
        self.assertAlmostEqual(p[1], math.erfc(1.0 / math.sqrt(2)), delta=0.04)   # 2*Phi(-1), discrete monitoring


class TestPortfolioQP(unittest.TestCase):
    def _old_closed_form(self, mu_hat, sigma_hat, lam, I_q, cap, K=20):
        S = 5
        omega = [[0.0] * (K + 1) for _ in range(S)]
        return old.solve_ldp_portfolio(mu_hat, sigma_hat, omega, [1.0 / S] * S, I_q, K, 1.0, -0.10,
                                       lambda_risk=lam, kappa_ldp=0.5, wp=1.0, max_stock_weight=cap)

    def test_diagonal_case_reproduces_old_closed_form(self):
        # T5: diagonal Sigma, no shrinkage -> the old bisection-on-nu weights
        mu_hat = [0.010, 0.006, 0.002, -0.001, 0.008, 0.004]
        sigma_hat = [0.25, 0.20, 0.30, 0.15, 0.40, 0.22]
        for lam, cap in ((1.0, 1.0), (1.0, 0.30), (1.0, 0.10), (60.0, 1.0), (60.0, 0.20)):
            ref = self._old_closed_form(mu_hat, sigma_hat, lam, 0.2, cap)
            Sigma = np.diag(np.square(sigma_hat))
            pi, nu, residual = v2.solve_portfolio_qp(np.array(ref["r_hat"]), Sigma, ref["lambda_eff"], cap)
            np.testing.assert_allclose(pi, ref["pi_star"], atol=1e-6, err_msg=f"lam={lam} cap={cap}")
            self.assertAlmostEqual(1.0 - pi.sum(), ref["pi_cash"], delta=1e-6)
            self.assertLess(residual, 1e-9)

    def test_weights_feasible_kkt_and_better_than_random_portfolios(self):
        # T6
        rng = np.random.default_rng(4)
        for trial in range(8):
            N = int(rng.integers(3, 25))
            Sigma = _random_covariance(N, rng)
            r = rng.normal(0.08, 0.15, N)
            cap = float(rng.choice([0.1, 0.25, 0.5, 1.0]))
            lam = float(rng.choice([0.5, 2.0, 5.0, 10.0]))
            pi, nu, residual = v2.solve_portfolio_qp(r, Sigma, lam, cap)
            self.assertTrue((pi >= 0.0).all() and (pi <= cap + 1e-12).all())
            self.assertLessEqual(pi.sum(), 1.0 + 1e-12)
            self.assertLess(residual, 1e-6)
            J = pi @ r - 0.5 * lam * pi @ Sigma @ pi
            for _ in range(300):
                x = np.minimum(rng.dirichlet(np.ones(N)) * rng.uniform(0, 1), cap)
                self.assertGreaterEqual(J, x @ r - 0.5 * lam * x @ Sigma @ x - 1e-12)

    def test_all_negative_returns_give_all_cash(self):
        rng = np.random.default_rng(5)
        pi, nu, _ = v2.solve_portfolio_qp(-np.abs(rng.normal(0.05, 0.02, 6)), _random_covariance(6, rng), 2.0, 0.5)
        np.testing.assert_allclose(pi, 0.0, atol=1e-12)
        self.assertEqual(nu, 0.0)

    def test_correlation_is_rewarded_with_diversification(self):
        # two identical stocks and one uncorrelated stock with the same return and volatility:
        # the uncorrelated one must get more weight than each of the twins
        Sigma = 0.04 * np.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 1.0]])
        pi, _, _ = v2.solve_portfolio_qp(np.full(3, 0.10), Sigma, 5.0, 1.0)
        self.assertGreater(pi[2], pi[0] + 1e-6)
        self.assertAlmostEqual(pi[0], pi[1], places=10)

    def test_invalid_inputs(self):
        good = np.eye(3) * 0.04
        with self.assertRaises(ValueError):
            v2.solve_portfolio_qp(np.ones(3), good, 0.0, 0.5)
        with self.assertRaises(ValueError):
            v2.solve_portfolio_qp(np.ones(3), good, 1.0, 0.0)
        with self.assertRaises(ValueError):
            v2.solve_portfolio_qp(np.ones(3), np.ones((3, 3)), 1.0, 0.5)      # singular
        with self.assertRaises(ValueError):
            v2.solve_portfolio_qp(np.ones(3), np.eye(2), 1.0, 0.5)


class TestRunAlgorithmMode3V2(unittest.TestCase):
    FAST = dict(simulation_paths=300, null_band_replicates=300)

    def _market(self, seed=7, rho=0.4, shock=0.0, N=30, Kp=63, K=63):
        prices = _one_factor_prices(N, Kp + K, rho, 0.30, np.random.default_rng(seed), shock=shock)
        return prices[:, :Kp + 1], prices[:, Kp:], N, Kp, K

    def test_output_is_a_valid_allocation(self):
        prior, active, N, Kp, K = self._market()
        out = v2.run_algorithm_mode3_v2(prior, active, N, Kp, K, 6, max_stock_weight=0.2, **self.FAST)
        pi = np.array(out["pi_star"])
        self.assertEqual(pi.shape, (N,))
        self.assertTrue((pi >= 0.0).all() and (pi <= 0.2 + 1e-12).all())
        self.assertAlmostEqual(pi.sum() + out["pi_cash"], 1.0, places=12)
        self.assertLess(out["kkt_residual"], 1e-6)
        self.assertTrue(0.0 <= out["return_shrinkage"] <= 1.0)
        self.assertTrue(0.0 <= out["covariance_shrinkage"] <= 1.0)
        self.assertGreaterEqual(out["score_optimal"], out["score_naive"] - 1e-12) if 1.0 / N <= 0.2 else None
        for key in ("tau", "p0", "p_star", "I_q", "in_null_band", "calibration_rule", "kappa"):
            self.assertIn(key, out["calibration"])

    def test_same_seed_gives_identical_weights(self):
        prior, active, N, Kp, K = self._market()
        a = v2.run_algorithm_mode3_v2(prior, active, N, Kp, K, 6, **self.FAST)
        b = v2.run_algorithm_mode3_v2(prior, active, N, Kp, K, 6, **self.FAST)
        self.assertEqual(a["pi_star"], b["pi_star"])

    def test_ablation_switches(self):
        prior, active, N, Kp, K = self._market()
        no_penalty = v2.run_algorithm_mode3_v2(prior, active, N, Kp, K, 6, kappa_ldp=0.0, **self.FAST)
        np.testing.assert_allclose(no_penalty["r_tilde"], no_penalty["r_hat"])
        equal = v2.run_algorithm_mode3_v2(prior, active, N, Kp, K, 6, return_shrinkage=0.0, **self.FAST)
        self.assertEqual(equal["return_shrinkage"], 0.0)
        no_rate = v2.run_algorithm_mode3_v2(prior, active, N, Kp, K, 6, lambda_risk=4.0, rate_cap=0.0, **self.FAST)
        self.assertEqual(no_rate["lambda_eff"], 4.0)

    def test_rate_cap_bounds_the_risk_aversion_drop(self):
        prior, active, N, Kp, K = self._market()
        out = v2.run_algorithm_mode3_v2(prior, active, N, Kp, K, 6, lambda_risk=5.0, rate_cap=0.05, **self.FAST)
        self.assertLessEqual(out["I_q_used"], 0.05)
        self.assertGreaterEqual(out["lambda_eff"], 5.0 / 1.05 - 1e-12)

    def test_calibration_failure_is_raised_not_hidden(self):
        for seed in range(30):
            prior, active, N, Kp, K = self._market(seed=seed, rho=0.5, shock=-0.4, Kp=126, K=126)
            try:
                v2.run_algorithm_mode3_v2(prior, active, N, Kp, K, 3, allow_negative_tau=False,
                                          barrier_sigma_multiple=None, downside_only=False, null_band=None,
                                          simulation_paths=100)
            except v2.CalibrationInfeasible as exc:
                self.assertEqual(exc.reason, "above_E_inf")
                return
        self.fail("expected a stressed market to fail the old sign rule")

    def test_invalid_arguments(self):
        prior, active, N, Kp, K = self._market()
        for kwargs in (dict(lambda_risk=0.0), dict(kappa_ldp=-1.0), dict(max_stock_weight=0.0),
                       dict(horizon_steps=0), dict(rate_cap=-1.0), dict(return_shrinkage=2.0)):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                v2.run_algorithm_mode3_v2(prior, active, N, Kp, K, 6, **kwargs, **self.FAST)

    def test_works_as_backtest_runner(self):
        rng = np.random.default_rng(8)
        N, Kp, K, horizon = 12, 63, 63, 21
        prices = _one_factor_prices(N, Kp + K + horizon, 0.4, 0.3, rng)
        dates = pd.bdate_range("2024-01-02", periods=Kp + K + horizon + 1)
        frame = pd.DataFrame(prices.T, index=dates, columns=[f"S{i}" for i in range(N)])
        config = Mode3BacktestConfig(cutoff=dates[Kp + K], k_prior=Kp, k=K, k_target=3, horizon=horizon,
                                     lambda_risk=5.0, kappa_ldp=0.5)
        runner = functools.partial(v2.run_algorithm_mode3_v2, max_stock_weight=0.3, **self.FAST)
        result = run_mode3_backtest(frame, config, algorithm_runner=runner)
        self.assertTrue(result.succeeded, result.error_message)
        self.assertAlmostEqual(sum(result.ticker_weights.values()) + result.cash_weight, 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
