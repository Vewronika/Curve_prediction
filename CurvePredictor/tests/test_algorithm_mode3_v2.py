"""Tests for Part 1 (calibration repair) of Mode 3 v2.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m unittest tests.test_algorithm_mode3_v2 -v
"""
import math
import unittest

import numpy as np

from method import algorithm_mode3_capped as old
from method import algorithm_mode3_v2 as v2


def _one_factor_prices(N, n, rho, vol, rng, drift=0.10, shock=0.0):
    dt = 1.0 / 252
    market = rng.standard_normal(n)
    idio = rng.standard_normal((N, n))
    inc = vol * math.sqrt(dt) * (math.sqrt(rho) * market + math.sqrt(1 - rho) * idio) + drift * dt
    inc[:, n // 2:] += shock * dt
    return 100.0 * np.exp(np.hstack([np.zeros((N, 1)), np.cumsum(inc, axis=1)]))


class EnsembleMixin:
    K = 60
    S = 80

    def setUp(self):
        self.dt = 1.0 / self.K
        self.Om, self.L, self.d = v2.generate_synthetic_paths(
            self.S, self.K, self.dt, kappa=1.0, B_tilde=-0.4, alpha_eff=1.6, seed=3)
        self.g = 0.8 * self.dt
        self.uniform = np.full(self.S, 1.0 / self.S)
        mu0 = self.Om.mean(axis=0)
        self.E0 = float(self.L.mean() + 0.5 * self.g * mu0 @ mu0)


class TestEquilibrium(EnsembleMixin, unittest.TestCase):
    def test_tau_zero_gives_uniform_energy(self):
        sol = v2.solve_equilibrium(0.0, self.L, self.Om, self.g)
        self.assertTrue(sol["converged"])
        self.assertAlmostEqual(sol["E"], self.E0, places=12)
        np.testing.assert_allclose(sol["v"], self.uniform, atol=1e-12)

    def test_matches_original_solver_for_positive_tau(self):
        W = self.g * (self.Om @ self.Om.T)
        for beta in (0.05, 0.2, 1.0, 5.0):
            E_old, w_old = old.solve_weights_and_energy(
                beta, self.L.tolist(), W.tolist(), tolerance=1e-12, max_iterations=5000)
            sol = v2.solve_equilibrium(1.0 / beta, self.L, self.Om, self.g)
            self.assertTrue(sol["converged"])
            self.assertAlmostEqual(sol["E"], E_old, places=7)
            np.testing.assert_allclose(sol["v"], np.array(w_old), atol=1e-7)

    def test_energy_is_non_increasing_in_tau(self):
        previous = None
        for tau in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 20.0):
            sol = v2.solve_equilibrium(tau, self.L, self.Om, self.g)
            self.assertTrue(sol["converged"], f"tau={tau}")
            self.assertGreater(v2.stability_margin(tau, sol["v"], sol["mu"], self.Om, self.g), 0.0)
            if previous is not None:
                self.assertLessEqual(sol["E"], previous + 1e-9, f"tau={tau}")
            previous = sol["E"]

    def test_weights_form_a_probability_vector(self):
        for tau in (-1.0, 0.0, 3.0):
            sol = v2.solve_equilibrium(tau, self.L, self.Om, self.g)
            self.assertAlmostEqual(float(sol["v"].sum()), 1.0, places=12)
            self.assertTrue((sol["v"] >= 0).all())

    def test_stability_margin_is_one_for_non_negative_tau(self):
        sol = v2.solve_equilibrium(1.0, self.L, self.Om, self.g)
        self.assertEqual(v2.stability_margin(1.0, sol["v"], sol["mu"], self.Om, self.g), 1.0)


class TestCalibrateTau(EnsembleMixin, unittest.TestCase):
    def test_target_above_E0_gives_negative_tau(self):
        reachable = v2.solve_equilibrium(-1.0, self.L, self.Om, self.g)["E"]
        target = 0.5 * (self.E0 + reachable)
        cal = v2.calibrate_tau(target, self.L, self.Om, self.g)
        self.assertLess(cal["tau"], 0.0)
        self.assertAlmostEqual(cal["E"], target, places=6)
        self.assertGreater(cal["stability_margin"], 0.0)

    def test_target_below_E0_gives_positive_tau(self):
        target = 0.5 * self.E0
        cal = v2.calibrate_tau(target, self.L, self.Om, self.g)
        self.assertGreater(cal["tau"], 0.0)
        self.assertAlmostEqual(cal["E"], target, places=6)

    def test_target_equal_E0_gives_tau_zero(self):
        cal = v2.calibrate_tau(self.E0, self.L, self.Om, self.g)
        self.assertEqual(cal["tau"], 0.0)

    def test_old_sign_rule_rejects_stressed_target(self):
        with self.assertRaises(v2.CalibrationInfeasible) as ctx:
            v2.calibrate_tau(self.E0 + 0.1, self.L, self.Om, self.g, allow_negative_tau=False)
        self.assertEqual(ctx.exception.reason, "above_E_inf")
        self.assertIn("E0", ctx.exception.diagnostics)

    def test_unreachable_stress_target_raises_instead_of_forcing(self):
        with self.assertRaises(v2.CalibrationInfeasible) as ctx:
            v2.calibrate_tau(50.0 * (1.0 + self.E0), self.L, self.Om, self.g)
        self.assertIn(ctx.exception.reason, ("above_stable_branch", "non_monotone"))

    def test_target_below_reachable_minimum_raises(self):
        with self.assertRaises(v2.CalibrationInfeasible) as ctx:
            v2.calibrate_tau(0.0, self.L, self.Om, self.g)
        self.assertIn(ctx.exception.reason, ("below_minimum", "no_convergence"))


class TestRateFunction(EnsembleMixin, unittest.TestCase):
    def test_matches_original_rate_function_for_positive_tau(self):
        beta = 0.5
        W = self.g * (self.Om @ self.Om.T)
        _, w_old = old.solve_weights_and_energy(beta, self.L.tolist(), W.tolist(),
                                                tolerance=1e-12, max_iterations=5000)
        p_old = old.compute_default_prob(w_old, self.d.tolist())
        q = min(0.9, p_old + 0.2)
        I_old, _ = old.find_rate_function_I(q, p_old, w_old, self.d.tolist(), self.L.tolist(), W.tolist(), beta)
        sol = v2.solve_equilibrium(1.0 / beta, self.L, self.Om, self.g)
        p_new = float(sol["v"] @ self.d)
        I_new, v_star, _ = v2.find_rate_function_I(q, p_new, sol["v"], sol["mu"], self.d,
                                                   self.L, self.Om, self.g, 1.0 / beta)
        self.assertAlmostEqual(I_new, I_old, places=5)
        self.assertAlmostEqual(float(v_star @ self.d), q, places=4)

    def test_no_tilt_when_q_not_above_p_star(self):
        sol = v2.solve_equilibrium(0.5, self.L, self.Om, self.g)
        p_star = float(sol["v"] @ self.d)
        I_q, v_star, theta = v2.find_rate_function_I(p_star * 0.5, p_star, sol["v"], sol["mu"], self.d,
                                                     self.L, self.Om, self.g, 0.5)
        self.assertEqual(I_q, 0.0)
        self.assertEqual(theta, 0.0)


class TestRealData(unittest.TestCase):
    def test_vectorised_energy_matches_explicit_double_sum(self):
        rng = np.random.default_rng(5)
        N, Kp, K = 8, 50, 60
        prices = _one_factor_prices(N, Kp + K, 0.4, 0.3, rng)
        real = v2.prepare_real_data(prices[:, :Kp + 1], prices[:, Kp:], N, Kp, K, -0.10)
        om = real["omega_std"]
        dt = 1.0 / K
        pair = 0.0
        for i in range(N):
            for j in range(N):
                pair += real["gamma_eff"] * sum(om[i, m] * om[j, m] * dt for m in range(1, K + 1))
        pair /= N ** 2
        crashed = sum(1 for i in range(N) if min(om[i]) <= real["B_tilde"])
        expected = real["alpha_eff"] * crashed / N + 0.5 * pair
        self.assertAlmostEqual(real["H_real"], expected, places=10)
        self.assertAlmostEqual(real["H_loss"] + real["H_pair"], real["H_real"], places=12)

    def test_volatility_and_drift_match_plain_loops(self):
        rng = np.random.default_rng(8)
        N, Kp, K = 5, 40, 30
        prices = _one_factor_prices(N, Kp + K, 0.3, 0.25, rng)
        prior, active = prices[:, :Kp + 1], prices[:, Kp:]
        real = v2.prepare_real_data(prior, active, N, Kp, K, -0.10)
        mu = [math.log(prior[i][Kp] / prior[i][0]) / Kp for i in range(N)]
        omega = [[math.log(active[i][m] / active[i][0]) - m * mu[i] for m in range(K + 1)] for i in range(N)]
        eps = [[0.0] * (K + 1) for _ in range(N)]
        for m in range(1, K + 1):
            avg = sum(omega[j][m] - omega[j][m - 1] for j in range(N)) / N
            for i in range(N):
                eps[i][m] = omega[i][m] - omega[i][m - 1] - avg
        sigma = [math.sqrt(sum(eps[i][m] ** 2 for m in range(1, K + 1))) for i in range(N)]
        np.testing.assert_allclose(real["mu_hat"], mu, atol=1e-12)
        np.testing.assert_allclose(real["sigma_hat"], sigma, atol=1e-12)

    def test_kappa_is_at_least_one_for_a_correlated_market(self):
        rng = np.random.default_rng(2)
        N, Kp, K = 20, 100, 100
        prices = _one_factor_prices(N, Kp + K, 0.6, 0.3, rng)
        real = v2.prepare_real_data(prices[:, :Kp + 1], prices[:, Kp:], N, Kp, K, -0.10)
        self.assertGreater(real["kappa"], 1.2)
        unmatched = v2.prepare_real_data(prices[:, :Kp + 1], prices[:, Kp:], N, Kp, K, -0.10,
                                         match_variance=False)
        self.assertEqual(unmatched["kappa"], 1.0)

    def test_invalid_inputs_are_rejected(self):
        rng = np.random.default_rng(1)
        prices = _one_factor_prices(5, 80, 0.3, 0.3, rng)
        with self.assertRaises(ValueError):
            v2.prepare_real_data(prices[:, :41], prices[:, 40:], 5, 40, 40, +0.10)
        with self.assertRaises(ValueError):
            v2.prepare_real_data(prices[:, :41], prices[:, 40:], 4, 40, 40, -0.10)


class TestDownsideOnly(EnsembleMixin, unittest.TestCase):
    def test_tau_zero_energy_counts_only_the_negative_mean_path(self):
        mu0 = self.Om.mean(axis=0)
        expected = float(self.L.mean() + 0.5 * self.g * np.minimum(mu0, 0.0) @ np.minimum(mu0, 0.0))
        sol = v2.solve_equilibrium(0.0, self.L, self.Om, self.g, downside_only=True)
        self.assertAlmostEqual(sol["E"], expected, places=12)

    def test_energy_is_non_increasing_in_tau(self):
        previous = None
        for tau in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 20.0):
            sol = v2.solve_equilibrium(tau, self.L, self.Om, self.g, downside_only=True)
            self.assertTrue(sol["converged"], f"tau={tau}")
            self.assertGreater(v2.stability_margin(tau, sol["v"], sol["mu"], self.Om, self.g, True), 0.0)
            if previous is not None:
                self.assertLessEqual(sol["E"], previous + 1e-9, f"tau={tau}")
            previous = sol["E"]

    def test_calibration_reaches_a_stressed_target(self):
        reachable = v2.solve_equilibrium(-1.0, self.L, self.Om, self.g, downside_only=True)["E"]
        target = 0.5 * (self.E0 + reachable)
        cal = v2.calibrate_tau(target, self.L, self.Om, self.g, downside_only=True)
        self.assertLess(cal["tau"], 0.0)
        self.assertAlmostEqual(cal["E"], target, places=6)

    def test_positive_tau_solution_is_a_local_minimum_of_the_free_energy(self):
        tau = 2.0
        sol = v2.solve_equilibrium(tau, self.L, self.Om, self.g, downside_only=True)
        base = v2.free_energy(sol["v"], tau, self.L, self.Om, self.g, True)
        rng = np.random.default_rng(0)
        for _ in range(20):
            other = np.abs(sol["v"] + 0.02 * rng.standard_normal(self.S) * sol["v"])
            other /= other.sum()
            self.assertGreaterEqual(v2.free_energy(other, tau, self.L, self.Om, self.g, True), base - 1e-12)

    def test_a_rally_is_not_counted_as_stress(self):
        rng = np.random.default_rng(3)
        N, Kp, K = 30, 63, 63
        dt = 1.0 / 252
        market = rng.standard_normal(Kp + K)
        idio = rng.standard_normal((N, Kp + K))
        inc = 0.3 * math.sqrt(dt) * (math.sqrt(0.4) * market + math.sqrt(0.6) * idio)
        inc[:, :Kp] -= 0.9 * dt          # bear market in the prior window ...
        inc[:, Kp:] += 0.9 * dt          # ... then a rally
        prices = 100.0 * np.exp(np.hstack([np.zeros((N, 1)), np.cumsum(inc, axis=1)]))
        both = v2.prepare_real_data(prices[:, :Kp + 1], prices[:, Kp:], N, Kp, K, -0.10)
        down = v2.prepare_real_data(prices[:, :Kp + 1], prices[:, Kp:], N, Kp, K, -0.10, downside_only=True)
        self.assertGreater(both["H_pair_up"], 10 * both["H_pair_down"])
        self.assertAlmostEqual(both["H_pair"], both["H_pair_up"] + both["H_pair_down"], places=12)
        self.assertAlmostEqual(down["H_pair"], down["H_pair_down"], places=12)
        self.assertLess(down["H_real"], 0.2 * both["H_real"])
        self.assertGreater(both["mbar_end"], 0.0)


class TestCalmBoundary(unittest.TestCase):
    def setUp(self):
        K = 60
        self.dt = 1.0 / K
        self.Om, self.L, self.d = v2.generate_synthetic_paths(120, K, self.dt, 1.0, -1.5, 1.6, 5)
        self.g = 0.8 * self.dt

    def test_zero_energy_target_raises_without_tolerance(self):
        with self.assertRaises(v2.CalibrationInfeasible) as ctx:
            v2.calibrate_tau(0.0, self.L, self.Om, self.g, downside_only=True)
        self.assertEqual(ctx.exception.reason, "below_minimum")

    def test_tolerance_returns_a_flagged_state_at_the_cap(self):
        cal = v2.calibrate_tau(0.0, self.L, self.Om, self.g, downside_only=True,
                               calm_tolerance=5e-2, tau_max=200.0)
        self.assertTrue(cal["at_tau_cap"])
        self.assertEqual(cal["tau"], 200.0)
        self.assertLessEqual(cal["E"], 5e-2)

    def test_exact_calibrations_are_not_flagged(self):
        target = 0.5 * float(self.L.mean())
        cal = v2.calibrate_tau(target, self.L, self.Om, self.g, calm_tolerance=5e-2)
        self.assertFalse(cal["at_tau_cap"])


class TestSigmaMultipleBarrier(unittest.TestCase):
    def _market(self, rho=0.4, seed=21):
        rng = np.random.default_rng(seed)
        N, Kp, K = 30, 126, 126
        prices = _one_factor_prices(N, Kp + K, rho, 0.30, rng)
        return prices[:, :Kp + 1], prices[:, Kp:], N, Kp, K

    def test_barrier_equals_minus_z_times_total_volatility(self):
        prior, active, N, Kp, K = self._market()
        real = v2.prepare_real_data(prior, active, N, Kp, K, -0.10, barrier_sigma_multiple=2.0)
        self.assertAlmostEqual(real["B"], -2.0 * real["sigma_avg"] * real["kappa_data"], places=12)
        self.assertAlmostEqual(real["B_tilde"], -2.0 * real["kappa_data"], places=12)
        self.assertEqual(real["B_input"], -0.10)

    def test_null_crash_probability_is_close_to_two_phi_of_minus_z(self):
        prior, active, N, Kp, K = self._market()
        z = 1.5
        result = v2.run_calibration_v2(prior, active, N, Kp, K, 3, simulation_paths=4000,
                                       barrier_sigma_multiple=z)
        expected = math.erfc(z / math.sqrt(2.0))            # = 2*Phi(-z)
        self.assertAlmostEqual(result["p0"], expected, delta=0.04)
        self.assertAlmostEqual(result["B"], -z * result["sigma_avg"] * result["kappa_data"], places=12)

    def test_deeper_barrier_lowers_null_crash_probability(self):
        prior, active, N, Kp, K = self._market()
        p0 = [v2.run_calibration_v2(prior, active, N, Kp, K, 3, simulation_paths=1000,
                                    barrier_sigma_multiple=z)["p0"] for z in (1.0, 2.0, 3.0)]
        self.assertGreater(p0[0], p0[1])
        self.assertGreater(p0[1], p0[2])

    def test_invalid_multiple_is_rejected(self):
        prior, active, N, Kp, K = self._market()
        for bad in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                v2.prepare_real_data(prior, active, N, Kp, K, -0.10, barrier_sigma_multiple=bad)


class TestRunCalibration(unittest.TestCase):
    def _market(self, rho, seed, shock):
        rng = np.random.default_rng(seed)
        N, Kp, K = 30, 126, 126
        prices = _one_factor_prices(N, Kp + K, rho, 0.30, rng, shock=shock)
        return prices[:, :Kp + 1], prices[:, Kp:], N, Kp, K

    def test_signed_tau_calibrates_a_correlated_market(self):
        prior, active, N, Kp, K = self._market(0.4, 11, -0.40)
        result = v2.run_calibration_v2(prior, active, N, Kp, K, 3, B=-0.10, simulation_paths=100)
        self.assertAlmostEqual(result["E_calibrated"], result["H_real"], places=6)
        self.assertTrue(0.0 < result["p_star"] < 1.0)
        self.assertGreaterEqual(result["I_q"], 0.0)
        self.assertGreater(result["stability_margin"], 0.0)
        for key in ("v_star", "omega_tilde", "mu_hat", "sigma_hat"):
            self.assertIn(key, result)
        self.assertEqual(result["omega_tilde"].shape, (100, K + 1))
        self.assertAlmostEqual(float(result["v_star"].sum()), 1.0, places=9)

    def test_old_sign_failure_still_carries_diagnostics(self):
        for seed in range(30):
            prior, active, N, Kp, K = self._market(0.5, seed, -0.40)
            try:
                v2.run_calibration_v2(prior, active, N, Kp, K, 3, B=-0.10, simulation_paths=100,
                                      allow_negative_tau=False, match_variance=False)
            except v2.CalibrationInfeasible as exc:
                self.assertEqual(exc.reason, "above_E_inf")
                for key in ("H_loss", "H_pair", "E0_loss", "E0_pair", "kappa", "D_prior"):
                    self.assertIn(key, exc.diagnostics)
                return
        self.fail("expected at least one stressed dataset to violate H_real <= E(inf)")

    def test_same_seed_gives_identical_results(self):
        prior, active, N, Kp, K = self._market(0.3, 4, 0.0)
        a = v2.run_calibration_v2(prior, active, N, Kp, K, 3, simulation_paths=60, simulation_seed=9)
        b = v2.run_calibration_v2(prior, active, N, Kp, K, 3, simulation_paths=60, simulation_seed=9)
        self.assertEqual(a["tau"], b["tau"])
        self.assertEqual(a["I_q"], b["I_q"])

    def test_invalid_arguments(self):
        prior, active, N, Kp, K = self._market(0.3, 4, 0.0)
        with self.assertRaises(ValueError):
            v2.run_calibration_v2(prior, active, N, Kp, K, 0)
        with self.assertRaises(ValueError):
            v2.run_calibration_v2(prior, active, N, Kp, K, 3, simulation_paths=1)


class TestNullBand(unittest.TestCase):
    """The null band: sampling distribution of H_real under the null, and the tau = 0 rule."""

    def _pair_mean(self, N, K, Kp, kappa, gamma):
        # E[0.5*gamma*dt*sum_m mbar(m)^2] with Var(path(m)) = kappa^2*dt*(m + m^2/Kp)
        dt = 1.0 / K
        total = K * (K + 1) / 2.0 + (K * (K + 1) * (2 * K + 1) / (6.0 * Kp) if Kp else 0.0)
        return 0.5 * gamma * kappa ** 2 * dt ** 2 * total / N

    def test_distribution_is_reproducible_and_non_negative(self):
        args = (20, 40, 1.0 / 40, 1.2, -2.0, 1.1, 0.6)
        a = v2.null_energy_distribution(*args, K_prior=40, replicates=300, seed=7)
        b = v2.null_energy_distribution(*args, K_prior=40, replicates=300, seed=7)
        self.assertEqual(a.shape, (300,))
        np.testing.assert_array_equal(a, b)
        self.assertTrue((a >= 0.0).all())

    def test_small_chunks_give_the_same_numbers(self):
        args = (10, 30, 1.0 / 30, 1.0, -1.5, 1.0, 0.5)
        big = v2.null_energy_distribution(*args, K_prior=30, replicates=200, seed=3)
        small = v2.null_energy_distribution(*args, K_prior=30, replicates=200, seed=3,
                                            max_chunk_values=10 * 60 * 7)
        np.testing.assert_allclose(big, small, rtol=0, atol=0)

    def test_pair_energy_mean_matches_theory(self):
        N, K, kappa, gamma = 20, 50, 1.3, 0.7
        for Kp in (None, 50):
            H = v2.null_energy_distribution(N, K, 1.0 / K, kappa, -50.0, 0.0, gamma, K_prior=Kp,
                                            replicates=20000, seed=11)
            expected = self._pair_mean(N, K, Kp, kappa, gamma)
            self.assertAlmostEqual(H.mean() / expected, 1.0, delta=0.05, msg=f"K_prior={Kp}")

    def test_drift_estimation_error_widens_the_distribution(self):
        args = (20, 50, 1.0 / 50, 1.0, -50.0, 0.0, 0.5)
        without = v2.null_energy_distribution(*args, replicates=5000, seed=2)
        with_prior = v2.null_energy_distribution(*args, K_prior=50, replicates=5000, seed=2)
        self.assertGreater(with_prior.mean(), 1.4 * without.mean())

    def test_downside_pair_energy_is_about_half(self):
        args = (20, 50, 1.0 / 50, 1.0, -50.0, 0.0, 0.5)
        full = v2.null_energy_distribution(*args, K_prior=50, replicates=20000, seed=4)
        down = v2.null_energy_distribution(*args, K_prior=50, replicates=20000, seed=4, downside_only=True)
        self.assertTrue((down <= full + 1e-15).all())
        self.assertAlmostEqual(down.mean() / full.mean(), 0.5, delta=0.05)

    def test_loss_part_matches_the_synthetic_crash_probability(self):
        K, kappa, B_tilde = 50, 1.0, -1.6
        H = v2.null_energy_distribution(10, K, 1.0 / K, kappa, B_tilde, 1.0, 0.0,
                                        replicates=2000, seed=5)
        _, _, d = v2.generate_synthetic_paths(20000, K, 1.0 / K, kappa, B_tilde, 1.0, seed=6)
        self.assertAlmostEqual(H.mean(), d.mean(), delta=0.01)

    def _null_like_market(self, seed):
        rng = np.random.default_rng(seed)
        N, Kp, K = 30, 63, 63
        prices = _one_factor_prices(N, Kp + K, 0.0, 0.30, rng)
        return prices[:, :Kp + 1], prices[:, Kp:], N, Kp, K

    def test_inside_the_band_tau_is_zero(self):
        for seed in range(10):
            prior, active, N, Kp, K = self._null_like_market(seed)
            result = v2.run_calibration_v2(prior, active, N, Kp, K, 6, simulation_paths=300,
                                           barrier_sigma_multiple=2.0, null_band=(0.05, 0.95),
                                           null_band_replicates=500)
            if result["in_null_band"]:
                self.assertEqual(result["tau"], 0.0)
                self.assertEqual(result["calibration_rule"], "null_band")
                self.assertAlmostEqual(result["E_calibrated"], result["E0"], places=12)
                self.assertAlmostEqual(result["p_star"], result["p0"], places=12)
                self.assertEqual(result["stability_margin"], 1.0)
                self.assertLessEqual(result["null_band_lo"], result["H_real"])
                self.assertLessEqual(result["H_real"], result["null_band_hi"])
                self.assertTrue(0.0 <= result["null_percentile"] <= 1.0)
                return
        self.fail("expected at least one null-like market inside the 90% band")

    def test_outside_the_band_calibration_is_unchanged(self):
        rng = np.random.default_rng(11)
        N, Kp, K = 30, 126, 126
        prices = _one_factor_prices(N, Kp + K, 0.4, 0.30, rng, shock=-0.40)
        prior, active = prices[:, :Kp + 1], prices[:, Kp:]
        plain = v2.run_calibration_v2(prior, active, N, Kp, K, 3, simulation_paths=100)
        banded = v2.run_calibration_v2(prior, active, N, Kp, K, 3, simulation_paths=100,
                                       null_band=(0.05, 0.95), null_band_replicates=500)
        self.assertFalse(banded["in_null_band"])
        self.assertGreater(banded["null_percentile"], 0.95)
        self.assertEqual(banded["calibration_rule"], "calibrated")
        self.assertEqual(banded["tau"], plain["tau"])
        self.assertEqual(banded["I_q"], plain["I_q"])
        self.assertIsNone(plain["null_band_lo"])

    def test_one_sided_band_keeps_every_calm_window(self):
        # downside energy, a window with no stress at all: H_real = 0 must be inside a band with lower = 0
        rng = np.random.default_rng(3)
        N, Kp, K = 30, 63, 63
        dt = 1.0 / 252
        inc = 0.3 * math.sqrt(dt) * rng.standard_normal((N, Kp + K))
        inc[:, Kp:] += 2.0 * dt                        # strong steady rally in the active window
        prices = 100.0 * np.exp(np.hstack([np.zeros((N, 1)), np.cumsum(inc, axis=1)]))
        prior, active = prices[:, :Kp + 1], prices[:, Kp:]
        result = v2.run_calibration_v2(prior, active, N, Kp, K, 6, simulation_paths=300,
                                       barrier_sigma_multiple=2.0, downside_only=True,
                                       null_band=(0.0, 0.95), null_band_replicates=300)
        self.assertEqual(result["null_band_lo"], 0.0)
        self.assertTrue(result["in_null_band"])
        self.assertEqual(result["tau"], 0.0)

    def test_failure_keeps_band_diagnostics(self):
        for seed in range(30):
            rng = np.random.default_rng(seed)
            prices = _one_factor_prices(30, 252, 0.5, 0.30, rng, shock=-0.40)
            try:
                v2.run_calibration_v2(prices[:, :127], prices[:, 126:], 30, 126, 126, 3,
                                      simulation_paths=100, allow_negative_tau=False,
                                      null_band=(0.05, 0.95), null_band_replicates=200)
            except v2.CalibrationInfeasible as exc:
                for key in ("in_null_band", "null_band_lo", "null_band_hi", "null_percentile"):
                    self.assertIn(key, exc.diagnostics)
                self.assertFalse(exc.diagnostics["in_null_band"])
                return
        self.fail("expected at least one stressed dataset outside the band to fail the old sign rule")

    def test_invalid_band_settings_are_rejected(self):
        prior, active, N, Kp, K = self._null_like_market(0)
        for bad in ((0.5, 0.5), (-0.1, 0.9), (0.1, 1.1), (0.9, 0.1), (0.1,), "ab"):
            with self.assertRaises(ValueError, msg=str(bad)):
                v2.run_calibration_v2(prior, active, N, Kp, K, 6, null_band=bad)
        with self.assertRaises(ValueError):
            v2.run_calibration_v2(prior, active, N, Kp, K, 6, null_band=(0.05, 0.95), null_band_replicates=5)


if __name__ == "__main__":
    unittest.main()
