import functools
import math
import unittest

import numpy as np
import pandas as pd

import method.algorithm_mode3_v2 as v2
from application.crash_signal_evaluation import realized_crash_table
from application.mode3_parameter_sweep import (
    Mode3ParameterSet,
    cutoff_diagnostics_frame,
    make_mode3_parameter_sweep_sample,
    run_mode3_parameter_sweep,
)

N, KP, K = 10, 63, 63
ANCHOR_DRIFT = math.log1p(0.10) / 252


def _windows(prior_total, active_total, seed=0, noise=0.012):
    """Prior and active price windows: a common market move plus independent noise."""
    rng = np.random.default_rng(seed)
    steps = KP + K
    market = np.concatenate([np.full(KP, math.log1p(prior_total) / KP), np.full(K, math.log1p(active_total) / K)])
    log_steps = market[None, :] + rng.normal(0.0, noise, size=(N, steps))
    prices = 100 * np.exp(np.concatenate([np.zeros((N, 1)), np.cumsum(log_steps, axis=1)], axis=1))
    return prices[:, : KP + 1], prices[:, KP:]


class DriftRuleTests(unittest.TestCase):
    def test_default_is_the_original_prior_window_rule(self):
        prior, active = _windows(0.05, 0.0)
        base = v2.prepare_real_data(prior, active, N, KP, K, -0.1, barrier_sigma_multiple=2.0)
        same = v2.prepare_real_data(prior, active, N, KP, K, -0.1, barrier_sigma_multiple=2.0, drift_per_step=None)
        self.assertEqual(base["H_real"], same["H_real"])
        np.testing.assert_allclose(base["mu_hat"], np.log(prior[:, -1] / prior[:, 0]) / KP)

    def test_normal_growth_after_a_rally_is_not_stress_with_a_fixed_drift(self):
        # +20% in the prior quarter, then an ordinary +5% quarter.
        prior, active = _windows(0.20, 0.05)
        old = v2.prepare_real_data(prior, active, N, KP, K, -0.1, barrier_sigma_multiple=2.0, downside_only=True)
        new = v2.prepare_real_data(prior, active, N, KP, K, -0.1, barrier_sigma_multiple=2.0, downside_only=True,
                                   drift_per_step=ANCHOR_DRIFT)
        self.assertLess(old["mbar_end"], -1.0)       # the old rule sees a big "fall" relative to the rally
        self.assertGreater(new["mbar_end"], -0.5)    # the fixed drift sees roughly ordinary growth
        self.assertGreater(old["H_pair_down"], 10 * new["H_pair_down"])

    def test_old_rule_flags_the_rebound_and_the_fixed_drift_does_not(self):
        prior, active = _windows(0.20, 0.05)
        kwargs = dict(barrier_sigma_multiple=2.0, downside_only=True, null_band=(0.0, 0.95),
                      null_band_replicates=400, simulation_paths=300)
        old = v2.run_calibration_v2(prior, active, N, KP, K, 3, **kwargs)
        new = v2.run_calibration_v2(prior, active, N, KP, K, 3, drift_per_step=ANCHOR_DRIFT, **kwargs)
        self.assertFalse(old["in_null_band"])
        self.assertLess(old["tau"], 0.0)
        self.assertTrue(new["in_null_band"])
        self.assertEqual(new["tau"], 0.0)

    def test_a_real_fall_is_still_flagged_with_the_fixed_drift(self):
        prior, active = _windows(0.02, -0.10)
        new = v2.run_calibration_v2(prior, active, N, KP, K, 3, drift_per_step=ANCHOR_DRIFT,
                                    barrier_sigma_multiple=2.0, downside_only=True, null_band=(0.0, 0.95),
                                    null_band_replicates=400, simulation_paths=300)
        self.assertFalse(new["in_null_band"])
        self.assertLess(new["tau"], 0.0)

    def test_runner_maps_the_choices_and_reports_them(self):
        prior, active = _windows(0.20, 0.05)
        run = functools.partial(v2.run_algorithm_mode3_v2, prior.tolist(), active.tolist(), N, KP, K, 3,
                                max_stock_weight=0.3, simulation_paths=200, null_band_replicates=200)
        for choice, expected in (("prior", None), ("zero", 0.0), ("anchor", ANCHOR_DRIFT)):
            out = run(calibration_drift=choice)
            self.assertEqual(out["diagnostics"]["calibration_drift"], choice)
            self.assertEqual(out["diagnostics"]["calibration_drift_per_step"], expected)
        with self.assertRaises(ValueError):
            run(calibration_drift="trend")
        with self.assertRaises(ValueError):
            v2.prepare_real_data(prior, active, N, KP, K, -0.1, drift_per_step=float("nan"))

    def test_evaluation_recomputes_the_barrier_with_the_same_drift(self):
        rng = np.random.default_rng(3)
        index = pd.bdate_range("2020-01-01", periods=160)
        panel = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, (160, 6)), axis=0)),
                             index=index, columns=list("ABCDEF"))
        case = Mode3ParameterSet(6, 1, 1, -0.1, 3, transaction_cost_bps=0)
        sample = make_mode3_parameter_sweep_sample(
            list("ABCDEF"), first_cutoff=index[45], last_cutoff=index[110], holdout_start=index[110],
            parameter_sets=[case], prediction_months=1, market_data_loader=lambda **kwargs: panel)
        runner = functools.partial(v2.run_algorithm_mode3_v2, max_stock_weight=0.5, simulation_paths=100,
                                   null_band_replicates=100, calibration_drift="anchor")
        frame = cutoff_diagnostics_frame(run_mode3_parameter_sweep(sample, algorithm_runner=runner))
        ok = frame.loc[frame["succeeded"]]
        self.assertGreater(len(ok), 0)
        realized = realized_crash_table(sample.prices, frame, barrier_sigma_multiple=2.0)
        np.testing.assert_allclose(realized["recomputed_B"].to_numpy(), ok["model_B"].to_numpy(), rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
