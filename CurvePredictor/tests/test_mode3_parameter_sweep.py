import functools
import unittest

import numpy as np
import pandas as pd

from application.mode3_backtest import Mode3BacktestConfig, run_mode3_backtest
from application.mode3_parameter_sweep import (
    Mode3ParameterSet,
    build_mode3_parameter_grid,
    cutoff_diagnostics_frame,
    make_mode3_parameter_sweep_sample,
    run_mode3_parameter_sweep,
)
from method import algorithm_mode3_v2 as v2


class Mode3ParameterSweepTests(unittest.TestCase):
    def test_default_grid_has_264_cases_and_matches_k_prior_to_k(self):
        cases = build_mode3_parameter_grid()

        self.assertEqual(len(cases), 264)
        self.assertEqual({case.k_months for case in cases}, set(range(1, 13)))
        self.assertTrue(all(case.k_prior_months == case.k_months for case in cases))
        self.assertEqual(cases[0].k_steps, 21)
        self.assertEqual({case.B for case in cases}, {-0.1, -0.2})
        self.assertEqual(cases[0].k_target, 3)
        self.assertEqual(next(case for case in cases if case.stock_count == 200 and case.k_months == 1 and case.B == -0.1).k_target, 20)

    def test_parameter_grid_can_vary_k_prior_independently(self):
        cases = build_mode3_parameter_grid(
            stock_counts=[10], k_months=[1, 2], k_prior_months=[2, 3], B_values=[-0.1]
        )

        self.assertEqual(len(cases), 4)
        self.assertEqual({(case.k_months, case.k_prior_months) for case in cases}, {(1, 2), (1, 3), (2, 2), (2, 3)})

    def test_b_is_passed_to_the_existing_algorithm_runner(self):
        dates = pd.date_range("2024-01-02", periods=8, freq="B")
        panel = pd.DataFrame({ticker: range(100, 108) for ticker in ("AAA", "BBB", "CCC")}, index=dates, dtype=float)
        seen = {}

        def algorithm(prior, active, n, kp, k, k_target, **kwargs):
            seen.update(kwargs)
            return {"pi_star": [1 / 3] * 3, "pi_cash": 0.0}

        result = run_mode3_backtest(
            panel,
            Mode3BacktestConfig(dates[4], 2, 2, 2, 2, B=-0.2),
            algorithm_runner=algorithm,
        )

        self.assertTrue(result.succeeded, result.error_message)
        self.assertEqual(seen["B"], -0.2)

    def test_sample_fetches_one_shared_panel_and_report_summarizes_holdout(self):
        dates = pd.date_range("2023-01-02", periods=100, freq="B", name="Date")
        panel = pd.DataFrame(
            {symbol: [100 + i * (j + 1) / 100 for i in range(len(dates))] for j, symbol in enumerate(("AAA", "BBB", "CCC"))},
            index=dates,
        )
        calls = []
        case = Mode3ParameterSet(3, 1, 1, -0.1, 3, transaction_cost_bps=0)
        cutoff = dates[45]

        def loader(**kwargs):
            calls.append(kwargs)
            return panel

        sample = make_mode3_parameter_sweep_sample(
            ["AAA", "BBB", "CCC"],
            first_cutoff=cutoff,
            last_cutoff=cutoff,
            holdout_start=cutoff,
            parameter_sets=[case],
            prediction_months=1,
            market_data_loader=loader,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(sample.prediction_horizon, 21)

        def equal_weight(prior, active, n, kp, k, k_target, **kwargs):
            return {"pi_star": [1 / n] * n, "pi_cash": 0.0}

        report = run_mode3_parameter_sweep(sample, algorithm_runner=equal_weight)
        row = report.summary.iloc[0]
        self.assertEqual(row["failed_holdout_runs"], 0)
        self.assertAlmostEqual(row["holdout_mode3_return"], row["holdout_equal_weight_return"])
        self.assertIn("Mode 3 beat equal weight in 0 of 1", report.conclusion)
        self.assertNotIn("calibration_failed_runs", report.summary.columns)   # old runners: old layout


class _FakeCalibrationError(ValueError):
    def __init__(self):
        super().__init__("[above_stable_branch] not reachable")
        self.reason = "above_stable_branch"
        self.diagnostics = {"H_real": 0.5, "E0": 0.1, "array": np.zeros(3)}


def _random_panel(tickers, periods, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=periods, freq="B", name="Date")
    steps = 0.015 * rng.standard_normal((periods, len(tickers))) + 0.0003
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=dates, columns=list(tickers))


class Mode3DiagnosticsTests(unittest.TestCase):
    TICKERS = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")

    def test_backtest_keeps_scalar_diagnostics_on_success_and_failure(self):
        panel = _random_panel(self.TICKERS[:3], 10)
        config = Mode3BacktestConfig(panel.index[4], 2, 2, 2, 2)

        def with_diagnostics(prior, active, n, kp, k, k_target, **kwargs):
            return {"pi_star": [0.3] * 3, "pi_cash": 0.1,
                    "diagnostics": {"tau": np.float64(-0.5), "in_null_band": False, "path": np.zeros(4)}}

        ok = run_mode3_backtest(panel, config, algorithm_runner=with_diagnostics)
        self.assertTrue(ok.succeeded, ok.error_message)
        self.assertEqual(ok.diagnostics, {"tau": -0.5, "in_null_band": False})
        self.assertIsNone(ok.failure_reason)

        def failing(*args, **kwargs):
            raise _FakeCalibrationError()

        bad = run_mode3_backtest(panel, config, algorithm_runner=failing)
        self.assertFalse(bad.succeeded)
        self.assertEqual(bad.failure_reason, "above_stable_branch")
        self.assertEqual(bad.diagnostics, {"H_real": 0.5, "E0": 0.1})

        plain = run_mode3_backtest(panel, config, algorithm_runner=lambda *a, **k: {"pi_star": [1 / 3] * 3, "pi_cash": 0.0})
        self.assertIsNone(plain.diagnostics)

    def _sample(self, stock_count, periods=140, k_months=1):
        panel = _random_panel(self.TICKERS[:stock_count], periods)
        case = Mode3ParameterSet(stock_count, k_months, k_months, -0.1, 3, transaction_cost_bps=0)
        cutoffs = (panel.index[45], panel.index[66])
        return make_mode3_parameter_sweep_sample(
            list(self.TICKERS[:stock_count]), first_cutoff=cutoffs[0], last_cutoff=cutoffs[1],
            holdout_start=cutoffs[1], parameter_sets=[case], prediction_months=1,
            market_data_loader=lambda **kwargs: panel)

    def test_sweep_reports_calibration_failures_and_per_cutoff_rows(self):
        sample = self._sample(3)
        calls = []

        def runner(prior, active, n, kp, k, k_target, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise _FakeCalibrationError()
            return {"pi_star": [0.25] * n, "pi_cash": 1 - 0.25 * n,
                    "diagnostics": {"tau": 0.0, "in_null_band": True, "cash_weight": 1 - 0.25 * n,
                                    "kkt_residual": 1e-12}}

        report = run_mode3_parameter_sweep(sample, algorithm_runner=runner)
        row = report.summary.iloc[0]
        self.assertEqual(row["cutoffs_total"], 2)
        self.assertEqual(row["calibration_failed_runs"], 1)
        self.assertAlmostEqual(row["calibration_failure_rate"], 0.5)
        self.assertEqual(row["calibration_failure_reasons"], "above_stable_branch: 1")
        self.assertEqual(row["share_in_null_band"], 1.0)
        frame = cutoff_diagnostics_frame(report)
        self.assertEqual(len(frame), 2)
        self.assertEqual(list(frame["phase"]), ["development", "holdout"])
        self.assertEqual(frame["failure_reason"].iloc[0], "above_stable_branch")
        self.assertTrue(np.isnan(frame["return_difference"].iloc[0]))
        self.assertAlmostEqual(frame["return_difference"].iloc[1],
                               frame["mode3_return"].iloc[1] - frame["equal_weight_return"].iloc[1])

    def test_real_v2_runner_through_the_sweep(self):
        sample = self._sample(6)
        runner = functools.partial(v2.run_algorithm_mode3_v2, max_stock_weight=0.5,
                                   simulation_paths=100, null_band_replicates=100)
        report = run_mode3_parameter_sweep(sample, algorithm_runner=runner)
        row = report.summary.iloc[0]
        self.assertEqual(row["cutoffs_total"], 2)
        self.assertIn("tau_median", report.summary.columns)
        frame = cutoff_diagnostics_frame(report)
        self.assertEqual(len(frame), 2)
        for _, cutoff_row in frame.iterrows():
            if cutoff_row["succeeded"]:
                self.assertLess(cutoff_row["kkt_residual"], 1e-6)
                self.assertIn(cutoff_row["calibration_rule"], ("calibrated", "null_band"))
            else:
                self.assertTrue(cutoff_row["error_type"])

        # The calibrated barrier is kept as model_B (it used to be dropped because the
        # grid's B has the same name), and the crash evaluation recomputes exactly it.
        from application.crash_signal_evaluation import realized_crash_table

        ok = frame.loc[frame["succeeded"]]
        if len(ok):
            self.assertTrue((ok["B"] == -0.1).all())
            self.assertTrue((ok["model_B"] < 0).all())
            realized = realized_crash_table(sample.prices, frame, barrier_sigma_multiple=2.0)
            np.testing.assert_allclose(realized["recomputed_B"].to_numpy(), ok["model_B"].to_numpy(),
                                       rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
