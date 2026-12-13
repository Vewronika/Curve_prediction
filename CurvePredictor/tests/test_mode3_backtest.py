import unittest

import pandas as pd

from application.mode3_backtest import (
    Mode3BacktestConfig,
    run_mode3_backtest,
    run_mode3_backtests,
)


def prices(rows=8):
    return pd.DataFrame(
        {
            "AAA": [100, 101, 102, 103, 104, 110, 115, 120][:rows],
            "BBB": [100, 99, 98, 97, 96, 95, 94, 93][:rows],
            "CCC": [100, 100, 100, 100, 100, 105, 110, 120][:rows],
        },
        index=pd.date_range("2024-01-02", periods=rows, freq="B", name="Date"),
        dtype=float,
    )


class Mode3BacktestTests(unittest.TestCase):
    def test_slices_through_cutoff_and_compares_fixed_weights(self):
        panel = prices()
        cutoff = panel.index[4]
        seen = {}

        def algorithm(prior, active, n, kp, k, k_target, **kwargs):
            seen.update(prior=prior, active=active, n=n, kp=kp, k=k, k_target=k_target)
            return {"pi_star": [0.5, 0.25, 0.1], "pi_cash": 0.15}

        result = run_mode3_backtest(
            panel,
            Mode3BacktestConfig(cutoff, k_prior=2, k=2, k_target=2, horizon=2),
            algorithm_runner=algorithm,
        )

        self.assertTrue(result.succeeded, result.error_message)
        self.assertEqual(seen["prior"][0], [100.0, 101.0, 102.0])
        self.assertEqual(seen["active"][0], [102.0, 103.0, 104.0])
        self.assertEqual(result.ticker_weights, {"AAA": 0.5, "BBB": 0.25, "CCC": 0.1})
        self.assertAlmostEqual(result.cash_weight, 0.15)
        ratios = panel.iloc[6].to_numpy() / panel.iloc[4].to_numpy()
        expected_mode3 = 500 * (0.5 * ratios[0] + 0.25 * ratios[1] + 0.1 * ratios[2] + 0.15)
        expected_equal = 500 * ratios.mean()
        self.assertAlmostEqual(result.mode3_terminal_value, expected_mode3)
        self.assertAlmostEqual(result.equal_weight_terminal_value, expected_equal)
        self.assertEqual(result.evaluation_start, panel.index[5])
        self.assertEqual(result.evaluation_end, panel.index[6])

    def test_failure_is_recorded_and_later_configuration_runs(self):
        panel = prices()
        configs = [
            Mode3BacktestConfig(panel.index[1], 2, 2, 2, 1),
            Mode3BacktestConfig(panel.index[4], 2, 2, 2, 2),
        ]

        results = run_mode3_backtests(
            panel,
            configs,
            algorithm_runner=lambda *args, **kwargs: {
                "pi_star": [1 / 3, 1 / 3, 1 / 3], "pi_cash": 0.0
            },
        )

        self.assertEqual([result.succeeded for result in results], [False, True])
        self.assertEqual(results[0].error_type, "ValueError")
        self.assertIsNotNone(results[0].error_message)

    def test_missing_prices_are_rejected_without_filling(self):
        panel = prices()
        panel.loc[panel.index[2], "BBB"] = float("nan")

        result = run_mode3_backtest(
            panel,
            Mode3BacktestConfig(panel.index[4], 2, 2, 2, 2),
            algorithm_runner=lambda *args, **kwargs: {},
        )

        self.assertFalse(result.succeeded)
        self.assertIn("not filled", result.error_message)

    def test_round_trip_costs_reduce_daily_path_and_terminal_value(self):
        panel = prices()
        result = run_mode3_backtest(
            panel,
            Mode3BacktestConfig(
                panel.index[4], 2, 2, 2, 2, transaction_cost_bps=100.0
            ),
            algorithm_runner=lambda *args, **kwargs: {
                "pi_star": [1 / 3, 1 / 3, 1 / 3], "pi_cash": 0.0
            },
        )
        no_cost = run_mode3_backtest(
            panel,
            Mode3BacktestConfig(panel.index[4], 2, 2, 2, 2),
            algorithm_runner=lambda *args, **kwargs: {
                "pi_star": [1 / 3, 1 / 3, 1 / 3], "pi_cash": 0.0
            },
        )

        self.assertTrue(result.succeeded, result.error_message)
        self.assertLess(result.mode3_terminal_value, no_cost.mode3_terminal_value)
        self.assertGreater(result.mode3_transaction_cost, 0.0)
        self.assertEqual(result.mode3_equity_curve.iloc[0], 500.0)
        self.assertLess(result.mode3_equity_curve.iloc[1], no_cost.mode3_equity_curve.iloc[1])


if __name__ == "__main__":
    unittest.main()
