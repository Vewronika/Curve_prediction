import unittest
from dataclasses import replace

import pandas as pd

from application.walk_forward import (
    build_walk_forward_configurations,
    make_walk_forward_sample,
    run_walk_forward_backtest,
)


def sample_panel(rows=16):
    dates = pd.date_range("2024-01-02", periods=rows, freq="B", name="Date")
    return pd.DataFrame(
        {
            "AAA": [100.0 + i for i in range(rows)],
            "BBB": [100.0 + 0.5 * i for i in range(rows)],
            "CCC": [100.0 + 0.25 * i for i in range(rows)],
            "DDD": [80.0 + i for i in range(rows)],
        },
        index=dates,
    )


class WalkForwardTests(unittest.TestCase):
    def setUp(self):
        self.prices = sample_panel()

    def configs(self, tickers_by_cutoff=None):
        return build_walk_forward_configurations(
            self.prices,
            tickers=["AAA", "BBB", "CCC"],
            first_cutoff=self.prices.index[4],
            last_cutoff=self.prices.index[10],
            holdout_start=self.prices.index[7],
            k_prior=2,
            k=2,
            k_target=2,
            horizon=3,
            transaction_cost_bps=10.0,
            tickers_by_cutoff=tickers_by_cutoff,
        )

    @staticmethod
    def equal_weight_algorithm(prior, active, n, kp, k, k_target, **kwargs):
        return {"pi_star": [1.0 / n] * n, "pi_cash": 0.0}

    def test_builds_contiguous_cutoffs_with_holdout_split(self):
        configs = self.configs()

        self.assertEqual(len(configs), 3)
        self.assertEqual([config.cutoff for config in configs], list(self.prices.index[[4, 7, 10]]))
        self.assertTrue(all(config.transaction_cost_bps == 10.0 for config in configs))

    def test_walk_forward_stitches_daily_values_and_reports_metrics(self):
        report = run_walk_forward_backtest(
            self.prices,
            self.configs(),
            holdout_start=self.prices.index[7],
            algorithm_runner=self.equal_weight_algorithm,
        )

        self.assertEqual(len(report.results), 3)
        self.assertTrue(all(result.succeeded for result in report.results))
        self.assertEqual(report.development_mode3_metrics.periods, 1)
        self.assertEqual(report.holdout_mode3_metrics.periods, 2)
        self.assertIsNotNone(report.holdout_mode3_metrics.maximum_drawdown)
        self.assertAlmostEqual(
            report.holdout_mode3_metrics.total_return,
            report.holdout_equal_weight_metrics.total_return,
        )
        self.assertEqual(report.development_failed_runs, 0)
        self.assertEqual(report.holdout_failed_runs, 0)

    def test_accepts_point_in_time_universes_for_each_cutoff(self):
        cutoff_dates = self.prices.index[[4, 7, 10]]
        universes = {
            cutoff_dates[0].date().isoformat(): ["AAA", "BBB", "CCC"],
            cutoff_dates[1].date().isoformat(): ["AAA", "CCC", "DDD"],
            cutoff_dates[2].date().isoformat(): ["BBB", "CCC", "DDD"],
        }

        configs = self.configs(tickers_by_cutoff=universes)

        self.assertEqual(configs[0].tickers, ("AAA", "BBB", "CCC"))
        self.assertEqual(configs[1].tickers, ("AAA", "CCC", "DDD"))
        self.assertEqual(configs[2].tickers, ("BBB", "CCC", "DDD"))

    def test_purges_development_forecast_that_crosses_holdout_boundary(self):
        configs = self.configs()
        holdout = self.prices.index[6]

        report = run_walk_forward_backtest(
            self.prices,
            configs,
            holdout_start=holdout,
            algorithm_runner=self.equal_weight_algorithm,
        )

        self.assertEqual(report.purged_cutoffs, [self.prices.index[4]])
        self.assertEqual(len(report.results), 2)
        self.assertEqual(report.development_failed_runs, 0)
        self.assertEqual(report.holdout_mode3_metrics.periods, 2)

    def test_rejects_overlapping_or_gapped_forward_windows(self):
        configs = self.configs()
        configs[1] = replace(configs[1], cutoff=self.prices.index[6])

        with self.assertRaisesRegex(ValueError, "contiguous and spaced"):
            run_walk_forward_backtest(
                self.prices,
                configs,
                holdout_start=self.prices.index[7],
                algorithm_runner=self.equal_weight_algorithm,
            )

    def test_sample_fetches_one_shared_real_data_panel(self):
        calls = []

        def loader(**kwargs):
            calls.append(kwargs)
            return self.prices

        sample = make_walk_forward_sample(
            ["AAA", "BBB", "CCC"],
            first_cutoff=self.prices.index[4],
            last_cutoff=self.prices.index[10],
            holdout_start=self.prices.index[7],
            k_prior=2,
            k=2,
            k_target=2,
            horizon=3,
            market_data_loader=loader,
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["interval"], "1d")
        self.assertEqual(len(sample.configurations), 3)
        self.assertEqual(sample.data_report["universe_mode"], "fixed ticker list")


if __name__ == "__main__":
    unittest.main()
