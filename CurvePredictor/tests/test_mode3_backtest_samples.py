import unittest

import pandas as pd

from application.mode3_backtest_samples import (
    build_mode3_configurations,
    make_mode3_backtest_sample,
)


class Mode3BacktestSampleTests(unittest.TestCase):
    def test_builds_nested_portfolios_and_parameter_combinations(self):
        configs = build_mode3_configurations(
            ["aapl", "msft", "nvda", "amzn"],
            stock_counts=[3, 4],
            cutoff_dates=["2024-01-03"],
            k_prior_values=[30, 60],
            k_values=[20],
            k_target_values=[2],
            horizons=[10],
            lambda_risk_values=[0.5, 1.0],
            kappa_ldp_values=[0.25],
        )

        self.assertEqual(len(configs), 8)
        self.assertEqual(configs[0].tickers, ("AAPL", "MSFT", "NVDA"))
        self.assertEqual(configs[4].tickers, ("AAPL", "MSFT", "NVDA", "AMZN"))
        self.assertEqual({config.k_prior for config in configs}, {30, 60})
        self.assertEqual({config.lambda_risk for config in configs}, {0.5, 1.0})

    def test_fetches_one_ordered_panel_and_returns_ready_configs(self):
        symbols = ["AAPL", "MSFT", "NVDA", "AMZN"]
        dates = pd.date_range("2023-01-01", "2024-03-31", freq="D", name="Date")
        panel = pd.DataFrame(
            {symbol: [100.0 + index for index in range(len(dates))] for symbol in symbols},
            index=dates,
        )
        calls = []

        def loader(**kwargs):
            calls.append(kwargs)
            return panel

        sample = make_mode3_backtest_sample(
            [symbol.lower() for symbol in symbols],
            stock_counts=[3, 4],
            cutoff_dates=["2024-01-03", "2024-02-01"],
            k_prior_values=[2],
            k_values=[3],
            k_target_values=[2],
            horizons=[5],
            market_data_loader=loader,
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["tickers"], symbols)
        self.assertEqual(list(sample.prices.columns), symbols)
        self.assertEqual(len(sample.configurations), 4)
        self.assertEqual(sample.data_report["price_basis"], "auto-adjusted close (yfinance auto_adjust=True)")
        self.assertEqual(sample.data_report["stock_counts"], [3, 4])

    def test_rejects_incomplete_prices_for_shared_sample(self):
        dates = pd.date_range("2023-12-01", "2024-02-15", freq="D", name="Date")
        panel = pd.DataFrame(
            {"AAA": 100.0, "BBB": 110.0, "CCC": 120.0}, index=dates
        )
        panel.loc[dates[20], "BBB"] = float("nan")

        with self.assertRaisesRegex(ValueError, "Incomplete or invalid prices"):
            make_mode3_backtest_sample(
                ["AAA", "BBB", "CCC"],
                stock_counts=[3],
                cutoff_dates=["2024-01-03"],
                k_prior_values=[2],
                k_values=[3],
                k_target_values=[2],
                horizons=[5],
                market_data_loader=lambda **kwargs: panel,
            )


if __name__ == "__main__":
    unittest.main()
