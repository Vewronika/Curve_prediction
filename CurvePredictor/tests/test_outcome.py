import datetime as dt
import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from application.outcome import check_market_outcome, evaluate_outcome
from data_acess import provider
from machine_learning.dataset import future_barrier_crossings, prior_drift


def flat_history(assets=("A", "B", "C", "D"), rows=9, price=100.0, end="2024-01-10"):
    """Prices that never move, so the prior drift is zero."""
    index = pd.bdate_range(end=end, periods=rows)
    return pd.DataFrame(price, index=index, columns=list(assets))


def future_after(history, rows_of_prices):
    index = pd.bdate_range(history.index[-1] + pd.offsets.BDay(1), periods=len(rows_of_prices))
    return pd.DataFrame(rows_of_prices, index=index, columns=history.columns, dtype=float)


SETUP = dict(k_prior=4, k=4, k_target=2, b_percent=-10)


class States(unittest.TestCase):
    def test_no_future_prices_is_not_started(self):
        outcome = evaluate_outcome(flat_history(), None, **SETUP)
        self.assertEqual(outcome.status, "not_started")
        self.assertEqual(outcome.steps_observed, 0)
        self.assertEqual(outcome.steps_remaining, 4)
        self.assertIsNone(outcome.paths)

    def test_full_horizon_below_k_is_no_crash(self):
        history = flat_history()
        future = future_after(history, [[100, 100, 100, 100], [85, 100, 100, 100], [90, 99, 100, 100], [95, 98, 100, 100]])
        outcome = evaluate_outcome(history, future, **SETUP)
        self.assertEqual(outcome.status, "no_crash")
        self.assertEqual(outcome.crossed, ["A"])
        self.assertTrue(outcome.is_final)

    def test_k_crossings_is_a_crash_even_before_the_horizon_ends(self):
        history = flat_history()
        future = future_after(history, [[80, 85, 100, 100]])
        outcome = evaluate_outcome(history, future, **SETUP)
        self.assertEqual(outcome.status, "crash")
        self.assertEqual(outcome.steps_observed, 1)
        self.assertEqual(outcome.crash_count, 2)

    def test_partial_horizon_below_k_is_pending(self):
        history = flat_history()
        future = future_after(history, [[85, 100, 100, 100], [100, 100, 100, 100]])
        outcome = evaluate_outcome(history, future, **SETUP)
        self.assertEqual(outcome.status, "pending")
        self.assertEqual(outcome.steps_remaining, 2)
        self.assertEqual(outcome.last_observed_date, future.index[-1])

    def test_only_the_first_k_steps_count(self):
        history = flat_history()
        rows = [[100, 100, 100, 100]] * 4 + [[50, 50, 50, 50]]
        outcome = evaluate_outcome(history, future_after(history, rows), **SETUP)
        self.assertEqual(outcome.status, "no_crash")
        self.assertEqual(outcome.steps_observed, 4)
        self.assertEqual(len(outcome.paths), 5)  # target date + 4 steps


class SameRuleAsTraining(unittest.TestCase):
    def test_matches_the_history_table_label(self):
        rng = np.random.default_rng(3)
        n_rows, n_assets, k_prior, k = 40, 6, 10, 8
        log_paths = np.cumsum(rng.normal(0.001, 0.03, size=(n_rows, n_assets)), axis=0)
        matrix = 100 * np.exp(log_paths)
        index = pd.bdate_range("2020-01-01", periods=n_rows)
        frame = pd.DataFrame(matrix, index=index, columns=[f"S{i}" for i in range(n_assets)])
        cutoff = 25
        history = frame.iloc[: cutoff + 1]
        future = frame.iloc[cutoff:]  # includes the target-date row, like the real download

        for b_percent in (-2, -5, -10):
            outcome = evaluate_outcome(history, future, k_prior=k_prior, k=k, k_target=3, b_percent=b_percent)
            prior = matrix[cutoff - k - k_prior : cutoff - k + 1]
            expected = future_barrier_crossings(
                matrix[cutoff + 1 : cutoff + k + 1], matrix[cutoff], prior_drift(prior), b_percent / 100
            )
            self.assertEqual(outcome.crossed, [c for c, hit in zip(frame.columns, expected) if hit])

    def test_prior_drift_is_subtracted(self):
        # A steady 1% daily fall in the prior window means a further 1% daily
        # fall is "normal" and should not count as reaching -3%.
        index = pd.bdate_range(end="2024-01-10", periods=9)
        prices = pd.DataFrame({c: 100 * 0.99 ** np.arange(9) for c in "ABC"}, index=index)
        last = prices.iloc[-1, 0]
        future = future_after(prices, [[last * 0.99 ** s] * 3 for s in range(1, 5)])
        outcome = evaluate_outcome(prices, future, k_prior=4, k=4, k_target=2, b_percent=-3)
        self.assertEqual(outcome.crossed, [])
        np.testing.assert_allclose(outcome.paths.to_numpy(), 0.0, atol=1e-9)


class DataHandling(unittest.TestCase):
    def test_start_price_comes_from_the_same_download(self):
        history = flat_history()
        # The new download re-adjusted every price by 0.5 (e.g. after a split).
        future = pd.concat([history.iloc[[-1]] * 0.5, future_after(history, [[50, 50, 50, 50]])])
        outcome = evaluate_outcome(history, future, **SETUP)
        self.assertEqual(outcome.crossed, [])
        np.testing.assert_allclose(outcome.paths.iloc[-1].to_numpy(), 0.0, atol=1e-9)

    def test_rows_with_a_missing_price_are_skipped_not_filled(self):
        history = flat_history()
        future = future_after(history, [[100, np.nan, 100, 100], [100, 100, 100, 100]])
        outcome = evaluate_outcome(history, future, **SETUP)
        self.assertEqual(outcome.steps_observed, 1)
        self.assertEqual(outcome.skipped_rows, 1)

    def test_asset_without_any_later_price_is_reported(self):
        history = flat_history()
        future = future_after(history, [[85, np.nan, 100, 100]] * 4)
        outcome = evaluate_outcome(history, future, **SETUP)
        self.assertEqual(outcome.missing_assets, ["B"])
        self.assertEqual(outcome.steps_observed, 4)
        self.assertEqual(outcome.crossed, ["A"])
        self.assertTrue(outcome.paths["B"].isna().all())

    def test_too_short_history_is_refused(self):
        with self.assertRaises(ValueError):
            evaluate_outcome(flat_history(rows=5), None, **SETUP)


class MarketCheck(unittest.TestCase):
    def test_provider_without_rows_means_not_started(self):
        loader = Mock(side_effect=provider.NoMarketDataError("nothing yet"))
        outcome = check_market_outcome(flat_history(), interval="1d", loader=loader, **SETUP)
        self.assertEqual(outcome.status, "not_started")
        args = loader.call_args.args
        self.assertEqual(args[0], ["A", "B", "C", "D"])
        self.assertEqual(args[1], dt.date(2024, 1, 10))
        self.assertEqual(args[2:4], ("1d", 4))

    def test_fetch_prices_after_starts_at_target_and_stops_at_today(self):
        dates = pd.to_datetime(["2024-01-10", "2024-01-11"])
        downloaded = pd.DataFrame(
            [[10.0, 20.0], [11.0, 21.0]], index=dates,
            columns=pd.MultiIndex.from_tuples([("Close", "AAA"), ("Close", "BBB")]),
        )
        download = Mock(return_value=downloaded)
        provider.fetch_prices_after.clear()
        self.addCleanup(provider.fetch_prices_after.clear)
        with patch.dict(sys.modules, {"yfinance": types.SimpleNamespace(download=download)}):
            prices = provider.fetch_prices_after(["AAA", "BBB"], "2024-01-10", "1d", 30, "2024-01-12")
        self.assertEqual(download.call_args.kwargs["start"], "2024-01-10")
        self.assertEqual(download.call_args.kwargs["end"], "2024-01-13")  # exclusive end = today + 1
        self.assertEqual(list(prices.columns), ["AAA", "BBB"])

    def test_fetch_prices_after_a_future_date_has_no_data(self):
        provider.fetch_prices_after.clear()
        self.addCleanup(provider.fetch_prices_after.clear)
        with self.assertRaises(provider.NoMarketDataError):
            provider.fetch_prices_after(["AAA"], "2024-02-01", "1d", 5, "2024-01-12")


if __name__ == "__main__":
    unittest.main()
