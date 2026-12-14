"""Tests for machine_learning/history_dataset.py (the historical model-answer table)."""
import contextlib
import io
import math
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from machine_learning import history_dataset
from machine_learning.dataset import build_labeled_examples
from machine_learning.history_dataset import (
    RunSetup,
    build_history_dataset,
    make_setups,
    market_features,
    random_subportfolios,
    resample_prices,
)
from method import algorithm
from method.algorithm_fast import run_algorithm_fast, run_algorithm_mode2_fast


def _prices(rows=260, assets=6, seed=0, volatility=0.02):
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0, volatility, (rows, 1))
    own = rng.normal(0.0, volatility, (rows, assets))
    log_prices = np.cumsum(0.6 * common + own, axis=0)
    return pd.DataFrame(
        100.0 * np.exp(log_prices),
        index=pd.bdate_range("2015-01-01", periods=rows),
        columns=[f"A{i}" for i in range(assets)],
    )


SETUP = RunSetup(k_prior=20, k_active=15, horizon=10, b_percent=-5.0, k_target=3)


class HistoryRows(unittest.TestCase):
    def setUp(self):
        self.prices = _prices()
        self.history = build_history_dataset(self.prices, [SETUP], dataset_name="test", stride=7)

    def _row_at(self, history, position):
        return history.iloc[position]

    def test_probabilities_match_algorithm_on_the_same_windows(self):
        matrix = self.prices.to_numpy()
        for position in (0, len(self.history) // 2, len(self.history) - 1):
            row = self._row_at(self.history, position)
            c = self.prices.index.get_loc(row["cutoff"])
            prior = matrix[c - 15 - 20 : c - 15 + 1].T
            active = matrix[c - 15 : c + 1].T
            expected1 = run_algorithm_fast(prior, active, 6, 20, 15, 3, -0.05)
            expected2 = run_algorithm_mode2_fast(prior, active, 6, 20, 15, 3, -0.05)
            self.assertEqual(row["mode1_probability"], expected1["crash_probability"])
            self.assertEqual(row["mode2_probability"], expected2["crash_probability"])

        # and the original (slow) algorithm agrees for one row
        row = self._row_at(self.history, 0)
        c = self.prices.index.get_loc(row["cutoff"])
        with contextlib.redirect_stdout(io.StringIO()):
            original = algorithm.run_algorithm(
                matrix[c - 35 : c - 14].T.tolist(), matrix[c - 15 : c + 1].T.tolist(), 6, 20, 15, 3, -0.05
            )
        self.assertTrue(math.isclose(row["mode1_probability"], original["crash_probability"], rel_tol=1e-6, abs_tol=1e-9))

    def test_label_counts_assets_crossing_the_drift_adjusted_barrier(self):
        matrix = self.prices.to_numpy()
        for _, row in self.history.iterrows():
            c = self.prices.index.get_loc(row["cutoff"])
            prior = matrix[c - 35 : c - 14]
            drift = np.log(prior[-1] / prior[0]) / 20
            future = np.log(matrix[c + 1 : c + 11] / matrix[c]) - np.arange(1, 11)[:, None] * drift
            count = int(np.sum(future.min(axis=0) <= -0.05))
            self.assertEqual(row["crash_count"], count)
            self.assertEqual(row["crash"], int(count >= 3))

    def test_zero_label_drift_uses_plain_returns(self):
        history = build_history_dataset(self.prices, [SETUP], stride=7, label_drift="zero", modes=())
        matrix = self.prices.to_numpy()
        for _, row in history.iterrows():
            c = self.prices.index.get_loc(row["cutoff"])
            future = np.log(matrix[c + 1 : c + 11] / matrix[c])
            self.assertEqual(row["crash_count"], int(np.sum(future.min(axis=0) <= -0.05)))

    def test_features_match_existing_ml_dataset(self):
        X, y = build_labeled_examples(
            self.prices, k_prior=20, k_active=15, horizon=10, k_target=3, b_percent=-5.0
        )
        for _, row in self.history.iterrows():
            ml_row = X.loc[row["cutoff"]]
            for column in ("prior_mean_volatility", "active_mean_drawdown", "active_fraction_below_barrier"):
                self.assertEqual(row[column], ml_row[column])
            self.assertEqual(row["crash"], y.loc[row["cutoff"]])

    def test_no_look_ahead(self):
        """Changing prices after a cutoff can change its label but nothing else."""
        target = self.history.iloc[3]
        c = self.prices.index.get_loc(target["cutoff"])
        changed = self.prices.copy()
        changed.iloc[c + 1 :] = changed.iloc[c + 1 :] * 0.5  # a 50% crash right after the cutoff
        history = build_history_dataset(changed, [SETUP], dataset_name="test", stride=7)
        row = history.set_index("cutoff").loc[target["cutoff"]]
        for column in history.columns:
            if column in ("cutoff", "crash", "crash_count"):
                continue
            a, b = target[column], row[column]
            if isinstance(a, float) and math.isnan(a):
                self.assertTrue(math.isnan(b), column)
            else:
                self.assertEqual(a, b, column)
        self.assertEqual(row["crash_count"], 6)

    def test_every_window_fits_inside_the_price_history(self):
        positions = [self.prices.index.get_loc(c) for c in self.history["cutoff"]]
        self.assertGreaterEqual(min(positions), 35)
        self.assertLessEqual(max(positions), len(self.prices) - 1 - 10)
        self.assertTrue(all(p % 7 == 0 for p in positions))

    def test_setups_share_cutoff_dates_and_k_reuses_calibration(self):
        setups = [SETUP, RunSetup(20, 15, 10, -5.0, 5), RunSetup(20, 15, 10, -10.0, 3)]
        history = build_history_dataset(self.prices, setups, stride=7)
        by_setup = {s: set(g["cutoff"]) for s, g in history.groupby("setup_id")}
        self.assertEqual(len({frozenset(v) for v in by_setup.values()}), 1)
        # same windows and barrier -> same calibration (beta*, p*) for k=3 and k=5
        k3 = history[history.setup_id == SETUP.setup_id].set_index("cutoff")
        k5 = history[history.setup_id == "Kp20_K15_H10_B-5_k5"].set_index("cutoff")
        pd.testing.assert_series_equal(k3["mode1_p_star"], k5["mode1_p_star"])
        self.assertTrue((k5["mode1_probability"] <= k3["mode1_probability"] + 1e-12).all())

    def test_parallel_workers_give_the_same_table(self):
        setups = [SETUP, RunSetup(20, 15, 10, -10.0, 4)]
        single = build_history_dataset(self.prices, setups, stride=9)
        parallel = build_history_dataset(self.prices, setups, stride=9, workers=2)
        pd.testing.assert_frame_equal(single, parallel)

    def test_failing_model_is_recorded_not_raised(self):
        def broken(*args, **kwargs):
            raise FloatingPointError("calibration failed")

        with mock.patch.dict(history_dataset.MODES, {"mode1": broken}):
            history = build_history_dataset(self.prices, [SETUP], stride=7)
        self.assertTrue(history["mode1_probability"].isna().all())
        self.assertTrue(history["mode1_error"].str.contains("calibration failed").all())
        self.assertTrue(history["mode2_probability"].notna().all())

    def test_date_limits(self):
        start, end = self.prices.index[100], self.prices.index[200]
        history = build_history_dataset(self.prices, [SETUP], stride=7, start=start, end=end)
        self.assertTrue(((history["cutoff"] >= start) & (history["cutoff"] <= end)).all())


class SetupsAndPortfolios(unittest.TestCase):
    def test_make_setups_applies_k_floor_and_removes_duplicates(self):
        setups = make_setups(9, window_triples=[(30, 30, 30)], b_percents=[-10], target_fractions=[0.1, 0.2, 0.33, 0.5])
        self.assertEqual([s.k_target for s in setups], [3, 5])

    def test_make_setups_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            make_setups(9, window_triples=[(30, 30)], b_percents=[-10], target_fractions=[0.2])
        with self.assertRaises(ValueError):
            make_setups(9, window_triples=[(30, 30, 30)], b_percents=[5], target_fractions=[0.2])
        with self.assertRaises(ValueError):
            make_setups(2, window_triples=[(30, 30, 30)], b_percents=[-10], target_fractions=[0.2])

    def test_random_subportfolios_are_distinct_and_reproducible(self):
        columns = [f"S{i}" for i in range(12)]
        first = random_subportfolios(columns, size=5, count=8, seed=1)
        again = random_subportfolios(columns, size=5, count=8, seed=1)
        self.assertEqual(first, again)
        self.assertEqual(len({tuple(p) for p in first}), 8)
        self.assertTrue(all(len(p) == 5 and set(p) <= set(columns) for p in first))
        with self.assertRaises(ValueError):
            random_subportfolios(columns[:4], size=3, count=5)

    def test_market_features(self):
        active = np.array([[100.0, 100.0, 100.0], [90.0, 90.0, 90.0], [99.0, 99.0, 99.0]])
        features = market_features(active)
        self.assertAlmostEqual(features["market_return"], math.log(0.99))
        self.assertAlmostEqual(features["market_drawdown"], math.log(0.9))
        self.assertAlmostEqual(features["share_assets_down"], 1.0)
        self.assertAlmostEqual(features["mean_pairwise_correlation"], 1.0)


class PlusModes(unittest.TestCase):
    def test_plus_modes_match_algorithm_plus(self):
        from method.algorithm_plus import run_algorithm_mode1_plus, run_algorithm_mode2_plus

        prices = _prices(rows=120, assets=6)
        history = build_history_dataset(prices, [SETUP], stride=40, modes=("mode1", "mode1plus", "mode2plus"))
        self.assertGreater(len(history), 0)
        row = history.iloc[0]
        cutoff = prices.index.get_loc(row["cutoff"])
        matrix = prices.to_numpy()
        prior = matrix[cutoff - SETUP.k_active - SETUP.k_prior : cutoff - SETUP.k_active + 1].T
        active = matrix[cutoff - SETUP.k_active : cutoff + 1].T
        args = (prior, active, 6, SETUP.k_prior, SETUP.k_active, SETUP.k_target, SETUP.b_percent / 100)
        self.assertAlmostEqual(row["mode1plus_probability"], run_algorithm_mode1_plus(*args)["crash_probability"], places=12)
        self.assertAlmostEqual(row["mode2plus_probability"], run_algorithm_mode2_plus(*args)["crash_probability"], places=12)
        self.assertEqual(set(history["mode1plus_error"]), {""})


class Intervals(unittest.TestCase):
    def test_weekly_prices_are_the_last_trading_day_of_each_week(self):
        prices = _prices(rows=30)
        weekly = resample_prices(prices, "1wk")
        # bdate_range has no holidays, so every week ends on a Friday, except possibly the last.
        self.assertTrue((weekly.index[:-1].dayofweek == 4).all())
        for date in weekly.index:
            week = prices.loc[prices.index.to_period("W-FRI") == date.to_period("W-FRI")]
            self.assertEqual(date, week.index[-1])
            pd.testing.assert_series_equal(weekly.loc[date], prices.loc[date])
        self.assertIs(resample_prices(prices, "1d"), prices)

    def test_weekly_with_a_holiday_keeps_the_real_last_day(self):
        prices = _prices(rows=15).drop(pd.Timestamp("2015-01-09"))  # a Friday missing
        weekly = resample_prices(prices, "1wk")
        self.assertIn(pd.Timestamp("2015-01-08"), weekly.index)

    def test_hourly_and_unknown_intervals_are_refused(self):
        with self.assertRaises(ValueError):
            resample_prices(_prices(rows=20), "1h")
        with self.assertRaises(ValueError):
            build_history_dataset(_prices(), [SETUP], interval="1h")

    def test_interval_is_recorded_in_rows(self):
        weekly = resample_prices(_prices(rows=400), "1wk")
        history = build_history_dataset(weekly, [RunSetup(10, 10, 5, -5.0, 3)], interval="1wk", stride=1)
        self.assertEqual(set(history["interval"]), {"1wk"})
        self.assertEqual(set(history["step_days"]), {5})


class BuilderOptions(unittest.TestCase):
    def test_number_ranges(self):
        import build_history_dataset as cli

        self.assertEqual(cli.parse_numbers("-5:-25:5"), [-5, -10, -15, -20, -25])
        self.assertEqual(cli.parse_numbers("-5,-10,-5:-15:5"), [-5, -10, -15])
        self.assertEqual(cli.parse_numbers("0.2:0.5:0.1"), [0.2, 0.3, 0.4, 0.5])
        with self.assertRaises(Exception):
            cli.parse_numbers("-5:-25:-0")
        with self.assertRaises(Exception):
            cli.parse_numbers("-5:-25:5:1")
        self.assertEqual(cli.parse_numbers("-5:-25:-5"), [-5, -10, -15, -20, -25])
        self.assertEqual(cli.parse_numbers("-10:-25:10"), [-10, -20])

    def test_asset_groups_cover_each_size(self):
        import build_history_dataset as cli

        columns = [f"S{i}" for i in range(8)]
        groups = cli.asset_groups(columns, [4, 6, "all"], count=3, seed=0)
        sizes = [len(c) for _, c in groups]
        self.assertEqual(sizes, [4, 4, 4, 6, 6, 6, 8])
        self.assertEqual(groups[-1], ("all", columns))
        self.assertEqual(len({pid for pid, _ in groups}), len(groups))
        self.assertEqual(groups, cli.asset_groups(columns, [4, 6, "all"], count=3, seed=0))

    def test_intervals_option(self):
        import build_history_dataset as cli

        self.assertEqual(cli.parse_intervals("1d,1wk"), ["1d", "1wk"])
        with self.assertRaises(Exception):
            cli.parse_intervals("1h")


if __name__ == "__main__":
    unittest.main()
