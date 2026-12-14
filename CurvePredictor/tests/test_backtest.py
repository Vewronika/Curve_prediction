import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from application.backtest import (
    area_under_curve,
    calibration_table,
    crash_spans,
    list_history_tables,
    load_history_table,
    prefill_from_run,
    probability_columns,
    rows_needed,
    run_live_backtest,
    score_forecasts,
    setup_rows,
    top_risk_dates,
)
from application.outcome import evaluate_outcome


class Scoring(unittest.TestCase):
    def test_brier_and_skill_by_hand(self):
        scores = score_forecasts([0.9, 0.1, 0.2, 0.6], [1, 0, 0, 1])
        self.assertAlmostEqual(scores.brier, (0.01 + 0.01 + 0.04 + 0.16) / 4)
        self.assertAlmostEqual(scores.brier_climatology, 0.25)
        self.assertAlmostEqual(scores.skill, 1 - 0.055 / 0.25)
        self.assertEqual(scores.crashes, 2)
        self.assertAlmostEqual(scores.crash_rate, 0.5)
        self.assertAlmostEqual(scores.mean_forecast, 0.45)

    def test_always_the_average_has_zero_skill(self):
        y = [1, 0, 0, 0]
        self.assertAlmostEqual(score_forecasts([0.25] * 4, y).skill, 0.0)

    def test_auc_matches_pair_counting(self):
        rng = np.random.default_rng(0)
        p = rng.random(60)
        y = rng.random(60) < p
        pairs = [(a > b) + 0.5 * (a == b) for a in p[y] for b in p[~y]]
        self.assertAlmostEqual(area_under_curve(p, y), float(np.mean(pairs)))

    def test_auc_with_ties_and_single_class(self):
        self.assertAlmostEqual(area_under_curve([0.0, 0.0, 0.0], [1, 0, 0]), 0.5)
        self.assertIsNone(area_under_curve([0.1, 0.2], [0, 0]))

    def test_missing_forecasts_are_left_out(self):
        scores = score_forecasts([np.nan, 0.5, 0.5], [1, 1, 0])
        self.assertEqual(scores.dates, 2)

    def test_calibration_groups_have_equal_sizes(self):
        p = np.linspace(0, 1, 80)
        table = calibration_table(p, (p > 0.5).astype(int), bins=8)
        self.assertEqual(list(table["dates"]), [10] * 8)
        self.assertTrue(table["mean_forecast"].is_monotonic_increasing)
        self.assertEqual(table["observed_rate"].iloc[0], 0.0)
        self.assertEqual(table["observed_rate"].iloc[-1], 1.0)

    def test_calibration_with_all_forecasts_equal(self):
        table = calibration_table([0.0] * 20, [0] * 19 + [1], bins=4)
        self.assertEqual(table["dates"].sum(), 20)

    def test_crash_spans(self):
        rows = pd.DataFrame({"cutoff": pd.date_range("2020-01-01", periods=7), "crash": [0, 1, 1, 0, 1, 0, 1]})
        spans = crash_spans(rows)
        self.assertEqual([(a.day, b.day) for a, b in spans], [(2, 3), (5, 5), (7, 7)])

    def test_top_risk_dates(self):
        rows = pd.DataFrame({
            "cutoff": pd.date_range("2020-01-01", periods=4), "mode1_probability": [0.1, 0.9, 0.5, 0.2],
            "crash_count": [0, 3, 1, 0], "k_target": 3, "crash": [0, 1, 0, 0],
        })
        top = top_risk_dates(rows, "mode1_probability", 2)
        self.assertEqual(list(top["mode1_probability"]), [0.9, 0.5])


class ResearchTables(unittest.TestCase):
    def write_table(self, folder, name, frame, meta):
        frame.to_csv(Path(folder) / f"{name}.csv", index=False)
        (Path(folder) / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")

    def sample(self):
        return pd.DataFrame({
            "dataset": "industries", "portfolio_id": "all",
            "cutoff": ["2000-01-03", "2000-01-10", "2000-01-03"],
            "setup_id": ["a", "a", "b"], "k_prior": 30, "k_active": 30, "horizon": 30,
            "b_percent": [-10.0, -10.0, -5.0], "k_target": 3, "N": 12, "q": 0.25,
            "active_mean_return": 0.01, "crash_count": [0, 4, 1], "crash": [0, 1, 0],
            "mode1_probability": [0.1, 0.2, 0.3], "mode1_log_probability": [-2.3, -1.6, -1.2],
            "mode1_error": np.nan,
        })

    def test_old_tables_load_as_daily_and_skip_features(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write_table(folder, "old", self.sample(), {"dataset": "industries", "created": "1"})
            (Path(folder) / "no_meta.csv").write_text("x\n1\n")
            tables = list_history_tables(Path(folder))
            self.assertEqual([t["name"] for t in tables], ["old"])
            frame = load_history_table(tables[0]["path"])
        self.assertEqual(set(frame["interval"]), {"1d"})
        self.assertNotIn("active_mean_return", frame)
        self.assertEqual(probability_columns(frame), ["mode1_probability"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(frame["cutoff"]))

    def test_setup_rows_selects_one_setup_in_date_order(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write_table(folder, "t", self.sample().iloc[::-1], {"created": "1"})
            frame = load_history_table(Path(folder) / "t.csv")
        rows = setup_rows(frame, interval="1d", portfolio_id="all", k_prior=30, k_active=30, b_percent=-10, k_target=3)
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows["cutoff"].is_monotonic_increasing)


class LiveBacktest(unittest.TestCase):
    def test_prefill_from_a_predictor_run(self):
        context = {"prices": pd.DataFrame(columns=["AAA", "BBB", "CCC"]), "frequency": "1wk",
                   "k_prior": 20, "k": 10, "b_percent": -15, "k_target": 3}
        prefill = prefill_from_run(context, "S&P 500")
        self.assertEqual(prefill, {"tickers": ["AAA", "BBB", "CCC"], "interval": "1wk", "k_prior": 20, "k": 10,
                                   "b_percent": -15.0, "k_target": 3, "universe": "S&P 500"})
        self.assertNotIn("universe", prefill_from_run(context))

    def test_rows_needed_counts_steps_plus_windows(self):
        self.assertEqual(rows_needed("1d", "2024-01-01", "2024-01-31", 10, 5), 23 + 16)
        with self.assertRaises(ValueError):
            rows_needed("1d", "2024-02-01", "2024-01-01", 10, 5)

    def test_start_date_limits_forecast_dates_even_for_hourly_prices(self):
        rng = np.random.default_rng(6)
        index = pd.date_range("2025-01-02 14:30", periods=200, freq="h", tz="UTC")
        prices = pd.DataFrame(
            100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=(200, 3)), axis=0)), index=index, columns=list("ABC")
        )
        table = run_live_backtest(prices, k_prior=10, k=10, k_target=3, b_percent=-3, interval="1h",
                                  stride=5, start="2025-01-06")
        self.assertGreater(len(table), 0)
        self.assertTrue((table["cutoff"] >= pd.Timestamp("2025-01-06", tz="UTC")).all())
        self.assertEqual(set(table["interval"]), {"1h"})

    def test_live_rows_agree_with_the_outcome_card(self):
        rng = np.random.default_rng(5)
        index = pd.bdate_range("2021-01-01", periods=120)
        prices = pd.DataFrame(
            100 * np.exp(np.cumsum(rng.normal(-0.002, 0.03, size=(120, 5)), axis=0)),
            index=index, columns=list("ABCDE"),
        )
        table = run_live_backtest(prices, k_prior=10, k=8, k_target=2, b_percent=-6, interval="1d", stride=7)
        self.assertGreater(len(table), 5)
        self.assertEqual(set(table["interval"]), {"1d"})
        self.assertTrue(table["mode1_probability"].between(0, 1).all())
        for _, row in table.iterrows():
            position = prices.index.get_loc(row["cutoff"])
            outcome = evaluate_outcome(
                prices.iloc[: position + 1], prices.iloc[position:], k_prior=10, k=8, k_target=2, b_percent=-6
            )
            self.assertEqual(outcome.crash_count, row["crash_count"])
            self.assertEqual(int(outcome.status == "crash"), row["crash"])


if __name__ == "__main__":
    unittest.main()
