import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from machine_learning.features import (
    FEATURE_COLUMNS,
    model_features,
    outside_training_range,
    run_feature_row,
)
from machine_learning.history_dataset import RunSetup, build_history_dataset
from machine_learning.stacking import (
    BASE_MODELS,
    META,
    label_end_dates,
    load_models,
    load_holdout,
    predict_frame,
    recommend,
    save_models,
    score_table,
    time_blocks,
    train_models,
)


def synthetic_prices(rows=560, assets=5, seed=0):
    rng = np.random.default_rng(seed)
    # Calm and stormy periods, so crashes cluster in time like in real markets.
    volatility = np.where((np.arange(rows) // 120) % 3 == 2, 0.035, 0.012)[:, None]
    common = rng.normal(0, 1, size=(rows, 1))
    shocks = volatility * (0.6 * common + 0.8 * rng.normal(0, 1, size=(rows, assets)))
    index = pd.bdate_range("2000-01-03", periods=rows)
    return pd.DataFrame(100 * np.exp(np.cumsum(shocks, axis=0)), index=index, columns=[f"A{i}" for i in range(assets)])


_TABLE = None


def synthetic_table():
    global _TABLE
    if _TABLE is None:
        prices = synthetic_prices()
        setups = [RunSetup(20, 10, 10, b, k) for b in (-4.0, -8.0) for k in (2, 3)]
        table = build_history_dataset(prices, setups, dataset_name="synthetic", stride=4, modes=("mode1", "mode2"))
        table.insert(0, "table", "synthetic")
        _TABLE = table
    return _TABLE.copy()


_TRAINED = None


def trained_synthetic_models():
    """Models trained once on the synthetic table and shared by the test files."""
    global _TRAINED
    if _TRAINED is None:
        _TRAINED = train_models(synthetic_table(), max_rows=None)
    return _TRAINED


class Features(unittest.TestCase):
    def test_live_row_equals_the_history_table_row(self):
        prices = synthetic_prices(rows=200)
        setup = RunSetup(20, 10, 10, -6.0, 3)
        table = build_history_dataset(prices, [setup], stride=7, modes=("mode1",))
        row = table.iloc[5]
        position = prices.index.get_loc(row["cutoff"])
        live = run_feature_row(prices.iloc[: position + 1], k_prior=20, k=10, k_target=3, b_percent=-6.0)
        pd.testing.assert_frame_equal(
            model_features(live).reset_index(drop=True),
            model_features(table.iloc[[5]]).reset_index(drop=True),
            check_exact=False, rtol=1e-12,
        )

    def test_features_are_finite_and_scale_free(self):
        table = synthetic_table()
        features = model_features(table)
        self.assertEqual(list(features.columns), FEATURE_COLUMNS)
        self.assertTrue(np.isfinite(features.to_numpy()).all())
        # Doubling every volatility and the barrier leaves barrier_z unchanged.
        scaled = table.copy()
        for column in ("active_mean_volatility", "prior_mean_volatility", "market_volatility"):
            scaled[column] *= 2
        scaled["b_percent"] *= 2
        np.testing.assert_allclose(model_features(scaled)["barrier_z"], features["barrier_z"])

    def test_outside_training_range_notes(self):
        trained = {"N": [4, 12], "K": [30, 60], "K_prior": [30, 120], "B": [-25, -5], "q": [0.2, 0.5], "intervals": ["1d"]}
        notes = outside_training_range({"N": 50, "K": 30, "K_prior": 30, "B": -10, "q": 0.3, "interval": "1h"}, trained)
        self.assertEqual(len(notes), 2)
        self.assertIn("hourly", notes[0])
        self.assertIn("N = 50", notes[1])
        self.assertEqual(outside_training_range({"N": 10, "K": 30, "B": -10, "interval": "1d"}, trained), [])


class WalkForward(unittest.TestCase):
    def test_blocks_follow_time_and_labels_never_reach_the_test_block(self):
        table = synthetic_table()
        blocks, starts = time_blocks(table["cutoff"])
        self.assertTrue((np.diff(blocks.to_numpy()[np.argsort(table["cutoff"].to_numpy(), kind="stable")]) >= 0).all())
        self.assertEqual(len(starts), 4)
        ends = label_end_dates(table)
        horizon_days = table["horizon"] * 7 / 5
        self.assertTrue(((ends - table["cutoff"]).dt.days >= horizon_days).all())

    def test_score_table_by_hand(self):
        scores = score_table(pd.DataFrame({"m": [0.9, 0.1, 0.2, 0.6]}), pd.Series([1, 0, 0, 1]))
        self.assertAlmostEqual(scores.loc["m", "brier"], 0.055)
        self.assertAlmostEqual(scores.loc["m", "skill"], 1 - 0.055 / 0.25)
        self.assertAlmostEqual(scores.loc["m", "auc"], 1.0)


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = synthetic_table()
        cls.trained = trained_synthetic_models()

    def test_every_model_is_scored_on_the_last_block(self):
        scores = self.trained.scores
        self.assertEqual(set(scores.index), {"mode1", "mode2", *BASE_MODELS, META})
        self.assertTrue(scores["brier"].between(0, 1).all())
        self.assertAlmostEqual(scores.loc["average_rate", "auc"], 0.5)
        self.assertEqual(self.trained.modes, ["mode1", "mode2"])

    def test_predictions_are_probabilities_for_every_model(self):
        predictions = predict_frame(self.trained, self.table.iloc[:30])
        self.assertEqual(list(predictions.columns), [*BASE_MODELS, META])
        self.assertTrue(predictions.apply(lambda c: c.between(0, 1)).all().all())

    def test_holdout_predictions_cover_only_the_test_block(self):
        holdout = self.trained.holdout_predictions
        first_test = pd.Timestamp(self.trained.metadata["test_first_date"])
        self.assertTrue((holdout["cutoff"] >= first_test).all())
        self.assertEqual(len(holdout), int((self.table["cutoff"] >= first_test).sum()))
        self.assertIn("meta_probability", holdout)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as folder:
            path = save_models(self.trained, Path(folder) / "models.joblib")
            loaded = load_models(path)
            holdout = load_holdout(path)
        before = predict_frame(self.trained, self.table.iloc[:10])
        after = predict_frame(loaded, self.table.iloc[:10])
        pd.testing.assert_frame_equal(before, after)
        self.assertEqual(len(holdout), len(self.trained.holdout_predictions))
        self.assertIsNotNone(self.trained.holdout_predictions)  # saving keeps it in memory

    def test_recommendation_for_a_known_kind_of_setup(self):
        selector = self.trained.selector
        if selector.empty:
            self.skipTest("Synthetic test block too small for the selector.")
        recommendation = recommend(self.trained, 5, self.trained.severity_thresholds[0] - 1)
        self.assertTrue(recommendation is None or "best_model" in recommendation)

    def test_needs_algorithm_probabilities(self):
        with self.assertRaises(ValueError):
            train_models(self.table.drop(columns=["mode1_probability", "mode2_probability"]))


if __name__ == "__main__":
    unittest.main()
