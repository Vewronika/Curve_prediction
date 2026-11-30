import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

from machine_learning.dataset import (
    build_labeled_examples,
    build_parameter_grid_examples,
    build_prediction_features,
)
from machine_learning.baseline import (
    chronological_holdout,
    evaluate_baselines,
    fit_deployment_model,
    load_model_artifact,
    predict_probability,
    save_model_artifact,
)


class BuildLabeledExamplesTests(unittest.TestCase):
    def test_labels_count_assets_crossing_barrier_at_any_future_step(self):
        prices = pd.DataFrame(
            {
                "A": [100, 100, 100, 100, 100, 75, 100],
                "B": [100, 100, 100, 100, 100, 100, 100],
                "C": [100, 100, 100, 100, 100, 70, 100],
            },
            index=pd.date_range("2025-01-01", periods=7),
            dtype=float,
        )

        X, y = build_labeled_examples(
            prices,
            k_prior=1,
            k_active=2,
            horizon=2,
            k_target=2,
            b_percent=-20,
        )

        self.assertEqual(len(y), 2)
        # At the first cutoff, A and C cross by more than 20%; both recover
        # before the horizon ends, so endpoint-only labeling would miss them.
        self.assertEqual(y.iloc[0], 1)
        self.assertEqual(X.iloc[0]["horizon"], 2)
        self.assertEqual(X.iloc[0]["k_active"], 2)

    def test_future_prices_do_not_change_features_at_earlier_cutoff(self):
        original = pd.DataFrame(
            {"A": [100, 101, 102, 103, 104, 105, 106],
             "B": [100, 100, 101, 101, 102, 102, 103],
             "C": [100, 99, 100, 101, 100, 102, 103]},
            index=pd.date_range("2025-01-01", periods=7),
            dtype=float,
        )
        changed = original.copy()
        changed.iloc[5:, :] *= 0.5

        args = dict(k_prior=1, k_active=2, horizon=2, k_target=2, b_percent=-20)
        X_original, _ = build_labeled_examples(original, **args)
        X_changed, _ = build_labeled_examples(changed, **args)

        pd.testing.assert_series_equal(X_original.iloc[0], X_changed.iloc[0])

    def test_rejects_incomplete_prices(self):
        prices = pd.DataFrame({"A": [100.0, np.nan, 102.0]})
        with self.assertRaisesRegex(ValueError, "complete"):
            build_labeled_examples(
                prices, k_prior=1, k_active=1, horizon=1,
                k_target=1, b_percent=-10,
            )

    def test_parameter_grid_combines_configurations_and_preserves_cutoff_group(self):
        prices = pd.DataFrame(
            {f"A{i}": np.linspace(100, 110 + i, 10) for i in range(10)},
            index=pd.date_range("2025-01-01", periods=10),
        )

        X, y = build_parameter_grid_examples(
            prices,
            window_triples=((2, 2, 2),),
            b_percents=(-10, -20),
            target_fractions=(0.30, 0.50),
        )

        # Four configurations, each with the same four eligible cutoffs.
        self.assertEqual(len(X), 16)
        self.assertEqual(len(y), 16)
        self.assertEqual(X.index.names, ["cutoff", "config_id"])
        self.assertEqual(X.index.get_level_values("config_id").nunique(), 4)
        self.assertEqual(set(X["k_target"]), {3.0, 5.0})
        self.assertTrue(X.index.is_unique)

    def test_chronological_holdout_keeps_cutoffs_together_and_leaves_gap(self):
        cutoffs = pd.date_range("2025-01-01", periods=20)
        index = pd.MultiIndex.from_product(
            [cutoffs, ["config_001", "config_002"]], names=["cutoff", "config_id"]
        )
        X = pd.DataFrame({"horizon": 2, "signal": np.arange(len(index))}, index=index)
        y = pd.Series(np.tile([0, 1], 20), index=index)

        X_train, y_train, X_test, y_test = chronological_holdout(
            X, y, test_fraction=0.20
        )

        train_dates = set(X_train.index.get_level_values("cutoff"))
        test_dates = set(X_test.index.get_level_values("cutoff"))
        self.assertEqual(len(train_dates), 14)
        self.assertEqual(len(test_dates), 4)
        self.assertFalse(train_dates & test_dates)
        self.assertEqual((X_test.index.get_level_values("cutoff").min() -
                          X_train.index.get_level_values("cutoff").max()).days, 3)
        self.assertTrue(y_train.index.equals(X_train.index))
        self.assertTrue(y_test.index.equals(X_test.index))

    def test_baselines_evaluate_save_and_predict_probability(self):
        cutoffs = pd.date_range("2025-01-01", periods=80)
        index = pd.MultiIndex.from_product(
            [cutoffs, ["config_001"]], names=["cutoff", "config_id"]
        )
        signal = np.tile([0.0, 1.0, 2.0, 3.0], 20)
        X = pd.DataFrame({"horizon": 2, "signal": signal}, index=index)
        y = pd.Series((signal >= 2.0).astype(int), index=index)

        evaluation = evaluate_baselines(X, y)
        self.assertIn("dummy_prior", evaluation.metrics.index)
        self.assertIn("logistic_regression", evaluation.metrics.index)
        self.assertTrue(evaluation.predictions["logistic_regression_probability"].between(0, 1).all())

        model, columns = fit_deployment_model(X, y)
        with TemporaryDirectory() as tmp_dir:
            artifact_path = Path(tmp_dir) / "model.joblib"
            save_model_artifact(model, columns, artifact_path, {"fixture": True})
            artifact = load_model_artifact(artifact_path)
            probability = predict_probability(artifact["model"], X.iloc[[-1]], artifact["feature_columns"])

        self.assertTrue(0 <= probability <= 1)
        self.assertEqual(artifact["metadata"], {"fixture": True})

    def test_prediction_features_match_labeled_features_at_same_cutoff(self):
        prices = pd.DataFrame(
            {"A": [100, 101, 102, 99, 98, 100, 102],
             "B": [100, 100, 101, 99, 97, 98, 101],
             "C": [100, 102, 101, 100, 98, 99, 100]},
            index=pd.date_range("2025-01-01", periods=7),
            dtype=float,
        )
        X, _ = build_labeled_examples(
            prices, k_prior=1, k_active=2, horizon=2,
            k_target=2, b_percent=-20,
        )
        prediction_row = build_prediction_features(
            prices.iloc[:5], k_prior=1, k_active=2, horizon=2,
            k_target=2, b_percent=-20,
        )

        pd.testing.assert_series_equal(
            X.iloc[1], prediction_row.iloc[0], check_names=False
        )


if __name__ == "__main__":
    unittest.main()
