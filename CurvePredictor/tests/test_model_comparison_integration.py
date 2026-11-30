import contextlib
import io
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from application.model_comparison import LOGISTIC_MODEL, compare_models
from machine_learning.baseline import fit_deployment_model, save_model_artifact


class ModelComparisonIntegrationTests(unittest.TestCase):
    def test_saved_ml_artifact_runs_beside_algorithm_on_same_input(self):
        rng = np.random.default_rng(17)
        prices = pd.DataFrame(
            100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, size=(130, 6)), axis=0)),
            columns=[f"ASSET_{index}" for index in range(6)],
            index=pd.date_range("2025-01-01", periods=130, freq="B"),
        )
        training_features = pd.DataFrame(
            {
                "k_prior": np.tile([2.0, 3.0], 30),
                "k_active": 2.0,
                "horizon": 2.0,
                "b_percent": np.tile([-10.0, -20.0], 30),
                "k_target": np.tile([3.0, 4.0, 5.0], 20),
                "N": 6.0,
                "prior_mean_return": np.linspace(-0.1, 0.1, 60),
                "prior_return_dispersion": np.linspace(0.01, 0.03, 60),
                "prior_mean_volatility": np.linspace(0.01, 0.05, 60),
                "active_mean_return": np.linspace(-0.1, 0.1, 60),
                "active_return_dispersion": np.linspace(0.01, 0.03, 60),
                "active_mean_volatility": np.linspace(0.01, 0.05, 60),
                "active_mean_min_residual": np.linspace(-0.5, 0.0, 60),
                "active_mean_drawdown": np.linspace(-0.5, 0.0, 60),
                "active_fraction_below_barrier": np.linspace(0.0, 1.0, 60),
            }
        )
        labels = pd.Series(np.tile([0, 1], 30), name="crash")
        model, feature_columns = fit_deployment_model(
            training_features, labels, model_name="logistic_regression"
        )

        with TemporaryDirectory() as temporary_directory:
            artifact_path = f"{temporary_directory}/logistic.joblib"
            save_model_artifact(
                model,
                feature_columns,
                artifact_path,
                metadata={
                    "model_name": "logistic_regression",
                    "window_triples": [[30, 30, 30]],
                    "b_percents": [-20.0],
                    "supported_k_targets": [3],
                    "asset_count": 6,
                    "tickers": list(prices.columns),
                },
            )

            with patch.dict(
                "application.model_comparison.SAVED_ML_MODELS",
                {LOGISTIC_MODEL: artifact_path},
            ), contextlib.redirect_stdout(io.StringIO()):
                run, rows = compare_models(
                    prices=prices,
                    k_prior=30,
                    k=30,
                    k_target=3,
                    b_percent=-20.0,
                    frequency="1d",
                    selected_models=[LOGISTIC_MODEL],
                )

        output = {row["Model"]: row for row in rows}
        self.assertEqual(run.asset_count, prices.shape[1])
        self.assertEqual(run.model_output["k"], 3)
        self.assertIn("Original algorithm", output)
        self.assertEqual(output[LOGISTIC_MODEL]["Status"], "Completed")
        self.assertTrue(0 <= output[LOGISTIC_MODEL]["Probability"] <= 1)


if __name__ == "__main__":
    unittest.main()
