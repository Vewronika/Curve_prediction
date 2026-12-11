"""UI-flow coverage for Streamlit pages beyond the Predictor Engine."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from application.experiment_runner import (
    ExperimentConfig,
    ExperimentResult,
    ExperimentRunResult,
)
from application.pipeline import PredictionRun
from econometrics.risk import EconometricRiskResult


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _page(filename: str) -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "pages" / filename)).run(timeout=30)


def _prices(rows: int, assets: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    values = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, (rows, assets)), axis=0))
    return pd.DataFrame(
        values,
        columns=[f"ASSET_{index}" for index in range(assets)],
        index=pd.date_range("2025-01-01", periods=rows, freq="B"),
    )


class AdditionalPageFlowTests(unittest.TestCase):
    def test_experiments_runs_csv_portfolio_size_sweep_and_displays_results(self):
        def fake_sweep(config: ExperimentConfig, values: list[int]) -> ExperimentResult:
            outcomes = []
            for run_number, (asset_count, probability) in enumerate(zip(values, (0.2, 0.3)), start=1):
                run_config = replace(
                    config,
                    custom_prices=config.custom_prices.iloc[:, :asset_count].copy(),
                )
                prediction = PredictionRun(
                    prices=run_config.custom_prices,
                    data_report={"requested_count": asset_count, "observations": len(config.custom_prices)},
                    model_output={"crash_probability": probability},
                    asset_count=asset_count,
                    k_prior=config.k_prior,
                    k=config.k,
                    k_target=config.k_target,
                    b_percent=config.b_percent,
                )
                outcomes.append(
                    ExperimentRunResult(
                        run_number=run_number,
                        config=run_config,
                        succeeded=True,
                        prediction=prediction,
                    )
                )
            return ExperimentResult(outcomes)

        prices = _prices(70)
        csv_bytes = prices.rename_axis("Date").reset_index().to_csv(index=False).encode("utf-8")
        with patch("data_acess.db_utils.fetch_all_dataset_names", return_value=[]), patch(
            "application.experiment_runner.run_portfolio_size_experiment",
            side_effect=fake_sweep,
        ) as run_sweep:
            page = _page("2_Experiments.py")
            self.assertFalse(page.exception)
            page.radio(key="n_experiment_data_source").set_value("Upload Custom CSV").run(timeout=30)
            page.file_uploader(key="n_experiment_csv").upload("prices.csv", csv_bytes).run(timeout=30)

            run_button = next(button for button in page.button if button.label == "Run experiment")
            self.assertFalse(run_button.disabled)
            run_button.click().run(timeout=30)

        self.assertFalse(page.exception)
        self.assertTrue(any(item.value == "Experiment results" for item in page.header))
        self.assertEqual(page.session_state["experiment_result"].total_runs, 2)
        self.assertEqual(page.session_state["experiment_result"].successful_runs, 2)
        self.assertEqual(run_sweep.call_args.args[1], [3, 4])

    def test_model_lab_explains_when_no_saved_model_or_training_universe_exists(self):
        missing_paths = {name: PROJECT_ROOT / "artifacts" / f"missing-{name}.joblib" for name in (
            "dummy_prior", "gradient_boosting", "mlp", "random_forest", "logistic_regression"
        )}
        with patch.dict("config.ML_MODEL_PATHS", missing_paths), patch(
            "data_acess.db_utils.fetch_all_dataset_names", return_value=[]
        ), patch("train_ml.run_training") as run_training:
            page = _page("4_Model_Lab.py")

        self.assertFalse(page.exception)
        self.assertTrue(any("No saved Random forest model" in item.value for item in page.info))
        self.assertTrue(any("No market universes are available" in item.value for item in page.info))
        run_training.assert_not_called()

    def test_model_lab_displays_saved_artifact_metadata_and_features(self):
        with TemporaryDirectory() as directory:
            artifact_path = Path(directory) / "random_forest.joblib"
            artifact_path.touch()
            model_paths = {
                name: artifact_path if name == "random_forest" else Path(directory) / f"{name}.joblib"
                for name in (
                    "dummy_prior", "gradient_boosting", "mlp", "random_forest", "logistic_regression"
                )
            }
            artifact = {
                "metadata": {
                    "model_name": "random_forest",
                    "training_examples": 120,
                    "training_positive_rate": 0.25,
                    "asset_count": 4,
                    "universe": "Test universe",
                    "membership_type": "synthetic",
                    "years_requested": 1,
                    "first_price_date": "2025-01-01",
                    "last_price_date": "2025-12-31",
                    "window_triples": [[30, 30, 30]],
                    "b_percents": [-10],
                    "supported_k_targets": [3],
                    "excluded_tickers": [],
                },
                "feature_columns": ["k_active", "prior_mean_volatility"],
            }
            with patch.dict("config.ML_MODEL_PATHS", model_paths), patch(
                "machine_learning.baseline.load_model_artifact", return_value=artifact
            ), patch("data_acess.db_utils.fetch_all_dataset_names", return_value=[]):
                page = _page("4_Model_Lab.py")

        self.assertFalse(page.exception)
        self.assertIn("Random Forest", [item.value for item in page.metric])
        self.assertIn("120", [item.value for item in page.metric])
        feature_table = page.dataframe[0].value
        self.assertEqual(feature_table["Feature"].tolist(), artifact["feature_columns"])

    def test_model_comparison_requires_a_predictor_run(self):
        page = _page("3_Model_Comparison.py")

        self.assertFalse(page.exception)
        self.assertTrue(any("Run an analysis in Predictor Engine first" in item.value for item in page.info))

    def test_model_comparison_runs_selected_models_and_displays_probabilities(self):
        context = {
            "run_id": "predictor-run-1",
            "prices": _prices(90),
            "asset_count": 4,
            "k_target": 3,
            "k_prior": 30,
            "k": 30,
            "b_percent": -10.0,
            "frequency": "1d",
            "data_source": "Uploaded CSV",
            "target_date": "2025-05-01",
        }
        rows = [
            {"Model": "Original algorithm", "Probability": 0.12, "Status": "Completed"},
            {"Model": "Logistic regression", "Probability": 0.18, "Status": "Completed"},
        ]
        with patch("application.model_comparison.compare_models", return_value=(
            SimpleNamespace(model_output={"crash_probability": 0.12}), rows
        )) as compare_models:
            page = AppTest.from_file(str(PROJECT_ROOT / "pages" / "3_Model_Comparison.py"))
            page.session_state["last_prediction_context"] = context
            page.run(timeout=30)
            self.assertFalse(page.exception)
            page.multiselect(key="comparison_models").set_value(["Logistic regression"])
            submit = next(button for button in page.button if button.label == "Run comparison")
            submit.click().run(timeout=30)

        self.assertFalse(page.exception)
        self.assertTrue(any(item.value == "Results" for item in page.subheader))
        self.assertEqual(page.session_state["model_comparison_result"]["selected_models"], ["Logistic regression"])
        self.assertEqual(compare_models.call_args.kwargs["selected_models"], ["Logistic regression"])
        result_table = page.dataframe[-1].value
        self.assertEqual(result_table["Crash probability"].tolist(), ["12.0000%", "18.0000%"])

    def test_econometric_page_rejects_uploaded_history_shorter_than_one_year(self):
        context = {
            "run_id": "short-history",
            "frequency": "1d",
            "data_source": "Upload Custom CSV",
            "prices": _prices(100),
            "k": 21,
        }
        page = AppTest.from_file(str(PROJECT_ROOT / "pages" / "5_Econometric_Risk.py"))
        page.session_state["last_prediction_context"] = context
        page.run(timeout=30)

        self.assertFalse(page.exception)
        self.assertTrue(any("At least 252 are required" in item.value for item in page.warning))
        self.assertEqual(len(page.button), 0)

    def test_econometric_page_runs_on_valid_history_and_renders_risk_metrics(self):
        prices = _prices(260, assets=3)
        context = {
            "run_id": "valid-history",
            "frequency": "1d",
            "data_source": "Upload Custom CSV",
            "prices": prices,
            "k": 21,
        }
        asset_volatility = pd.DataFrame(
            {
                "current_daily_volatility": [0.01, 0.02, 0.03],
                "forecast_horizon_volatility": [0.05, 0.07, 0.09],
            },
            index=prices.columns,
        )
        correlation = pd.DataFrame(np.eye(3), index=prices.columns, columns=prices.columns)
        result = EconometricRiskResult(
            asset_volatility=asset_volatility,
            conditional_correlation=correlation,
            dcc_alpha=0.04,
            dcc_beta=0.90,
            mean_pairwise_correlation=0.25,
            p90_pairwise_correlation=0.40,
            portfolio_var_95=0.03,
            portfolio_es_95=0.05,
            portfolio_var_99=0.06,
            portfolio_es_99=0.08,
            observations=len(prices),
        )
        with patch("econometrics.risk.analyze_econometric_risk", return_value=result) as analyze:
            page = AppTest.from_file(str(PROJECT_ROOT / "pages" / "5_Econometric_Risk.py"))
            page.session_state["last_prediction_context"] = context
            page.run(timeout=30)
            self.assertFalse(page.exception)
            submit = next(button for button in page.button if button.label == "Run econometric analysis")
            submit.click().run(timeout=30)

        self.assertFalse(page.exception)
        analyze.assert_called_once()
        self.assertEqual(analyze.call_args.kwargs["horizon"], 21)
        self.assertTrue(any("Historical equal-weight portfolio VaR / ES" in item.value for item in page.subheader))
        self.assertIn("3.00%", [item.value for item in page.metric])
        self.assertEqual(page.session_state["econometric_risk_result"]["run_id"], "valid-history")


if __name__ == "__main__":
    unittest.main()
