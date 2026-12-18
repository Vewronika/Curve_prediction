import unittest
from unittest.mock import patch
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from application.pipeline import InsufficientObservationsError


class PredictorPageTests(unittest.TestCase):
    def setUp(self):
        # The page's ML section is tested in test_model_pages; here it runs without trained models.
        models = patch("config.TRAINED_MODELS_PATH", Path(__file__).parent / "no_trained_models.joblib")
        models.start()
        self.addCleanup(models.stop)

    def make_results_page(self):
        page_path = Path(__file__).resolve().parents[1] / "pages" / "1_Predictor_Engine.py"
        page = AppTest.from_file(str(page_path)).run(timeout=60)
        page.session_state["tickers"] = ["AAA", "BBB", "CCC"]
        page.session_state["step"] = 2
        page.run(timeout=60)
        self.assertFalse(page.exception)

        page.session_state["step"] = 3
        page.session_state["data_source"] = "Upload Custom CSV"
        page.session_state["custom_df"] = pd.DataFrame(
            {"AAA": range(1, 62), "BBB": range(2, 63), "CCC": range(3, 64)},
            index=pd.date_range("2026-01-01", periods=61, freq="D"),
        )
        page.session_state["K"] = 30
        page.session_state["K_prior"] = 30
        page.session_state["k_target"] = 3
        return page

    def test_insufficient_csv_history_is_shown_as_warning(self):
        page = self.make_results_page()

        with patch(
            "application.pipeline.run_prediction",
            side_effect=InsufficientObservationsError(
                "Insufficient CSV data: requested 61 observations, but only 60 complete observations are available."
            ),
        ) as run_prediction:
            page.run(timeout=60)

        self.assertFalse(page.exception)
        self.assertTrue(any("Insufficient CSV data" in item.value for item in page.warning))
        run_prediction.assert_called_once()

    def test_successful_csv_run_displays_results(self):
        page = self.make_results_page()
        model_output = {"q": 0.5, "p_star": 0.05, "I_q": 0.1, "crash_probability": 0.01}

        with patch("method.algorithm_fast.run_algorithm_fast", return_value=model_output) as run_algorithm, patch(
            "method.algorithm.run_algorithm_mode2", return_value=model_output
        ) as run_algorithm_mode2:
            page.run(timeout=60)

        self.assertFalse(page.exception)
        self.assertIn("Simulation Results", [item.value for item in page.header])
        self.assertTrue(
            any("Probability of at least" in metric.label for metric in page.metric)
        )
        run_algorithm.assert_called_once()
        run_algorithm_mode2.assert_not_called()

    def test_market_run_shows_what_actually_happened(self):
        page = self.make_results_page()
        page.session_state["data_source"] = "Live Market Data (yfinance)"
        page.session_state["all_dataset_tickers"] = ["AAA", "BBB", "CCC"]
        page.session_state["frequency"] = "1d"
        page.session_state["target_date"] = pd.Timestamp("2024-01-10").date()
        page.session_state["K"] = 5
        page.session_state["K_prior"] = 5

        history = pd.DataFrame(
            100.0, index=pd.bdate_range(end="2024-01-10", periods=11), columns=["AAA", "BBB", "CCC"]
        )
        later = pd.DataFrame(80.0, index=pd.bdate_range("2024-01-11", periods=5), columns=history.columns)
        future = pd.concat([history.iloc[[-1]], later])
        report = {"requested_count": 3, "final_count": 3, "removed": [], "replacements": [], "shortfall": 0}
        model_output = {"q": 1.0, "p_star": 0.05, "I_q": 0.1, "crash_probability": 0.01}

        with patch("data_acess.provider.get_sliced_portfolio", return_value=(history, report)), patch(
            "data_acess.provider.fetch_prices_after", return_value=future
        ) as fetch_after, patch("method.algorithm_fast.run_algorithm_fast", return_value=model_output):
            page.run(timeout=60)

        self.assertFalse(page.exception)
        self.assertIn("What actually happened", [item.value for item in page.subheader])
        self.assertTrue(any("The event happened" in item.value for item in page.error))
        self.assertTrue(any("performed over history" in b.label for b in page.button))
        fetch_after.assert_called_once()

    def test_step_two_settings_survive_reruns_of_the_results(self):
        # Widget values from step 2 used to vanish on the second run of step 3
        # (e.g. after any click there), which made the run fail.
        page_path = Path(__file__).resolve().parents[1] / "pages" / "1_Predictor_Engine.py"
        history = pd.DataFrame(
            100.0, index=pd.bdate_range(end="2024-01-10", periods=61), columns=["AAA", "BBB", "CCC"]
        )
        report = {"requested_count": 3, "final_count": 3, "removed": [], "replacements": [], "shortfall": 0}
        model_output = {"q": 1.0, "p_star": 0.05, "I_q": 0.1, "crash_probability": 0.01}
        with patch("data_acess.provider.get_sliced_portfolio", return_value=(history, report)) as load, patch(
            "data_acess.provider.fetch_prices_after", return_value=history.iloc[[-1]]
        ), patch("method.algorithm_fast.run_algorithm_fast", return_value=model_output):
            page = AppTest.from_file(str(page_path))
            page.session_state["tickers"] = ["AAA", "BBB", "CCC"]
            page.session_state["all_dataset_tickers"] = ["AAA", "BBB", "CCC"]
            page.session_state["step"] = 2
            page.run(timeout=60)
            page.date_input(key="target_date").set_value(pd.Timestamp("2024-01-10").date())
            page.selectbox(key="frequency").set_value("1wk")
            page.run(timeout=60)
            next(b for b in page.button if "Run analysis" in b.label).click().run(timeout=60)
            for _ in range(2):  # later runs of step 3, as after a click on that page
                page.run(timeout=60)

        self.assertFalse(page.exception, page.exception)
        self.assertFalse([e.value for e in page.error])
        self.assertIn("Simulation Results", [item.value for item in page.header])
        last_call = load.call_args.kwargs
        self.assertEqual(str(last_call["end_date"]), "2024-01-10")
        self.assertEqual(last_call["interval"], "1wk")


if __name__ == "__main__":
    unittest.main()
