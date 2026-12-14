import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).resolve().parents[1] / "pages" / "6_Backtest.py")


def research_frame():
    dates = pd.bdate_range("2000-01-03", periods=40, freq="5B")
    rng = np.random.default_rng(1)
    crash = (rng.random(40) < 0.3).astype(int)
    return pd.DataFrame({
        "dataset": "industries", "interval": "1d", "step_days": 1, "portfolio_id": "all", "cutoff": dates,
        "setup_id": "Kp30_K30_H30_B-10_k3", "k_prior": 30, "k_active": 30, "horizon": 30, "b_percent": -10.0,
        "k_target": 3, "N": 12, "q": 0.25, "crash_count": crash * 4, "crash": crash,
        "mode1_probability": rng.random(40) * 0.1, "mode1plus_probability": rng.random(40) * 0.4,
    })


def live_prices():
    rng = np.random.default_rng(2)
    index = pd.bdate_range("2023-01-02", periods=160)
    return pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.02, size=(160, 4)), axis=0)), index=index, columns=list("ABCD")
    )


class BacktestPage(unittest.TestCase):
    def test_research_table_shows_scores_and_charts(self):
        table = {"path": Path("fake.csv"), "name": "fake", "meta": {}, "label": "fake (industries)"}
        with patch("application.backtest.list_history_tables", return_value=[table]), patch(
            "application.backtest.load_history_table", return_value=research_frame()
        ), patch.object(Path, "stat", return_value=type("S", (), {"st_mtime": 1.0})()):
            page = AppTest.from_file(PAGE).run(timeout=30)
        self.assertFalse(page.exception, page.exception)
        self.assertIn("How good were the forecasts?", [s.value for s in page.subheader])
        scores = page.dataframe[0].value
        self.assertEqual(list(scores["Model"]), ["Mode 1", "Mode 1+"])

    def test_no_research_tables_explains_how_to_build_them(self):
        with patch("application.backtest.list_history_tables", return_value=[]):
            page = AppTest.from_file(PAGE).run(timeout=30)
        self.assertFalse(page.exception)
        self.assertTrue(any("run_overnight_builds" in i.value for i in page.info))

    def test_live_portfolio_backtest_runs_and_warns_about_survivorship(self):
        companies = pd.DataFrame({"ticker": list("ABCD"), "company_name": ["a", "b", "c", "d"]})
        report = {"removed": [], "replacements": []}
        with patch("data_acess.db_utils.fetch_all_dataset_names", return_value=["Test"]), patch(
            "data_acess.db_utils.fetch_companies_by_dataset", return_value=companies
        ), patch("data_acess.provider.get_sliced_portfolio", return_value=(live_prices(), report)) as fetch:
            page = AppTest.from_file(PAGE)
            page.session_state["bt_source"] = "My portfolio (live market data)"
            page.session_state["bt_k_prior"] = 10
            page.session_state["bt_k"] = 10
            page.session_state["bt_stride"] = 5
            page.session_state["bt_modes"] = ["mode1"]
            page.run(timeout=30)
            self.assertFalse(page.exception, page.exception)
            page.button[0].click().run(timeout=60)

        self.assertFalse(page.exception, page.exception)
        fetch.assert_called_once()
        self.assertTrue(any("Survivorship" in w.value for w in page.warning))
        self.assertIn("Forecasts over time", [s.value for s in page.subheader])
        self.assertIn("backtest_live_result", page.session_state)

    def test_prefill_from_predictor_opens_my_portfolio_with_the_run_settings(self):
        companies = pd.DataFrame({"ticker": list("ABCDE"), "company_name": list("abcde")})
        with patch("data_acess.db_utils.fetch_all_dataset_names", return_value=["Other", "Test"]), patch(
            "data_acess.db_utils.fetch_companies_by_dataset", return_value=companies
        ):
            page = AppTest.from_file(PAGE)
            page.session_state["backtest_prefill"] = {
                "tickers": ["B", "C", "D"], "universe": "Test", "interval": "1wk",
                "k_prior": 12, "k": 6, "b_percent": -20.0, "k_target": 3,
            }
            page.run(timeout=30)

        self.assertFalse(page.exception, page.exception)
        self.assertEqual(page.radio(key="bt_source").value, "My portfolio (live market data)")
        self.assertEqual(page.selectbox(key="bt_universe").value, "Test")
        self.assertEqual(page.multiselect(key="bt_tickers").value, ["B", "C", "D"])
        self.assertEqual(page.selectbox(key="bt_interval").value, "1wk")
        self.assertEqual(page.number_input(key="bt_k").value, 6)
        self.assertEqual(page.number_input(key="bt_b_percent").value, -20.0)
        self.assertNotIn("backtest_prefill", page.session_state)


if __name__ == "__main__":
    unittest.main()
