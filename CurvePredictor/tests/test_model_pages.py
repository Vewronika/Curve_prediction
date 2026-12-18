"""Model comparison and Model Lab pages, with and without trained models."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from machine_learning.stacking import save_models

try:  # the same module object as unittest discovery, so the models are trained once
    from test_stacking import synthetic_table, trained_synthetic_models
except ImportError:
    from tests.test_stacking import synthetic_table, trained_synthetic_models

PAGES = Path(__file__).resolve().parents[1] / "pages"
COMPARISON = str(PAGES / "3_Model_Comparison.py")
LAB = str(PAGES / "4_Model_Lab.py")
BACKTEST = str(PAGES / "6_Backtest.py")


def context(assets=12):
    rng = np.random.default_rng(5)
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.015, size=(70, assets)), axis=0)),
        index=pd.bdate_range("2024-01-02", periods=70), columns=[f"A{i}" for i in range(assets)],
    )
    return {"prices": prices, "asset_count": assets, "k_prior": 20, "k": 10, "k_target": 3, "b_percent": -8.0,
            "frequency": "1d", "data_source": "test", "target_date": "2024-04-08"}


class ModelPages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.models = Path(cls.folder.name) / "models.joblib"
        save_models(trained_synthetic_models(), cls.models)
        cls.missing = Path(cls.folder.name) / "none.joblib"

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def run_page(self, page, models, state=None):
        with patch("config.TRAINED_MODELS_PATH", models), patch("config.HISTORY_DIR", Path(self.folder.name)):
            app = AppTest.from_file(page)
            for key, value in (state or {}).items():
                app.session_state[key] = value
            return app.run(timeout=60)

    def test_comparison_asks_for_a_predictor_run_first(self):
        app = self.run_page(COMPARISON, self.missing)
        self.assertFalse(app.exception, app.exception)
        self.assertIn("Predictor Engine first", app.info[0].value)

    def test_comparison_without_trained_models_shows_the_algorithm_modes(self):
        app = self.run_page(COMPARISON, self.missing, {"last_prediction_context": context()})
        self.assertFalse(app.exception, app.exception)
        self.assertEqual(list(app.dataframe[0].value["Model"]), ["Mode 1", "Mode 2", "Mode 1+", "Mode 2+"])
        self.assertTrue(any("Model Lab" in w.value for w in app.warning))

    def test_comparison_with_trained_models_shows_the_meta_model(self):
        app = self.run_page(COMPARISON, self.models, {"last_prediction_context": context(assets=5)})
        self.assertFalse(app.exception, app.exception)
        models = list(app.dataframe[0].value["Model"])
        self.assertEqual(len(models), 11)
        self.assertEqual(models[-1], "Meta-model")
        self.assertNotEqual(app.metric[4].value, "not trained")  # first metric after the 4 input metrics

    def test_lab_without_models_or_tables(self):
        app = self.run_page(LAB, self.missing)
        self.assertFalse(app.exception, app.exception)
        texts = [i.value for i in app.info]
        self.assertTrue(any("No trained models yet" in t for t in texts))
        self.assertTrue(any("No research history tables" in t for t in texts))

    def test_lab_shows_the_trained_models_scores(self):
        app = self.run_page(LAB, self.models)
        self.assertFalse(app.exception, app.exception)
        scores = app.dataframe[0].value
        self.assertIn("Meta-model", list(scores["Model"]))
        self.assertEqual(app.metric[0].label, "Training rows")

    def test_research_backtest_offers_the_ml_models_on_their_test_years(self):
        table = synthetic_table().drop(columns="table")
        csv = Path(self.folder.name) / "synthetic.csv"
        table.to_csv(csv, index=False)
        entry = {"path": csv, "name": "synthetic", "meta": {}, "label": "synthetic"}
        with patch("application.backtest.list_history_tables", return_value=[entry]):
            app = self.run_page(BACKTEST, self.models)
        self.assertFalse(app.exception, app.exception)
        self.assertIn("meta_probability", app.multiselect[0].value)
        self.assertTrue(any("test years" in i.value for i in app.info))
        self.assertIn("Meta-model", list(app.dataframe[0].value["Model"]))


if __name__ == "__main__":
    unittest.main()
