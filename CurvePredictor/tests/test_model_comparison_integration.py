import contextlib
import io
import unittest

import numpy as np
import pandas as pd

from application.model_comparison import algorithm_outputs, compare_models
from data_acess import math_adapter
from machine_learning.stacking import BASE_MODELS, META
from method import algorithm
try:  # the same module object as unittest discovery, so the models are trained once
    from test_stacking import synthetic_prices, trained_synthetic_models
except ImportError:
    from tests.test_stacking import synthetic_prices, trained_synthetic_models


def prices(assets=5, rows=80, seed=17):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, size=(rows, assets)), axis=0)),
        columns=[f"ASSET_{i}" for i in range(assets)],
        index=pd.date_range("2025-01-01", periods=rows, freq="B"),
    )


class ModelComparison(unittest.TestCase):
    def test_without_trained_models_shows_the_four_modes_and_explains(self):
        comparison = compare_models(prices=prices(), k_prior=20, k=10, k_target=3, b_percent=-5, trained=None)
        self.assertEqual([e.key for e in comparison.estimates], ["mode1", "mode2", "mode1plus", "mode2plus"])
        self.assertIsNone(comparison.final)
        self.assertTrue(any("Model Lab" in note for note in comparison.notes))

    def test_mode1_equals_the_original_algorithm(self):
        panel = prices()
        fast = algorithm_outputs(panel, k_prior=20, k=10, k_target=3, b_percent=-5, modes=("mode1",))["mode1"]
        prior_inputs, active_inputs, n_assets = math_adapter.df_to_math_inputs(panel, 20, 10)
        with contextlib.redirect_stdout(io.StringIO()):
            original = algorithm.run_algorithm(prior_inputs, active_inputs, n_assets, 20, 10, 3, B=-0.05)
        self.assertAlmostEqual(fast["crash_probability"], original["crash_probability"], places=12)

    def test_with_trained_models_every_model_gives_a_probability(self):
        trained = trained_synthetic_models()
        panel = synthetic_prices(rows=60, assets=5, seed=3)
        comparison = compare_models(prices=panel, k_prior=20, k=10, k_target=3, b_percent=-8, trained=trained)
        keys = [e.key for e in comparison.estimates]
        self.assertEqual(keys, ["mode1", "mode2", "mode1plus", "mode2plus", *BASE_MODELS, META])
        self.assertTrue(all(0 <= e.probability <= 1 for e in comparison.estimates))
        self.assertEqual(comparison.final.key, META)
        self.assertIsNotNone(comparison.estimates[0].test_brier)  # scored on the test years
        self.assertTrue(comparison.models_available)
        self.assertEqual(comparison.notes, [])

    def test_runs_outside_the_training_range_get_a_note(self):
        trained = trained_synthetic_models()
        comparison = compare_models(prices=prices(assets=9), k_prior=20, k=10, k_target=3, b_percent=-8,
                                    frequency="1wk", trained=trained)
        text = " ".join(comparison.notes)
        self.assertIn("weekly", text)
        self.assertIn("N = 9", text)


if __name__ == "__main__":
    unittest.main()
