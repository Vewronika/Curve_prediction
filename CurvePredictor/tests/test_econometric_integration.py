import unittest

import numpy as np
import pandas as pd

from econometrics.risk import analyze_econometric_risk


class EconometricIntegrationTests(unittest.TestCase):
    def test_synthetic_panel_produces_garch_dcc_and_tail_risk_outputs(self):
        try:
            import arch  # noqa: F401
        except ImportError:
            self.skipTest("Optional 'arch' package is not installed.")

        rng = np.random.default_rng(2030)
        correlation = np.array(
            [[1.0, 0.45, 0.25], [0.45, 1.0, 0.35], [0.25, 0.35, 1.0]]
        )
        daily_returns = rng.multivariate_normal(
            mean=[0.0002, 0.0001, 0.00015],
            cov=correlation * 0.00012,
            size=320,
        )
        prices = pd.DataFrame(
            100 * np.exp(np.cumsum(daily_returns, axis=0)),
            columns=["AAA", "BBB", "CCC"],
            index=pd.date_range("2025-01-01", periods=320, freq="B"),
        )

        result = analyze_econometric_risk(prices, horizon=21)

        self.assertEqual(result.asset_volatility.shape[0], 3)
        self.assertEqual(result.conditional_correlation.shape, (3, 3))
        self.assertTrue(np.isfinite(result.conditional_correlation.to_numpy()).all())
        self.assertTrue(
            result.asset_volatility["forecast_horizon_volatility"].gt(0).all()
        )
        self.assertTrue(np.isfinite(result.portfolio_var_95))
        self.assertTrue(np.isfinite(result.portfolio_es_95))
        self.assertEqual(result.observations, len(prices))


if __name__ == "__main__":
    unittest.main()
