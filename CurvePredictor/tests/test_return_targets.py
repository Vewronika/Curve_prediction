"""Tests for the market-level options of the v2 expected-return step and the comparison tools.

Includes Test 3 of the comparison plan: synthetic markets where the true
expected return is known, so we can see when each option is closer to the truth.
"""
import math
import unittest

import numpy as np
import pandas as pd

from application.return_target_comparison import (
    INDEX_METHODS,
    forecast_error_summary,
    index_forecast_table,
    stock_error_decomposition,
    stock_forecast_table,
)
from method import algorithm_mode3_v2 as v2

H = 42
K = 63


def _inputs(seed=0, N=30):
    rng = np.random.default_rng(seed)
    m = rng.normal(0.01, 0.06, N)
    V_h = rng.uniform(0.01, 0.03, N)
    return m, V_h, 0.002, 0.003


def _market(rng, N, days, daily_drift, market_sd=0.01, idio_sd=0.015, start=None):
    """Prices (N, days+1) from a one-factor model; daily_drift is the true log drift per day."""
    factor = rng.normal(0.0, market_sd, days)
    steps = daily_drift + factor[None, :] + rng.normal(0.0, idio_sd, (N, days))
    log_p = np.concatenate([np.zeros((N, 1)), np.cumsum(steps, axis=1)], axis=1)
    if start is not None:
        log_p += start[:, None]
    return np.exp(log_p) * 100.0


class ExpectedReturnTargets(unittest.TestCase):
    def test_cross_mean_is_the_original_james_stein(self):
        m, V_h, v_bar, se2 = _inputs()
        r_hat, m_shr, info = v2.expected_returns(m, V_h, v_bar, se2, H, target="cross_mean")
        expected, s = v2.james_stein_shrinkage(m, v_bar, "estimated")
        np.testing.assert_allclose(m_shr, expected)
        np.testing.assert_allclose(r_hat, np.exp(expected + 0.5 * V_h) - 1.0)
        self.assertEqual(info["market_level_weight"], 1.0)
        self.assertAlmostEqual(info["s_hat"], s)

    def test_anchor_sets_the_average_return_and_keeps_the_ranking(self):
        m, V_h, v_bar, se2 = _inputs(1)
        r_hat, m_shr, info = v2.expected_returns(m, V_h, v_bar, se2, H, target="anchor", anchor_annual_return=0.10)
        self.assertAlmostEqual(float(r_hat.mean()), 1.10 ** (H / 252) - 1.0, places=12)
        cross, _ = v2.james_stein_shrinkage(m, v_bar, "estimated")
        np.testing.assert_allclose(m_shr - m_shr.mean(), cross - cross.mean(), atol=1e-12)
        self.assertEqual(info["market_level_weight"], 0.0)
        # the data level is ignored: moving every stock up by 5% changes nothing
        r_shift, _, _ = v2.expected_returns(m + 0.05, V_h, v_bar, se2, H, target="anchor")
        np.testing.assert_allclose(r_shift, r_hat, atol=1e-12)

    def test_bayes_lies_between_data_and_anchor(self):
        m, V_h, v_bar, se2 = _inputs(2)
        cross, *_ = v2.expected_returns(m, V_h, v_bar, se2, H, target="cross_mean")
        anchor, *_ = v2.expected_returns(m, V_h, v_bar, se2, H, target="anchor")
        bayes, _, info = v2.expected_returns(m, V_h, v_bar, se2, H, target="bayes", anchor_uncertainty=0.04)
        tau_h2 = (0.04 * H / 252) ** 2
        self.assertAlmostEqual(info["market_level_weight"], tau_h2 / (tau_h2 + se2))
        low, high = sorted((cross.mean(), anchor.mean()))
        self.assertTrue(low - 1e-12 <= bayes.mean() <= high + 1e-12)
        # limits: exact data -> option (a); no allowed variation -> anchor
        exact, *_ = v2.expected_returns(m, V_h, v_bar, 0.0, H, target="bayes")
        np.testing.assert_allclose(exact, cross, atol=1e-12)
        fixed, *_ = v2.expected_returns(m, V_h, v_bar, se2, H, target="bayes", anchor_uncertainty=0.0)
        np.testing.assert_allclose(fixed, anchor, atol=1e-12)

    def test_zero_target(self):
        m, V_h, v_bar, se2 = _inputs(3)
        _, m_shr, info = v2.expected_returns(m, V_h, v_bar, se2, H, target="zero")
        s0 = max(0.0, 1.0 - (m.size - 2) * v_bar / float(np.sum(m ** 2)))
        np.testing.assert_allclose(m_shr, s0 * m)
        self.assertAlmostEqual(info["s_hat"], s0)
        _, unshrunk, _ = v2.expected_returns(m, V_h, v_bar, se2, H, target="zero", shrinkage=1.0)
        np.testing.assert_allclose(unshrunk, m)

    def test_invalid_settings(self):
        m, V_h, v_bar, se2 = _inputs()
        with self.assertRaises(ValueError):
            v2.expected_returns(m, V_h, v_bar, se2, H, target="momentum")
        with self.assertRaises(ValueError):
            v2.expected_returns(m, V_h, v_bar, se2, H, target="anchor", anchor_annual_return=-1.5)
        with self.assertRaises(ValueError):
            v2.expected_returns(m, V_h, v_bar, se2, H, target="bayes", anchor_uncertainty=-0.1)
        with self.assertRaises(ValueError):
            v2.expected_returns(m, V_h[:-1], v_bar, se2, H)

    def test_forecast_inputs(self):
        rng = np.random.default_rng(4)
        prior = _market(rng, 6, K, 0.0005)
        active = _market(rng, 6, K, 0.0005, start=np.log(prior[:, -1] / 100.0))
        inputs = v2.return_forecast_inputs(prior, active, K, H)
        np.testing.assert_allclose(inputs["m"], H * np.log(prior[:, -1] / prior[:, 0]) / K)
        x_prior = np.diff(np.log(prior), axis=1)
        self.assertAlmostEqual(inputs["market_se2"], H * H * x_prior.mean(axis=0).var() / K)
        np.testing.assert_allclose(inputs["V_h"], H * np.diff(np.log(active), axis=1).var(axis=1))


class RunAlgorithmWithTargets(unittest.TestCase):
    FAST = dict(simulation_paths=200, null_band_replicates=200, max_stock_weight=0.3)

    def _windows(self, seed=5, N=8, Kw=40):
        rng = np.random.default_rng(seed)
        prior = _market(rng, N, Kw, 0.0003)
        active = _market(rng, N, Kw, 0.0003, start=np.log(prior[:, -1] / 100.0))
        return prior, active, N, Kw

    def test_default_is_option_a_and_reports_the_target(self):
        prior, active, N, Kw = self._windows()
        default = v2.run_algorithm_mode3_v2(prior, active, N, Kw, Kw, 2, **self.FAST)
        explicit = v2.run_algorithm_mode3_v2(prior, active, N, Kw, Kw, 2, return_target="cross_mean", **self.FAST)
        self.assertEqual(default["pi_star"], explicit["pi_star"])
        self.assertEqual(default["diagnostics"]["return_target"], "cross_mean")
        self.assertEqual(default["diagnostics"]["market_level_weight"], 1.0)

    def test_anchor_run_gives_a_valid_allocation(self):
        prior, active, N, Kw = self._windows(6)
        out = v2.run_algorithm_mode3_v2(prior, active, N, Kw, Kw, 2, return_target="anchor", **self.FAST)
        self.assertAlmostEqual(sum(out["pi_star"]) + out["pi_cash"], 1.0)
        self.assertAlmostEqual(float(np.mean(out["r_hat"])), 1.10 ** (Kw / 252) - 1.0, places=10)
        with self.assertRaises(ValueError):
            v2.run_algorithm_mode3_v2(prior, active, N, Kw, Kw, 2, return_target="nope", **self.FAST)


class ComparisonTools(unittest.TestCase):
    def _index(self, days=1500, seed=7):
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2000-01-03", periods=days + 1)
        steps = rng.normal(math.log(1.1) / 252, 0.01, days)
        return pd.Series(100 * np.exp(np.concatenate([[0.0], np.cumsum(steps)])), index=dates)

    def test_index_table_has_no_look_ahead(self):
        prices = self._index()
        table = index_forecast_table(prices, k_prior=K, k=K, horizon=H)
        self.assertEqual(list(table.columns[2:2 + len(INDEX_METHODS)]), list(INDEX_METHODS))
        self.assertEqual(len(table), (len(prices) - 1 - 2 * K) // H)
        changed = prices.copy()
        cut = prices.index.get_loc(table["cutoff"].iloc[3])
        changed.iloc[cut + 1:] *= 1.5                     # change only the future of period 3
        table2 = index_forecast_table(changed, k_prior=K, k=K, horizon=H)
        pd.testing.assert_frame_equal(table.iloc[:4, 2:], table2.iloc[:4, 2:])
        self.assertNotAlmostEqual(table["realized"].iloc[3], table2["realized"].iloc[3])

    def test_error_summary(self):
        table = pd.DataFrame({"realized": [0.1, -0.05, 0.02, 0.03], "a": [0.0, 0.0, 0.0, 0.0],
                              "b": [0.1, -0.05, 0.02, 0.03]})
        summary = forecast_error_summary(table, ["a", "b"], baseline="a").set_index("method")
        self.assertAlmostEqual(summary.loc["a", "r2_vs_a"], 0.0)
        self.assertAlmostEqual(summary.loc["b", "r2_vs_a"], 1.0)
        self.assertAlmostEqual(summary.loc["b", "mse"], 0.0)

    def test_stock_decomposition_adds_up(self):
        rng = np.random.default_rng(8)
        N, days = 10, 400
        dates = pd.bdate_range("2020-01-02", periods=days + 1)
        prices = pd.DataFrame(_market(rng, N, days, 0.0004).T, index=dates, columns=[f"S{i}" for i in range(N)])
        cutoffs = [dates[2 * K + j * H] for j in range(4)]
        table = stock_forecast_table(prices, cutoffs, k_prior=K, k=K, horizon=H)
        self.assertEqual(len(table), 4 * N)
        c0 = prices.index.get_loc(cutoffs[0])
        np.testing.assert_allclose(table["realized"].iloc[:N], prices.iloc[c0 + H] / prices.iloc[c0] - 1.0)
        summary = stock_error_decomposition(table, v2.RETURN_TARGETS).set_index("target")
        for target in v2.RETURN_TARGETS:
            error = table["realized"] - table[target]
            self.assertAlmostEqual(summary.loc[target, "total_mse"], float((error ** 2).mean()))
            market = error.groupby(table["cutoff"]).mean()
            self.assertAlmostEqual(summary.loc[target, "market_mse"], float((market ** 2).mean()))
        # same deviations for cross_mean / anchor / bayes -> same ranking skill
        self.assertAlmostEqual(summary.loc["anchor", "mean_rank_ic"], summary.loc["cross_mean", "mean_rank_ic"])


class SyntheticMarketTest(unittest.TestCase):
    """Test 3: known truth.  Which market level is closer to the true next-period return?"""

    def _market_mse(self, level_sd_per_horizon, replicates=400, seed=11, N=30):
        rng = np.random.default_rng(seed)
        log_anchor = H / 252 * math.log(1.10)
        sq = {target: [] for target in v2.RETURN_TARGETS}
        for _ in range(replicates):
            level = rng.normal(log_anchor, level_sd_per_horizon)   # true log return over H, persistent
            drift = level / H
            prior = _market(rng, N, K, drift)
            active = _market(rng, N, K, drift, start=np.log(prior[:, -1] / 100.0))
            future = _market(rng, N, H, drift)
            realized = future[:, -1] / future[:, 0] - 1.0
            inputs = v2.return_forecast_inputs(prior, active, K, H)
            for target in v2.RETURN_TARGETS:
                r_hat, _, _ = v2.expected_returns(inputs["m"], inputs["V_h"], inputs["v_bar"],
                                                  inputs["market_se2"], H, target=target)
                sq[target].append((realized.mean() - r_hat.mean()) ** 2)
        return {target: float(np.mean(values)) for target, values in sq.items()}

    def test_stable_expected_return_favours_the_anchor(self):
        mse = self._market_mse(level_sd_per_horizon=0.005)
        self.assertLess(mse["anchor"], mse["cross_mean"])
        self.assertLess(mse["bayes"], mse["cross_mean"])

    def test_strongly_varying_expected_return_favours_the_data(self):
        mse = self._market_mse(level_sd_per_horizon=0.20)
        self.assertLess(mse["cross_mean"], mse["anchor"])


if __name__ == "__main__":
    unittest.main()
