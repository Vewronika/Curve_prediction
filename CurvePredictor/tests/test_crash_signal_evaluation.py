import unittest

import numpy as np
import pandas as pd

from application.crash_signal_evaluation import (
    build_forecast_table,
    compare_runs,
    forecast_scores,
    realized_crash_table,
    risk_comparison,
    sharpe_difference_test,
    usable_cutoffs,
)
from method.algorithm_mode3_v2 import binomial_tail_probability

K = 21  # k_months = 1


def _prices(seed=0, n=5, days=400, crash_after=None, crash_assets=(0, 1, 2), drop=0.30):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-01", periods=days)
    log_steps = rng.normal(0.0003, 0.01, size=(days, n))
    prices = pd.DataFrame(100 * np.exp(np.cumsum(log_steps, axis=0)), index=index,
                          columns=[f"A{i}" for i in range(n)])
    if crash_after is not None:
        pos = index.get_loc(crash_after)
        for i in crash_assets:
            # a steady fall of `drop` over the next 10 days, then flat at the lower level
            path = np.concatenate([np.linspace(1.0, 1.0 - drop, 11)[1:], np.full(days - pos - 11, 1.0 - drop)])
            prices.iloc[pos + 1:, i] = prices.iloc[pos, i] * path
    return prices


def _cutoffs(dates, **columns):
    n = len(dates)
    base = {
        "stock_count": 5, "k_prior_months": 1, "k_months": 1, "k_target": 2,
        "cutoff": [d.date() for d in dates], "phase": "development", "purged": False, "succeeded": True,
        "tau": 0.0, "p0": 0.05, "crash_probability": 0.02, "mode3_return": 0.01,
        "equal_weight_return": 0.01, "cash_weight": 0.0,
    }
    base.update(columns)
    return pd.DataFrame({key: (value if isinstance(value, list) else [value] * n) for key, value in base.items()})


class RealizedCrashTests(unittest.TestCase):
    def test_counts_crashed_assets_after_the_cutoff(self):
        cutoff = pd.bdate_range("2020-01-01", periods=400)[100]
        prices = _prices(crash_after=cutoff)
        table = realized_crash_table(prices, _cutoffs([cutoff]), barrier_sigma_multiple=2.0)
        self.assertEqual(table.loc[0, "realized_crash_count"], 3)
        self.assertEqual(table.loc[0, "realized_systemic_crash"], 1.0)
        self.assertEqual(table.loc[0, "outcome_end"], prices.index[100 + K])

    def test_calm_future_gives_no_systemic_crash(self):
        cutoff = pd.bdate_range("2020-01-01", periods=400)[100]
        table = realized_crash_table(_prices(), _cutoffs([cutoff]), barrier_sigma_multiple=2.0)
        self.assertEqual(table.loc[0, "realized_systemic_crash"], 0.0)

    def test_barrier_uses_no_price_after_the_cutoff(self):
        cutoff = pd.bdate_range("2020-01-01", periods=400)[100]
        calm = realized_crash_table(_prices(), _cutoffs([cutoff]), barrier_sigma_multiple=2.0)
        crash = realized_crash_table(_prices(crash_after=cutoff), _cutoffs([cutoff]), barrier_sigma_multiple=2.0)
        self.assertEqual(calm.loc[0, "recomputed_B"], crash.loc[0, "recomputed_B"])
        self.assertLess(calm.loc[0, "recomputed_B"], 0.0)

    def test_failed_and_purged_cutoffs_are_skipped(self):
        dates = list(pd.bdate_range("2020-01-01", periods=400)[[100, 130, 160]])
        cutoffs = _cutoffs(dates, succeeded=[True, False, True], purged=[False, False, True])
        self.assertEqual(len(usable_cutoffs(cutoffs)), 1)
        self.assertEqual(len(realized_crash_table(_prices(), cutoffs, barrier_sigma_multiple=2.0)), 1)

    def test_too_little_future_data_gives_no_outcome(self):
        cutoff = pd.bdate_range("2020-01-01", periods=400)[390]
        table = realized_crash_table(_prices(), _cutoffs([cutoff]), barrier_sigma_multiple=2.0)
        self.assertTrue(np.isnan(table.loc[0, "realized_systemic_crash"]))
        self.assertEqual(len(build_forecast_table(_cutoffs([cutoff]), table, burn_in=0)), 0)


class ForecastTableTests(unittest.TestCase):
    def _table(self, outcomes, **columns):
        dates = pd.bdate_range("2020-01-01", periods=len(outcomes) * K + 1, freq="B")[::K][: len(outcomes)]
        cutoffs = _cutoffs(list(dates), **columns)
        realized = pd.DataFrame({
            "cutoff": pd.to_datetime(dates), "recomputed_B": -0.1, "realized_crash_count": 0,
            "realized_systemic_crash": [float(o) for o in outcomes],
            "outcome_end": pd.to_datetime(dates) + pd.tseries.offsets.BDay(K),
            "realized_equal_weight_return_K": 0.0,
        })
        return cutoffs, realized

    def test_climatology_uses_only_known_outcomes(self):
        cutoffs, realized = self._table([1, 0, 0, 1])
        table = build_forecast_table(cutoffs, realized, burn_in=2)
        self.assertTrue(np.isnan(table.loc[0, "climatology_forecast"]))   # nothing known yet
        self.assertEqual(table.loc[1, "climatology_forecast"], 1.0)       # only the first outcome known
        self.assertEqual(table.loc[3, "climatology_forecast"], 1 / 3)
        self.assertEqual(table["scored"].tolist(), [False, False, True, True])

    def test_calm_forecast_is_the_binomial_tail_at_p0(self):
        cutoffs, realized = self._table([0, 1], p0=0.1)
        table = build_forecast_table(cutoffs, realized, burn_in=0)
        self.assertAlmostEqual(table.loc[0, "calm_forecast"], binomial_tail_probability(2, 5, 0.1))

    def test_a_forecast_that_knows_the_answer_beats_both_benchmarks(self):
        outcomes = [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0]
        cutoffs, realized = self._table(outcomes, crash_probability=[0.9 if o else 0.05 for o in outcomes],
                                        tau=[-1.0 if o else 0.0 for o in outcomes])
        scores = forecast_scores(build_forecast_table(cutoffs, realized, burn_in=4))
        self.assertGreater(scores["skill_vs_calm"], 0.5)
        self.assertGreater(scores["skill_vs_climatology"], 0.5)
        self.assertLess(scores["p_model_better_than_calm"], 0.05)
        self.assertLess(scores["p_model_better_than_climatology"], 0.05)
        self.assertEqual(scores["crash_rate_when_flagged"], 1.0)
        self.assertEqual(scores["false_alarms"], 0)
        self.assertLess(scores["fisher_p_flag_raises_crash_rate"], 0.05)

    def test_a_backwards_forecast_does_not_pass(self):
        outcomes = [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0]
        cutoffs, realized = self._table(outcomes, crash_probability=[0.05 if o else 0.9 for o in outcomes])
        scores = forecast_scores(build_forecast_table(cutoffs, realized, burn_in=4))
        self.assertLess(scores["skill_vs_calm"], 0.0)
        self.assertGreater(scores["p_model_better_than_calm"], 0.5)


class CompareRunsTests(unittest.TestCase):
    def test_signs_and_flagged_dates(self):
        dates = list(pd.bdate_range("2020-01-01", periods=200)[[50, 100, 150]])
        on = _cutoffs(dates, mode3_return=[0.05, 0.02, 0.03], equal_weight_return=[0.01, 0.01, 0.01],
                      tau=[-1.0, 0.0, 0.0], cash_weight=[0.4, 0.0, 0.0])
        off = _cutoffs(dates, mode3_return=[0.01, 0.01, 0.01], cash_weight=[0.1, 0.0, 0.0])
        paired, summary = compare_runs(on, off)
        self.assertAlmostEqual(summary["on_minus_off_mean"], 0.0233333333)
        self.assertEqual(summary["on_minus_off_wins"], 3)
        self.assertGreater(summary["on_minus_off_t"], 0)
        self.assertLess(summary["on_minus_off_p_first_better"], 0.5)
        self.assertEqual(summary["flagged_cutoffs"], 1)
        self.assertAlmostEqual(summary["flagged_extra_cash_mean"], 0.3)
        self.assertAlmostEqual(summary["on_compounded"], 1.05 * 1.02 * 1.03 - 1)
        self.assertEqual(summary["on_max_drawdown_at_cutoffs"], 0.0)

    def test_drawdown_counts_a_fall_from_the_peak(self):
        dates = list(pd.bdate_range("2020-01-01", periods=200)[[50, 100, 150]])
        on = _cutoffs(dates, mode3_return=[0.10, -0.20, 0.05])
        _, summary = compare_runs(on, on)
        self.assertAlmostEqual(summary["on_max_drawdown_at_cutoffs"], -0.20)
        self.assertTrue(np.isnan(summary["on_minus_off_t"]))



class RiskComparisonTests(unittest.TestCase):
    def test_sharpe_test_detects_a_clearly_better_strategy(self):
        rng = np.random.default_rng(1)
        common = rng.normal(0.0, 0.05, 400)
        better = pd.Series(0.03 + common * 0.5)
        worse = pd.Series(0.01 + common)
        test = sharpe_difference_test(better, worse)
        self.assertGreater(test["sharpe_a"], test["sharpe_b"])
        self.assertLess(test["p_a_higher"], 0.01)
        reverse = sharpe_difference_test(worse, better)
        self.assertGreater(reverse["p_a_higher"], 0.99)

    def test_identical_strategies_are_not_different(self):
        x = pd.Series(np.random.default_rng(2).normal(0.01, 0.05, 50))
        test = sharpe_difference_test(x, x + 1e-12 * np.arange(50))
        self.assertAlmostEqual(test["sharpe_a"], test["sharpe_b"], places=6)
        self.assertGreater(test["p_a_higher"], 0.05)

    def test_annualized_numbers(self):
        paired = pd.DataFrame({"return_on": [0.02, 0.02, 0.02, 0.02], "return_off": [0.01, 0.03, 0.01, 0.03],
                               "equal_weight_return": [0.05, -0.02, 0.05, -0.02]})
        risk = risk_comparison(paired, periods_per_year=4)
        self.assertAlmostEqual(risk["on_annual_return"], 1.02 ** 4 - 1)
        self.assertEqual(risk["on_annual_volatility"], 0.0)
        self.assertAlmostEqual(risk["off_annual_volatility"], np.std([0.01, 0.03, 0.01, 0.03], ddof=1) * 2)


class FrenchIndustryFileTests(unittest.TestCase):
    TEXT = (
        "This file was created using the 202610 CRSP database.\n"
        "\n"
        "  Average Value Weighted Returns -- Daily\n"
        "         ,NoDur ,Durbl \n"
        "19260701,   0.50,  -1.00\n"
        "19260702,   1.00,   2.00\n"
        "\n"
        "  Average Equal Weighted Returns -- Daily\n"
        "         ,NoDur ,Durbl \n"
        "19260701,   9.00,   9.00\n"
    )

    def test_reads_only_the_value_weighted_table_and_builds_a_price_index(self):
        from fetch_french_industries import parse_value_weighted_daily, returns_to_prices

        returns = parse_value_weighted_daily(self.TEXT)
        self.assertEqual(list(returns.columns), ["NoDur", "Durbl"])
        self.assertEqual(len(returns), 2)
        prices = returns_to_prices(returns)
        self.assertAlmostEqual(prices.iloc[1]["NoDur"], 100 * 1.005 * 1.01)
        self.assertAlmostEqual(prices.iloc[1]["Durbl"], 100 * 0.99 * 1.02)

    def test_missing_value_markers_are_refused(self):
        from fetch_french_industries import parse_value_weighted_daily

        with self.assertRaises(ValueError):
            parse_value_weighted_daily(self.TEXT.replace("   2.00", "-99.99"))


if __name__ == "__main__":
    unittest.main()
