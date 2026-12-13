import unittest

import numpy as np
import pandas as pd

from application.cash_rates import cash_index_from_daily_returns, daily_returns_from_annual_yield
from application.crash_signal_evaluation import risk_comparison
from application.mode3_backtest import Mode3BacktestConfig, run_mode3_backtest


class CashIndexTests(unittest.TestCase):
    def test_index_compounds_daily_returns_from_one(self):
        dates = pd.bdate_range("2020-01-01", periods=4)
        index = cash_index_from_daily_returns(pd.Series([0.5, 0.01, 0.02, 0.0], index=dates), dates)
        self.assertEqual(index.iloc[0], 1.0)                 # the first day's own return is not used
        self.assertAlmostEqual(index.iloc[-1], 1.01 * 1.02)

    def test_a_missing_rate_is_refused_not_filled(self):
        dates = pd.bdate_range("2020-01-01", periods=4)
        with self.assertRaises(ValueError):
            cash_index_from_daily_returns(pd.Series([0.0, 0.01, 0.01], index=dates[[0, 1, 3]]), dates)

    def test_yield_is_earned_from_the_next_day_only(self):
        dates = pd.bdate_range("2020-01-06", periods=4)          # Mon..Thu
        quotes = pd.Series([2.52, 5.04], index=[dates[0], dates[2]])   # no quote on Tuesday
        daily = daily_returns_from_annual_yield(quotes, dates)
        self.assertTrue(np.isnan(daily.iloc[0]))
        self.assertAlmostEqual(daily.iloc[1], 0.0001)        # Monday's quote, earned on Tuesday
        self.assertAlmostEqual(daily.iloc[2], 0.0001)        # still Monday's quote (none on Tuesday)
        self.assertAlmostEqual(daily.iloc[3], 0.0002)        # Wednesday's new quote, earned on Thursday


class BacktestCashInterestTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2021-01-01", periods=12)
        rng = np.random.default_rng(0)
        self.prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (12, 3)), axis=0)),
                                   index=dates, columns=["A", "B", "C"])
        self.config = Mode3BacktestConfig(dates[4], 2, 2, 2, 5)
        self.cash = cash_index_from_daily_returns(pd.Series(0.001, index=dates), dates)

    def _run(self, cash_weight, cash_index=None):
        def runner(prior, active, n, kp, k, k_target, **kwargs):
            return {"pi_star": [(1 - cash_weight) / 3] * 3, "pi_cash": cash_weight}
        return run_mode3_backtest(self.prices, self.config, algorithm_runner=runner, cash_index=cash_index)

    def test_cash_earns_nothing_by_default(self):
        result = self._run(1.0)
        self.assertAlmostEqual(result.mode3_return, 0.0)
        self.assertEqual(result.cash_return, 0.0)

    def test_all_cash_earns_exactly_the_tbill_return(self):
        result = self._run(1.0, self.cash)
        self.assertAlmostEqual(result.cash_return, 1.001 ** 5 - 1)
        self.assertAlmostEqual(result.mode3_return, 1.001 ** 5 - 1)

    def test_interest_only_changes_the_cash_part_and_not_equal_weight(self):
        without = self._run(0.4)
        with_interest = self._run(0.4, self.cash)
        self.assertAlmostEqual(with_interest.mode3_return - without.mode3_return, 0.4 * (1.001 ** 5 - 1))
        self.assertEqual(with_interest.equal_weight_return, without.equal_weight_return)

    def test_a_gap_in_the_cash_index_fails_the_run(self):
        result = self._run(0.4, self.cash.drop(self.cash.index[6]))
        self.assertFalse(result.succeeded)


class ExcessReturnSharpeTests(unittest.TestCase):
    def test_sharpe_uses_returns_above_the_tbill_when_known(self):
        paired = pd.DataFrame({"return_on": [0.03, 0.01, 0.03, 0.01], "return_off": [0.03, 0.01, 0.03, 0.01],
                               "equal_weight_return": [0.04, 0.0, 0.04, 0.0], "cash_return": [0.01] * 4})
        risk = risk_comparison(paired, periods_per_year=4)
        self.assertTrue(risk["sharpe_uses_tbill"])
        excess = pd.Series([0.02, 0.0, 0.02, 0.0])
        self.assertAlmostEqual(risk["on_sharpe_annual"], excess.mean() / excess.std() * 2)
        self.assertAlmostEqual(risk["tbill_annual_return"], 1.01 ** 4 - 1)
        no_rf = risk_comparison(paired.drop(columns="cash_return"), periods_per_year=4)
        self.assertFalse(no_rf["sharpe_uses_tbill"])
        self.assertGreater(no_rf["on_sharpe_annual"], risk["on_sharpe_annual"])


class FrenchRiskFreeFileTests(unittest.TestCase):
    def test_reads_the_rf_column_as_a_decimal(self):
        from fetch_french_industries import parse_riskfree_daily

        text = ("This file was created by using the 202610 CRSP database.\n\n"
                ",Mkt-RF,SMB,HML,RF\n19260701,    0.09,   -0.23,   -0.28,    0.01\n"
                "19260702,    0.45,   -0.34,   -0.03,    0.02\n\nCopyright\n")
        rf = parse_riskfree_daily(text)
        self.assertEqual(len(rf), 2)
        self.assertAlmostEqual(rf.iloc[1], 0.0002)


if __name__ == "__main__":
    unittest.main()
