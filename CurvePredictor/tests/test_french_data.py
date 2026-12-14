"""Tests for data_acess/french_data.py (Ken French library files -> price files)."""
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from data_acess import french_data
from data_acess.french_data import parse_value_weighted_returns, returns_to_prices

SAMPLE = """This file was created using the 202610 CRSP database.
Missing data are indicated by -99.99 or -999.


  Average Value Weighted Returns -- Daily
,Agric,Food,Soda
19260701,   0.50,  -1.00, -99.99
19260702,   1.00,   2.00, -99.99
19260706,  -2.00,   0.00,   1.00
19260707,   0.00,  -999,    2.00

  Average Equal Weighted Returns -- Daily
,Agric,Food,Soda
19260701,   9.00,   9.00,   9.00
"""


class ParseAndConvert(unittest.TestCase):
    def test_reads_only_the_value_weighted_table(self):
        returns = parse_value_weighted_returns(SAMPLE)
        self.assertEqual(list(returns.columns), ["Agric", "Food", "Soda"])
        self.assertEqual(len(returns), 4)
        self.assertEqual(returns.index[2], pd.Timestamp("1926-07-06"))
        self.assertAlmostEqual(returns.loc["1926-07-06", "Agric"], -2.0)
        self.assertTrue(math.isnan(returns.loc["1926-07-01", "Soda"]))
        self.assertTrue(math.isnan(returns.loc["1926-07-07", "Food"]))

    def test_blank_lines_between_rows_are_skipped(self):
        doubled = SAMPLE.replace("\n1926", "\n\n1926")
        pd.testing.assert_frame_equal(parse_value_weighted_returns(doubled), parse_value_weighted_returns(SAMPLE))

    def test_prices_compound_returns_and_keep_gaps_empty(self):
        prices = returns_to_prices(parse_value_weighted_returns(SAMPLE))
        self.assertAlmostEqual(prices.loc["1926-07-01", "Agric"], 100.5)
        self.assertAlmostEqual(prices.loc["1926-07-06", "Agric"], 100 * 1.005 * 1.01 * 0.98)
        self.assertTrue(math.isnan(prices.loc["1926-07-02", "Soda"]))
        self.assertAlmostEqual(prices.loc["1926-07-07", "Soda"], 100 * 1.01 * 1.02)
        self.assertTrue(math.isnan(prices.loc["1926-07-07", "Food"]))

    def test_minus_100_percent_day_is_missing(self):
        returns = pd.DataFrame({"A": [1.0, -100.0, 2.0]}, index=pd.bdate_range("2000-01-03", periods=3))
        prices = returns_to_prices(returns)
        self.assertTrue(math.isnan(prices["A"].iloc[1]))
        self.assertAlmostEqual(prices["A"].iloc[2], 101 * 1.02)

    def test_bad_files_are_refused(self):
        with self.assertRaises(ValueError):
            parse_value_weighted_returns("no table here")
        with self.assertRaises(ValueError):
            parse_value_weighted_returns(",A,B\n19260701, 1.0\n")

    def test_load_uses_the_saved_file_without_downloading(self):
        with tempfile.TemporaryDirectory() as folder:
            saved = returns_to_prices(parse_value_weighted_returns(SAMPLE))
            saved.to_csv(Path(folder) / french_data.FRENCH_FILES["industries49"][1], index_label="date")
            with mock.patch.object(french_data.urllib.request, "urlopen") as download:
                loaded = french_data.load_french_prices("industries49", data_dir=Path(folder))
            download.assert_not_called()
            pd.testing.assert_frame_equal(loaded, saved, check_freq=False, check_names=False)
        with self.assertRaises(ValueError):
            french_data.load_french_prices("unknown")


class GapFreeBlock(unittest.TestCase):
    def test_drops_columns_with_gaps_after_start(self):
        import build_history_dataset as cli

        index = pd.bdate_range("2000-01-03", periods=6)
        prices = pd.DataFrame({
            "early_gap": [None, 1, 1, 1, 1, 1],
            "late_gap": [1, 1, 1, None, 1, 1],
            "full": [1, 1, 1, 1, 1, 1],
        }, index=index, dtype=float)
        block = cli.gap_free_from(prices, "2000-01-04")
        self.assertEqual(list(block.columns), ["early_gap", "full"])
        self.assertEqual(block.index[0], pd.Timestamp("2000-01-04"))


if __name__ == "__main__":
    unittest.main()
