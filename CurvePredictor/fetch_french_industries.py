"""Download Kenneth French's 12 US industry portfolios (daily) and save a price index.

Source: Kenneth R. French Data Library, "12 Industry Portfolios [Daily]",
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
Value-weighted daily returns (dividends included) of all NYSE/AMEX/NASDAQ stocks in
CRSP, grouped into 12 industries, from July 1926.  CRSP includes companies that were
later delisted, so the data have no survivorship bias.

Output: data/french_12_industries_daily_vw.csv, one column per industry, a price
index that starts at 100 (cumulative product of 1 + daily return).
It also saves data/french_daily_riskfree.csv: the daily 1-month Treasury-bill return
(column RF of the "Fama/French 3 Factors [Daily]" file, as a decimal), used to pay
interest on cash in the backtest.  Run once:
    .venv\\Scripts\\python.exe fetch_french_industries.py
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/12_Industry_Portfolios_daily_CSV.zip"
OUTPUT = Path(__file__).resolve().parent / "data" / "french_12_industries_daily_vw.csv"
FACTORS_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
RISKFREE_OUTPUT = Path(__file__).resolve().parent / "data" / "french_daily_riskfree.csv"


def parse_value_weighted_daily(text: str) -> pd.DataFrame:
    """Daily value-weighted returns (in percent) from the library's CSV text.

    The file holds several tables one after another; the first table, under the
    'Average Value Weighted Returns -- Daily' title, is used.  Rows end at the first
    blank line.  Missing values (-99.99 or -999) are not allowed and raise an error.
    """
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if "Value Weighted Returns" in line and "Daily" in line)
    header = [name.strip() for name in lines[start + 1].split(",")]
    rows = []
    for line in lines[start + 2:]:
        if not line.strip():
            break
        parts = [part.strip() for part in line.split(",")]
        rows.append(parts)
    frame = pd.DataFrame(rows, columns=["date"] + header[1:])
    frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%d")
    frame = frame.set_index("date").astype(float)
    if (frame <= -99.0).any().any():
        raise ValueError("The industry file contains missing-value markers.")
    return frame


def parse_riskfree_daily(text: str) -> pd.Series:
    """Daily Treasury-bill return (decimal) from the factors file: column RF of the first table."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.replace(" ", "").startswith(",Mkt-RF"))
    header = [name.strip() for name in lines[start].split(",")]
    rf_column = header.index("RF")
    dates, values = [], []
    for line in lines[start + 1:]:
        if not line.strip():
            break
        parts = [part.strip() for part in line.split(",")]
        dates.append(pd.to_datetime(parts[0], format="%Y%m%d"))
        values.append(float(parts[rf_column]) / 100.0)
    series = pd.Series(values, index=pd.DatetimeIndex(dates, name="date"), name="rf_daily")
    if (series <= -0.99).any():
        raise ValueError("The factors file contains missing-value markers in RF.")
    return series


def _download_csv_text(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research data download)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        return archive.read(name).decode("latin-1")


def returns_to_prices(returns_percent: pd.DataFrame) -> pd.DataFrame:
    """Price index starting at 100: cumulative product of (1 + r / 100)."""
    return 100.0 * (1.0 + returns_percent / 100.0).cumprod()


def main() -> None:
    prices = returns_to_prices(parse_value_weighted_daily(_download_csv_text(URL)))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(OUTPUT, float_format="%.8g")
    print(f"Saved {prices.shape[1]} industries, {len(prices)} days "
          f"({prices.index[0].date()} to {prices.index[-1].date()}) to {OUTPUT}")
    riskfree = parse_riskfree_daily(_download_csv_text(FACTORS_URL))
    riskfree.to_csv(RISKFREE_OUTPUT, float_format="%.6g")
    print(f"Saved the daily T-bill return, {len(riskfree)} days "
          f"({riskfree.index[0].date()} to {riskfree.index[-1].date()}) to {RISKFREE_OUTPUT}")


if __name__ == "__main__":
    main()
