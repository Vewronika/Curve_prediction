"""Daily portfolio prices from the Kenneth R. French Data Library.

The library publishes daily *returns* (in percent) for portfolios built from
all US stocks in CRSP, including companies that were later delisted, so these
series have no survivorship bias. This module downloads a file once, converts
the value-weighted returns into price indices that start at 100, and saves
them in ``data/`` in the same wide format as the other price files (first
column ``date``, one column per portfolio).

Missing values in the library (-99.99 or -999: the portfolio had no firms
that day) are left empty. The history builder then keeps only dates where
every chosen portfolio has a price.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# name -> (zip file in the library, saved price file)
FRENCH_FILES = {
    "industries49": ("49_Industry_Portfolios_daily_CSV.zip", "french_49_industries_daily_vw.csv"),
    "size-bm100": ("100_Portfolios_10x10_Daily_CSV.zip", "french_100_size_bm_daily_vw.csv"),
}
MISSING = (-99.99, -999.0)


def parse_value_weighted_returns(text: str) -> pd.DataFrame:
    """The first (value-weighted) daily return table of a library CSV, in percent.

    The files start with notes, then a section title, a header line that begins
    with a comma, and rows ``YYYYMMDD, r1, r2, ...``; later sections (equal
    weighted, number of firms, ...) follow, each starting with a title line.
    """
    lines = text.splitlines()
    header_index = next(
        (i for i, line in enumerate(lines) if line.startswith(",")), None
    )
    if header_index is None:
        raise ValueError("No table header found in the French library file.")
    columns = [c.strip() for c in lines[header_index].split(",")[1:]]
    rows = []
    for line in lines[header_index + 1 :]:
        if not line.strip():
            continue  # some copies have blank lines between rows; a new section starts with a title
        first = line.split(",", 1)[0].strip()
        if not (len(first) == 8 and first.isdigit()):
            break
        values = [v.strip() for v in line.split(",")]
        if len(values) != len(columns) + 1:
            raise ValueError(f"Row {first} has {len(values) - 1} values, expected {len(columns)}.")
        rows.append(values)
    if not rows:
        raise ValueError("The value-weighted table is empty.")
    frame = pd.DataFrame(
        [[float(v) for v in row[1:]] for row in rows],
        index=pd.to_datetime([row[0] for row in rows], format="%Y%m%d"),
        columns=columns,
    )
    frame.index.name = "date"
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("Dates in the French library file are not unique and increasing.")
    return frame.mask(frame.isin(MISSING))


def returns_to_prices(returns_percent: pd.DataFrame, start_value: float = 100.0) -> pd.DataFrame:
    """Price indices from percent returns; a column starts at ``start_value`` on its
    first valid day (the price after that day's return) and is empty on missing days.

    After a gap a series restarts from its last price, so the return over the
    gap is lost; the history builder never uses windows that contain a gap
    because it keeps only complete dates.
    """
    # A return of -100% (seen in a few 1920s-30s portfolios holding one firm) has no
    # price after it, so that day is treated as missing like the library's own gaps.
    returns_percent = returns_percent.mask(returns_percent <= -100.0)
    growth = 1.0 + returns_percent / 100.0
    prices = start_value * growth.cumprod(skipna=True)
    return prices.where(returns_percent.notna())


def load_french_prices(name: str, *, refresh: bool = False, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Saved prices for ``name`` (see FRENCH_FILES); downloads and converts them once."""
    if name not in FRENCH_FILES:
        raise ValueError(f"Unknown French data set {name!r}; choose from {sorted(FRENCH_FILES)}.")
    zip_name, price_name = FRENCH_FILES[name]
    path = Path(data_dir) / price_name
    if refresh or not path.exists():
        with urllib.request.urlopen(BASE_URL + zip_name, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"{zip_name} should hold one CSV file, found {csv_names}.")
        text = archive.read(csv_names[0]).decode("latin-1")
        prices = returns_to_prices(parse_value_weighted_returns(text))
        path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(path, index_label="date", float_format="%.8g")
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    if not np.isfinite(prices.to_numpy(dtype=float)[~prices.isna().to_numpy()]).all():
        raise ValueError(f"{path} holds non-finite prices.")
    return prices


__all__ = ["FRENCH_FILES", "load_french_prices", "parse_value_weighted_returns", "returns_to_prices"]
