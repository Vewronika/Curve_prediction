"""Interest on cash for the Mode 3 backtest.

The backtest needs, for every price date, the value of 1 unit of money kept in cash
(a "cash index").  The cash part of a portfolio then grows by
cash_index[end] / cash_index[cutoff] over a holding period.

Two sources:
  * Kenneth French's daily 1-month Treasury-bill return (data/french_daily_riskfree.csv,
    saved by fetch_french_industries.py), for the 1926-1998 industry data.  The value on
    day t is the return earned on day t.
  * Yahoo's ^IRX, the 13-week Treasury-bill yield in percent per year, for the Yahoo ETF
    data.  The yield quoted on one day is earned on the next trading day (no look-ahead):
    daily return = yield / 100 / 252.  On stock-trading days without a bill quote (bond
    holidays) the last quote stays valid: it is an interest rate, not a price.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def cash_index_from_daily_returns(daily_returns: pd.Series, dates: pd.Index) -> pd.Series:
    """Value of 1 unit of cash on each of ``dates`` (1.0 on the first date).

    ``daily_returns`` must have a value for every date after the first one; a gap raises an
    error instead of being filled.  The first date's own return is not needed.
    """
    index = pd.DatetimeIndex(pd.to_datetime(dates))
    returns = pd.to_numeric(daily_returns, errors="coerce")
    returns.index = pd.DatetimeIndex(pd.to_datetime(returns.index))
    aligned = returns.reindex(index)
    if aligned.iloc[1:].isna().any():
        missing = aligned.index[1:][aligned.iloc[1:].isna()]
        raise ValueError(f"No cash return for {len(missing)} price dates, e.g. {missing[0].date()}.")
    aligned.iloc[0] = 0.0
    if (aligned <= -1.0).any():
        raise ValueError("A daily cash return of -100% or less is not possible.")
    return (1.0 + aligned).cumprod().rename("cash_index")


def daily_returns_from_annual_yield(yield_percent: pd.Series, dates: pd.Index,
                                    trading_days: int = TRADING_DAYS_PER_YEAR) -> pd.Series:
    """Daily cash return on ``dates`` from a yield quoted in percent per year.

    The return on a date uses the most recent quote from an EARLIER date, so nothing is
    known before it was published.  The first date gets no return (NaN).
    """
    index = pd.DatetimeIndex(pd.to_datetime(dates))
    quotes = pd.to_numeric(yield_percent, errors="coerce").dropna()
    quotes.index = pd.DatetimeIndex(pd.to_datetime(quotes.index))
    quotes = quotes.sort_index()
    previous_quote = quotes.reindex(index.union(quotes.index)).ffill().shift(1).reindex(index)
    return (previous_quote / 100.0 / trading_days).rename("cash_daily_return")


def load_french_riskfree(path: str | Path) -> pd.Series:
    """The daily T-bill return (decimal) saved by fetch_french_industries.py."""
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    return frame.iloc[:, 0].astype(float)


def fetch_yahoo_tbill_yield(end_date, required_rows: int) -> pd.Series:
    """^IRX (13-week T-bill yield, percent per year) from Yahoo, through ``end_date``."""
    from data_acess import provider

    frame = provider.fetch_stock_data.__wrapped__(["^IRX"], end_date, "1d", required_rows) \
        if hasattr(provider.fetch_stock_data, "__wrapped__") \
        else provider.fetch_stock_data(["^IRX"], end_date, "1d", required_rows)
    column = "^IRX" if "^IRX" in frame.columns else frame.columns[0]
    series = frame[column].astype(float)
    if series.dropna().empty:
        raise ValueError("Yahoo returned no ^IRX quotes.")
    return series


def annualized(cash_index: pd.Series, start, end) -> float:
    """Average yearly cash return between two dates (for reports)."""
    segment = cash_index.loc[start:end]
    if len(segment) < 2:
        return np.nan
    years = (segment.index[-1] - segment.index[0]).days / 365.25
    return float((segment.iloc[-1] / segment.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else np.nan
