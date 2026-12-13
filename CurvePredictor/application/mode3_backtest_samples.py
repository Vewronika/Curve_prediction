"""Prepare real yfinance price panels and configuration sweeps for Mode 3.

The requested ticker list defines an ordered universe. A portfolio size N uses
the first N symbols, so callers can control the nested universe by ordering the
list before requesting a sample. One provider call loads the shared panel for
all configurations.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from itertools import product
import math
from numbers import Integral, Real
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from application.mode3_backtest import Mode3BacktestConfig
from data_acess import provider


@dataclass
class Mode3BacktestSample:
    prices: pd.DataFrame
    configurations: list[Mode3BacktestConfig]
    data_report: dict[str, Any]


def build_mode3_configurations(
    tickers: Iterable[str],
    *,
    stock_counts: Iterable[int],
    cutoff_dates: Iterable[Any],
    k_prior_values: Iterable[int],
    k_values: Iterable[int],
    k_target_values: Iterable[int],
    horizons: Iterable[int],
    initial_capital: float = 500.0,
    lambda_risk_values: Iterable[float] = (1.0,),
    kappa_ldp_values: Iterable[float] = (0.5,),
    transaction_cost_bps_values: Iterable[float] = (0.0,),
    B_values: Iterable[float] = (-0.10,),
    max_configurations: int = 5000,
) -> list[Mode3BacktestConfig]:
    """Expand parameter choices into configs over nested ticker portfolios."""
    symbols = _tickers(tickers)
    counts = _integers("stock_counts", stock_counts, minimum=3)
    if any(count > len(symbols) for count in counts):
        raise ValueError(f"Every stock count must be at most the {len(symbols)} supplied tickers.")
    cutoffs = _dates("cutoff_dates", cutoff_dates)
    k_priors = _integers("k_prior_values", k_prior_values, minimum=1)
    ks = _integers("k_values", k_values, minimum=1)
    targets = _integers("k_target_values", k_target_values, minimum=1)
    forward_horizons = _integers("horizons", horizons, minimum=1)
    if any(target > min(counts) for target in targets):
        raise ValueError("Every k_target must be no greater than the smallest requested portfolio size.")
    capital = _finite_number("initial_capital", initial_capital, minimum=0, exclusive_minimum=True)
    lambda_values = _finite_numbers("lambda_risk_values", lambda_risk_values, minimum=0)
    kappa_values = _finite_numbers("kappa_ldp_values", kappa_ldp_values, minimum=0)
    cost_values = _finite_numbers("transaction_cost_bps_values", transaction_cost_bps_values, minimum=0)
    barriers = _finite_numbers("B_values", B_values, minimum=-float("inf"))
    if any(value >= 10_000 for value in cost_values):
        raise ValueError("Every transaction cost must be less than 10,000 basis points.")
    max_configs = _positive_int("max_configurations", max_configurations)
    combination_count = math.prod(
        map(len, (counts, cutoffs, k_priors, ks, targets, forward_horizons, lambda_values, kappa_values, cost_values, barriers))
    )
    if combination_count > max_configs:
        raise ValueError(
            f"This sweep creates {combination_count} configurations; "
            f"the limit is {max_configs}. Reduce the parameter choices or raise max_configurations."
        )

    configs: list[Mode3BacktestConfig] = []
    for (count, cutoff, kp, k, target, horizon, lambda_risk, kappa_ldp, cost_bps, barrier) in product(
        counts, cutoffs, k_priors, ks, targets, forward_horizons, lambda_values, kappa_values, cost_values, barriers
    ):
        configs.append(
            Mode3BacktestConfig(
                cutoff=cutoff,
                k_prior=kp,
                k=k,
                k_target=target,
                horizon=horizon,
                tickers=tuple(symbols[:count]),
                initial_capital=capital,
                lambda_risk=lambda_risk,
                kappa_ldp=kappa_ldp,
                transaction_cost_bps=cost_bps,
                B=barrier,
            )
        )
    if not configs:
        raise ValueError("At least one backtest configuration is required.")
    return configs


def make_mode3_backtest_sample(
    tickers: Iterable[str],
    *,
    stock_counts: Iterable[int],
    cutoff_dates: Iterable[Any],
    k_prior_values: Iterable[int],
    k_values: Iterable[int],
    k_target_values: Iterable[int],
    horizons: Iterable[int],
    initial_capital: float = 500.0,
    lambda_risk_values: Iterable[float] = (1.0,),
    kappa_ldp_values: Iterable[float] = (0.5,),
    transaction_cost_bps_values: Iterable[float] = (0.0,),
    B_values: Iterable[float] = (-0.10,),
    max_configurations: int = 5000,
    interval: str = "1d",
    market_data_loader: Callable[..., pd.DataFrame] | None = None,
) -> Mode3BacktestSample:
    """Fetch one real adjusted-price panel and create a Mode 3 sweep.

    ``cutoff_dates`` must be historical trading dates in the provider result.
    Fetch bounds include calendar buffers for weekends and holidays. Daily and
    weekly observations are supported; intraday sample bounds need a different
    conversion from steps to calendar dates.
    """
    symbols = _tickers(tickers)
    configs = build_mode3_configurations(
        symbols,
        stock_counts=stock_counts,
        cutoff_dates=cutoff_dates,
        k_prior_values=k_prior_values,
        k_values=k_values,
        k_target_values=k_target_values,
        horizons=horizons,
        initial_capital=initial_capital,
        lambda_risk_values=lambda_risk_values,
        kappa_ldp_values=kappa_ldp_values,
        transaction_cost_bps_values=transaction_cost_bps_values,
        B_values=B_values,
        max_configurations=max_configurations,
    )

    if interval not in {"1d", "1wk"}:
        raise ValueError("Sample preparation supports daily ('1d') or weekly ('1wk') data.")

    earliest_cutoff = min(config.cutoff for config in configs)
    latest_cutoff = max(config.cutoff for config in configs)
    max_training_steps = max(config.k_prior + config.k for config in configs)
    max_horizon = max(config.horizon for config in configs)
    days_per_observation = 3 if interval == "1d" else 14
    start_bound = earliest_cutoff - timedelta(days=(days_per_observation * max_training_steps + 14))
    end_bound = latest_cutoff + timedelta(days=(days_per_observation * max_horizon + 14))
    calendar_span = (end_bound - start_bound).days + 1
    # provider._period_days converts required rows to a buffered calendar span;
    # this estimate intentionally over-requests enough daily history for holidays.
    if interval == "1d":
        required_rows = math.ceil(calendar_span * 5 / 7)
    else:
        required_rows = math.ceil(calendar_span / 7)
    required_rows = max(1, required_rows)
    loader = market_data_loader or provider.fetch_stock_data
    fetched = loader(
        tickers=symbols,
        end_date=end_bound.date(),
        interval=interval,
        required_rows=required_rows,
    )
    if not isinstance(fetched, pd.DataFrame) or fetched.empty:
        raise ValueError("The market-data provider returned no usable price panel.")
    fetched = fetched.copy()
    fetched.index = pd.to_datetime(fetched.index)
    if fetched.index.has_duplicates or not fetched.index.is_monotonic_increasing:
        raise ValueError("Fetched price dates must be unique and in chronological order.")
    missing_columns = [symbol for symbol in symbols if symbol not in fetched.columns]
    if missing_columns:
        raise ValueError(f"Provider did not return requested ticker columns: {missing_columns}.")
    prices = fetched.loc[:, symbols].loc[start_bound:end_bound].copy()
    prices = prices.apply(pd.to_numeric, errors="coerce")
    if prices.empty:
        raise ValueError("No prices fall inside the requested training and evaluation date range.")
    bad_tickers = [
        symbol for symbol in symbols
        if not np.isfinite(prices[symbol].to_numpy(dtype=float)).all()
        or (prices[symbol] <= 0).any()
    ]
    if bad_tickers:
        raise ValueError(
            "Incomplete or invalid prices in the requested date range for "
            f"{bad_tickers}; choose a different ticker set or date range."
        )

    report = {
        "provider": "Yahoo Finance via data_acess.provider.fetch_stock_data",
        "price_basis": "auto-adjusted close (yfinance auto_adjust=True)",
        "requested_tickers": symbols,
        "price_start": prices.index[0],
        "price_end": prices.index[-1],
        "row_count": len(prices),
        "interval": interval,
        "required_rows_requested": required_rows,
        "configuration_count": len(configs),
        "stock_counts": sorted({len(config.tickers or ()) for config in configs}),
        "cash_return_assumption": 0.0,
        "transaction_cost_bps": sorted({config.transaction_cost_bps for config in configs}),
        "B_values": sorted({config.B for config in configs}),
        "rebalances": False,
    }
    return Mode3BacktestSample(prices=prices, configurations=configs, data_report=report)


def _tickers(values: Iterable[str]) -> list[str]:
    symbols = [str(value).strip().upper() for value in values]
    if not symbols or any(not symbol for symbol in symbols):
        raise ValueError("Provide at least one non-empty ticker symbol.")
    if len(set(symbols)) != len(symbols):
        raise ValueError("Ticker symbols must be unique.")
    return symbols


def _integers(name: str, values: Iterable[int], *, minimum: int) -> list[int]:
    result = list(values)
    if not result:
        raise ValueError(f"Choose at least one value for {name}.")
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < minimum for value in result):
        raise ValueError(f"Every {name} value must be a whole number of at least {minimum}.")
    return list(dict.fromkeys(int(value) for value in result))


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive whole number.")
    return int(value)


def _dates(name: str, values: Iterable[Any]) -> list[pd.Timestamp]:
    result = [pd.Timestamp(value).normalize() for value in values]
    if not result:
        raise ValueError(f"Choose at least one date for {name}.")
    if any(pd.isna(value) for value in result):
        raise ValueError(f"Every {name} value must be a valid date.")
    if len(set(result)) != len(result):
        raise ValueError(f"Every {name} value must be unique.")
    return sorted(result)


def _finite_numbers(name: str, values: Iterable[Real], *, minimum: float) -> list[float]:
    result = list(values)
    if not result:
        raise ValueError(f"Choose at least one value for {name}.")
    normalized = [_finite_number(name, value, minimum=minimum) for value in result]
    return list(dict.fromkeys(normalized))


def _finite_number(name: str, value: Real, *, minimum: float, exclusive_minimum: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} values must be finite numbers.")
    result = float(value)
    violates_minimum = result <= minimum if exclusive_minimum else result < minimum
    if violates_minimum:
        operator = "greater than" if exclusive_minimum else "at least"
        raise ValueError(f"{name} must be {operator} {minimum}.")
    return result
