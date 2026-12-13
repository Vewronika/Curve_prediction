"""Walk-forward performance checks for Mode 3 with a matched benchmark."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import math
from numbers import Integral, Real
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from application.mode3_backtest import (
    Mode3BacktestConfig,
    Mode3BacktestResult,
    run_mode3_backtest,
)
from data_acess import provider


@dataclass
class WalkForwardSample:
    prices: pd.DataFrame
    configurations: list[Mode3BacktestConfig]
    holdout_start: pd.Timestamp
    data_report: dict[str, Any]


@dataclass
class WalkForwardMetrics:
    periods: int
    daily_observations: int
    total_return: float
    annualized_return: float | None
    annualized_volatility: float | None
    sharpe_ratio: float | None
    maximum_drawdown: float
    average_cash_weight: float | None = None
    average_max_stock_weight: float | None = None
    average_effective_stock_count: float | None = None
    win_rate_vs_equal_weight: float | None = None


@dataclass
class WalkForwardReport:
    results: list[Mode3BacktestResult]
    holdout_start: pd.Timestamp
    purged_cutoffs: list[pd.Timestamp]
    development_mode3_equity: pd.Series | None
    development_equal_weight_equity: pd.Series | None
    holdout_mode3_equity: pd.Series | None
    holdout_equal_weight_equity: pd.Series | None
    development_mode3_metrics: WalkForwardMetrics | None
    development_equal_weight_metrics: WalkForwardMetrics | None
    holdout_mode3_metrics: WalkForwardMetrics | None
    holdout_equal_weight_metrics: WalkForwardMetrics | None
    development_failed_runs: int
    holdout_failed_runs: int


def build_walk_forward_configurations(
    prices: pd.DataFrame,
    *,
    tickers: Iterable[str],
    first_cutoff: Any,
    last_cutoff: Any,
    holdout_start: Any,
    k_prior: int,
    k: int,
    k_target: int,
    horizon: int,
    initial_capital: float = 500.0,
    lambda_risk: float = 1.0,
    kappa_ldp: float = 0.5,
    transaction_cost_bps: float = 5.0,
    B: float = -0.10,
    tickers_by_cutoff: Mapping[Any, Iterable[str]] | None = None,
) -> list[Mode3BacktestConfig]:
    """Create non-overlapping configs, advancing cutoffs by ``horizon`` rows.

    If ``tickers_by_cutoff`` is supplied, it must map every generated cutoff
    date to the point-in-time universe for that date. Otherwise, the same fixed
    ticker list is used throughout.
    """
    index = _validated_index(prices)
    base_tickers = _clean_tickers(tickers)
    kp = _positive_int("k_prior", k_prior)
    active_steps = _positive_int("k", k)
    forward_steps = _positive_int("horizon", horizon)
    target = _positive_int("k_target", k_target)
    capital = _positive_real("initial_capital", initial_capital)
    risk = _nonnegative_real("lambda_risk", lambda_risk)
    kappa = _nonnegative_real("kappa_ldp", kappa_ldp)
    costs = _nonnegative_real("transaction_cost_bps", transaction_cost_bps)
    barrier = _finite_real("B", B)
    if costs >= 10_000:
        raise ValueError("transaction_cost_bps must be less than 10,000.")

    first = pd.Timestamp(first_cutoff).normalize()
    last = pd.Timestamp(last_cutoff).normalize()
    holdout = pd.Timestamp(holdout_start).normalize()
    if first > last:
        raise ValueError("first_cutoff must be on or before last_cutoff.")
    start_pos = int(index.searchsorted(first, side="left"))
    last_pos = int(index.searchsorted(last, side="right")) - 1
    if start_pos >= len(index) or last_pos < start_pos:
        raise ValueError("The requested cutoff range does not overlap the price dates.")
    if start_pos < kp + active_steps:
        raise ValueError("The first cutoff does not have enough prior and active history.")

    point_in_time = None
    if tickers_by_cutoff is not None:
        point_in_time = {_date_key(key): _clean_tickers(value) for key, value in tickers_by_cutoff.items()}

    configs: list[Mode3BacktestConfig] = []
    position = start_pos
    while position <= last_pos and position + forward_steps < len(index):
        cutoff_date = index[position]
        if point_in_time is not None:
            key = cutoff_date.date().isoformat()
            if key not in point_in_time:
                raise ValueError(f"No point-in-time ticker universe was provided for cutoff {key}.")
            selected = point_in_time[key]
        else:
            selected = base_tickers
        if not selected:
            raise ValueError(f"No tickers are configured for cutoff {cutoff_date.date()}.")
        if target > len(selected):
            raise ValueError(
                f"k_target ({target}) exceeds the {len(selected)} stocks at {cutoff_date.date()}."
            )
        configs.append(
            Mode3BacktestConfig(
                cutoff=cutoff_date,
                k_prior=kp,
                k=active_steps,
                k_target=target,
                horizon=forward_steps,
                tickers=tuple(selected),
                initial_capital=capital,
                lambda_risk=risk,
                kappa_ldp=kappa,
                transaction_cost_bps=costs,
                B=barrier,
            )
        )
        position += forward_steps
    if not configs:
        raise ValueError("The requested dates do not leave a full forward horizon for any cutoff.")
    return configs


def make_walk_forward_sample(
    tickers: Iterable[str],
    *,
    first_cutoff: Any,
    last_cutoff: Any,
    holdout_start: Any,
    k_prior: int,
    k: int,
    k_target: int,
    horizon: int,
    initial_capital: float = 500.0,
    lambda_risk: float = 1.0,
    kappa_ldp: float = 0.5,
    transaction_cost_bps: float = 5.0,
    B: float = -0.10,
    tickers_by_cutoff: Mapping[Any, Iterable[str]] | None = None,
    market_data_loader: Callable[..., pd.DataFrame] | None = None,
) -> WalkForwardSample:
    """Fetch one real daily price panel and create a rolling walk-forward set."""
    symbols = _clean_tickers(tickers)
    universe_map = None
    if tickers_by_cutoff is not None:
        universe_map = {
            _date_key(key): _clean_tickers(value) for key, value in tickers_by_cutoff.items()
        }
        symbols = list(dict.fromkeys(symbols + [ticker for values in universe_map.values() for ticker in values]))

    first = pd.Timestamp(first_cutoff).normalize()
    last = pd.Timestamp(last_cutoff).normalize()
    kp = _positive_int("k_prior", k_prior)
    active_steps = _positive_int("k", k)
    forward_steps = _positive_int("horizon", horizon)
    start_bound = first - timedelta(days=3 * (kp + active_steps) + 14)
    end_bound = last + timedelta(days=3 * forward_steps + 14)
    required_rows = max(1, math.ceil(((end_bound - start_bound).days + 1) * 5 / 7))
    loader = market_data_loader or provider.fetch_stock_data
    fetched = loader(
        tickers=symbols,
        end_date=end_bound.date(),
        interval="1d",
        required_rows=required_rows,
    )
    if not isinstance(fetched, pd.DataFrame) or fetched.empty:
        raise ValueError("The market-data provider returned no daily prices.")
    fetched = fetched.copy()
    fetched.index = pd.to_datetime(fetched.index)
    if fetched.index.has_duplicates or not fetched.index.is_monotonic_increasing:
        raise ValueError("Fetched price dates must be unique and chronological.")
    missing_columns = [ticker for ticker in symbols if ticker not in fetched.columns]
    if missing_columns:
        raise ValueError(f"Provider did not return ticker columns: {missing_columns}.")
    prices = fetched.loc[:, symbols].loc[start_bound:end_bound].apply(pd.to_numeric, errors="coerce")
    configs = build_walk_forward_configurations(
        prices,
        tickers=symbols,
        first_cutoff=first,
        last_cutoff=last,
        holdout_start=holdout_start,
        k_prior=kp,
        k=active_steps,
        k_target=k_target,
        horizon=forward_steps,
        initial_capital=initial_capital,
        lambda_risk=lambda_risk,
        kappa_ldp=kappa_ldp,
        transaction_cost_bps=transaction_cost_bps,
        B=B,
        tickers_by_cutoff=universe_map,
    )
    report = {
        "provider": "Yahoo Finance via data_acess.provider.fetch_stock_data",
        "price_basis": "auto-adjusted close (yfinance auto_adjust=True)",
        "requested_tickers": symbols,
        "price_start": prices.index[0],
        "price_end": prices.index[-1],
        "row_count": len(prices),
        "cash_return_assumption": 0.0,
        "transaction_cost_bps_per_side": transaction_cost_bps,
        "cutoff_count": len(configs),
        "universe_mode": "point-in-time by cutoff" if universe_map is not None else "fixed ticker list",
    }
    return WalkForwardSample(
        prices=prices,
        configurations=configs,
        holdout_start=pd.Timestamp(holdout_start).normalize(),
        data_report=report,
    )


def run_walk_forward_backtest(
    prices: pd.DataFrame,
    configurations: Iterable[Mode3BacktestConfig],
    *,
    holdout_start: Any,
    algorithm_runner: Callable[..., dict] | None = None,
    cash_index: pd.Series | None = None,
) -> WalkForwardReport:
    """Run each cutoff chronologically, compound daily values, and score holdout.

    Windows must be contiguous and non-overlapping: the next cutoff is the
    previous run's forward-period end date. Each period liquidates at its end;
    costs are charged on stock purchases and liquidation.
    """
    panel = _validated_index(prices)
    configs = sorted(list(configurations), key=lambda config: pd.Timestamp(config.cutoff))
    if not configs:
        raise ValueError("Provide at least one walk-forward configuration.")
    holdout = pd.Timestamp(holdout_start).normalize()
    positions = [panel.get_loc(pd.Timestamp(config.cutoff)) for config in configs]
    for previous_pos, previous, current_pos in zip(positions, configs, positions[1:]):
        if current_pos != previous_pos + previous.horizon:
            raise ValueError("Walk-forward cutoffs must be contiguous and spaced by the prior horizon.")

    holdout_position = int(panel.searchsorted(holdout, side="left"))
    eligible_configs = []
    purged_cutoffs = []
    for position, config in zip(positions, configs):
        if position < holdout_position and position + config.horizon > holdout_position:
            purged_cutoffs.append(pd.Timestamp(config.cutoff))
        else:
            eligible_configs.append(config)
    results = [
        run_mode3_backtest(prices, config, algorithm_runner=algorithm_runner, cash_index=cash_index)
        for config in eligible_configs
    ]
    development = [r for r in results if pd.Timestamp(r.config.cutoff) < holdout]
    holdout_runs = [r for r in results if pd.Timestamp(r.config.cutoff) >= holdout]
    dev_values = _stitch_phase(development)
    holdout_values = _stitch_phase(holdout_runs)

    return WalkForwardReport(
        results=results,
        holdout_start=holdout,
        purged_cutoffs=purged_cutoffs,
        development_mode3_equity=dev_values[0],
        development_equal_weight_equity=dev_values[1],
        holdout_mode3_equity=holdout_values[0],
        holdout_equal_weight_equity=holdout_values[1],
        development_mode3_metrics=_metrics(dev_values[0], development, mode3=True),
        development_equal_weight_metrics=_metrics(dev_values[1], development, mode3=False),
        holdout_mode3_metrics=_metrics(holdout_values[0], holdout_runs, mode3=True),
        holdout_equal_weight_metrics=_metrics(holdout_values[1], holdout_runs, mode3=False),
        development_failed_runs=sum(not run.succeeded for run in development),
        holdout_failed_runs=sum(not run.succeeded for run in holdout_runs),
    )


def _stitch_phase(results: list[Mode3BacktestResult]) -> tuple[pd.Series | None, pd.Series | None]:
    if not results or any(not result.succeeded for result in results):
        return None, None
    mode3_parts = []
    equal_parts = []
    mode3_capital = results[0].config.initial_capital
    equal_capital = mode3_capital
    for index, result in enumerate(results):
        mode3_curve = result.mode3_equity_curve
        equal_curve = result.equal_weight_equity_curve
        if mode3_curve is None or equal_curve is None:
            return None, None
        start_capital = result.config.initial_capital
        mode3_scaled = mode3_curve * (mode3_capital / start_capital)
        equal_scaled = equal_curve * (equal_capital / start_capital)
        if index:
            mode3_scaled = mode3_scaled.iloc[1:]
            equal_scaled = equal_scaled.iloc[1:]
        mode3_parts.append(mode3_scaled)
        equal_parts.append(equal_scaled)
        mode3_capital = float(mode3_curve.iloc[-1]) * (mode3_capital / start_capital)
        equal_capital = float(equal_curve.iloc[-1]) * (equal_capital / start_capital)
    return pd.concat(mode3_parts), pd.concat(equal_parts)


def _metrics(
    equity: pd.Series | None,
    results: list[Mode3BacktestResult],
    *,
    mode3: bool,
) -> WalkForwardMetrics | None:
    if equity is None or len(equity) < 2 or any(not result.succeeded for result in results):
        return None
    returns = equity.pct_change().dropna()
    if returns.empty:
        return None
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    growth = float(equity.iloc[-1] / equity.iloc[0])
    annualized_return = growth ** (252.0 / len(returns)) - 1.0 if growth > 0 else None
    annualized_volatility = float(returns.std(ddof=1) * math.sqrt(252.0)) if len(returns) > 1 else None
    sharpe = (
        float(returns.mean() / returns.std(ddof=1) * math.sqrt(252.0))
        if len(returns) > 1 and returns.std(ddof=1) > 0
        else None
    )
    drawdown = equity / equity.cummax() - 1.0
    if mode3:
        weights = [result.ticker_weights or {} for result in results]
        max_weights = [max(values.values(), default=0.0) for values in weights]
        effective_counts = []
        for values in weights:
            stock_budget = sum(values.values())
            normalized = [weight / stock_budget for weight in values.values()] if stock_budget > 0 else []
            squared_sum = sum(weight * weight for weight in normalized)
            effective_counts.append(1.0 / squared_sum if squared_sum > 0 else 0.0)
        cash_weights = [result.cash_weight or 0.0 for result in results]
    else:
        max_weights = [1.0 / len(result.config.tickers or ()) for result in results]
        effective_counts = [float(len(result.config.tickers or ())) for result in results]
        cash_weights = [0.0 for _ in results]
    win_rate = (
        sum(result.mode3_return > result.equal_weight_return for result in results) / len(results)
        if mode3 and results
        else None
    )
    return WalkForwardMetrics(
        periods=len(results),
        daily_observations=len(returns),
        total_return=total_return,
        annualized_return=annualized_return,
        annualized_volatility=annualized_volatility,
        sharpe_ratio=sharpe,
        maximum_drawdown=float(drawdown.min()),
        average_cash_weight=float(np.mean(cash_weights)),
        average_max_stock_weight=float(np.mean(max_weights)),
        average_effective_stock_count=float(np.mean(effective_counts)),
        win_rate_vs_equal_weight=win_rate,
    )


def _validated_index(prices: pd.DataFrame) -> pd.DatetimeIndex:
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("Provide a non-empty daily price DataFrame.")
    index = pd.DatetimeIndex(pd.to_datetime(prices.index))
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Price dates must be unique and chronological.")
    return index


def _clean_tickers(values: Iterable[str]) -> list[str]:
    symbols = [str(value).strip().upper() for value in values]
    if not symbols or any(not value for value in symbols) or len(set(symbols)) != len(symbols):
        raise ValueError("Provide a non-empty list of unique ticker symbols.")
    return symbols


def _date_key(value: Any) -> str:
    return pd.Timestamp(value).normalize().date().isoformat()


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive whole number.")
    return int(value)


def _positive_real(name: str, value: Real) -> float:
    result = _number(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return result


def _nonnegative_real(name: str, value: Real) -> float:
    result = _number(name, value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative.")
    return result


def _finite_real(name: str, value: Real) -> float:
    result = _number(name, value)
    return result


def _number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)
