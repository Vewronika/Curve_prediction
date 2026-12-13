"""Historical forward evaluation for Mode 3 allocations.

Prices passed to this module must be adjusted closing prices on a common date
index. The allocation is calculated using observations through each cutoff;
performance is measured on the following observations with fixed weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from data_acess.math_adapter import df_to_math_inputs
from method.algorithm import run_algorithm_mode3


@dataclass(frozen=True)
class Mode3BacktestConfig:
    cutoff: Any
    k_prior: int
    k: int
    k_target: int
    horizon: int
    tickers: tuple[str, ...] | None = None
    initial_capital: float = 500.0
    lambda_risk: float = 1.0
    kappa_ldp: float = 0.5
    transaction_cost_bps: float = 0.0
    B: float = -0.10


@dataclass
class Mode3BacktestResult:
    config: Mode3BacktestConfig
    succeeded: bool
    ticker_weights: dict[str, float] | None = None
    cash_weight: float | None = None
    mode3_terminal_value: float | None = None
    equal_weight_terminal_value: float | None = None
    mode3_return: float | None = None
    equal_weight_return: float | None = None
    training_start: Any = None
    prior_active_boundary: Any = None
    cutoff_date: Any = None
    evaluation_start: Any = None
    evaluation_end: Any = None
    mode3_equity_curve: pd.Series | None = None
    equal_weight_equity_curve: pd.Series | None = None
    mode3_transaction_cost: float | None = None
    equal_weight_transaction_cost: float | None = None
    error_type: str | None = None
    error_message: str | None = None
    # Optional per-cutoff model diagnostics (scalars only).  Filled from the runner's
    # output["diagnostics"] on success, or from the exception's .reason/.diagnostics
    # on failure (e.g. CalibrationInfeasible of Mode 3 v2).  None for runners that
    # provide nothing.
    failure_reason: str | None = None
    diagnostics: dict[str, Any] | None = None
    # Return of cash over the holding period (0.0 when cash earns nothing).
    cash_return: float | None = None


def run_mode3_backtest(
    prices: pd.DataFrame,
    config: Mode3BacktestConfig,
    *,
    algorithm_runner: Callable[..., dict] | None = None,
    cash_index: pd.Series | None = None,
) -> Mode3BacktestResult:
    """Build one allocation at ``cutoff`` and evaluate it over the next rows.

    ``horizon`` counts observations strictly after the cutoff. The cutoff close
    is the common starting valuation. Cash earns zero unless ``cash_index`` (value of
    1 unit of cash per date, see application/cash_rates.py) is given; then the cash
    part grows like it.  There are no taxes or rebalancing.
    """
    try:
        return _run_one(prices, config, algorithm_runner or run_algorithm_mode3, cash_index)
    except Exception as exc:
        reason = getattr(exc, "reason", None)
        return Mode3BacktestResult(
            config=config,
            succeeded=False,
            error_type=type(exc).__name__,
            error_message=str(exc),
            failure_reason=reason if isinstance(reason, str) else None,
            diagnostics=_scalar_diagnostics(getattr(exc, "diagnostics", None)),
        )


def run_mode3_backtests(
    prices: pd.DataFrame,
    configurations: Iterable[Mode3BacktestConfig],
    *,
    algorithm_runner: Callable[..., dict] | None = None,
    cash_index: pd.Series | None = None,
) -> list[Mode3BacktestResult]:
    """Evaluate every configuration independently, retaining failures."""
    return [
        run_mode3_backtest(prices, config, algorithm_runner=algorithm_runner, cash_index=cash_index)
        for config in configurations
    ]


def _run_one(prices: pd.DataFrame, config: Mode3BacktestConfig, runner: Callable[..., dict],
             cash_index: pd.Series | None = None) -> Mode3BacktestResult:
    kp = _positive_int("k_prior", config.k_prior)
    k = _positive_int("k", config.k)
    horizon = _positive_int("horizon", config.horizon)
    capital = _positive_number("initial_capital", config.initial_capital)
    lambda_risk = _nonnegative_number("lambda_risk", config.lambda_risk)
    kappa_ldp = _nonnegative_number("kappa_ldp", config.kappa_ldp)
    cost_bps = _nonnegative_number("transaction_cost_bps", config.transaction_cost_bps)
    barrier = _number("B", config.B)
    if cost_bps >= 10_000:
        raise ValueError("transaction_cost_bps must be less than 10,000.")

    if not isinstance(prices, pd.DataFrame) or prices.empty or prices.shape[1] == 0:
        raise ValueError("Provide a non-empty price DataFrame with ticker columns.")
    if not prices.columns.is_unique:
        raise ValueError("Price columns must contain unique ticker names.")
    panel = prices.copy()
    panel.index = pd.to_datetime(panel.index)
    if panel.index.has_duplicates or not panel.index.is_monotonic_increasing:
        raise ValueError("Price dates must be unique and in chronological order.")
    if config.tickers is not None:
        tickers = list(config.tickers)
        if not tickers or len(set(tickers)) != len(tickers):
            raise ValueError("Select one or more unique tickers.")
        missing = [ticker for ticker in tickers if ticker not in panel.columns]
        if missing:
            raise ValueError(f"Missing requested ticker columns: {missing}.")
        panel = panel.loc[:, tickers]
    else:
        tickers = list(panel.columns)

    n = len(tickers)
    if n < 3:
        raise ValueError("Mode 3 requires at least 3 stocks.")
    k_target = _positive_int("k_target", config.k_target)
    if k_target > n:
        raise ValueError(f"k_target ({k_target}) cannot exceed the stock count ({n}).")

    panel = panel.apply(pd.to_numeric, errors="coerce")

    cutoff = pd.Timestamp(config.cutoff)
    if cutoff not in panel.index:
        raise ValueError(f"Cutoff date {cutoff.date()} is not present in the price index.")
    cutoff_position = panel.index.get_loc(cutoff)
    if not isinstance(cutoff_position, Integral):
        raise ValueError("Cutoff date must identify exactly one price row.")
    first = cutoff_position - (kp + k)
    last_eval = cutoff_position + horizon
    if first < 0:
        raise ValueError(f"Need {kp + k + 1} observations through the cutoff for the model windows.")
    if last_eval >= len(panel):
        have = len(panel) - cutoff_position - 1
        raise ValueError(f"Need {horizon} future observations after cutoff; only {have} are available.")

    required_panel = panel.iloc[first : last_eval + 1]
    required_values = required_panel.to_numpy(dtype=float)
    if not np.isfinite(required_values).all() or (required_panel <= 0).any().any():
        raise ValueError(
            "Prices in the training and evaluation windows must be finite and positive; "
            "missing values are not filled."
        )

    model_panel = panel.iloc[first : cutoff_position + 1]
    if len(model_panel) != kp + k + 1:
        raise ValueError("Could not construct exact prior and active windows.")
    prior_inputs, active_inputs, asset_count = df_to_math_inputs(model_panel, kp, k)
    if asset_count != n:
        raise ValueError("Ticker order or asset count changed during math input conversion.")

    output = runner(
        prior_inputs,
        active_inputs,
        n,
        kp,
        k,
        k_target,
        lambda_risk=lambda_risk,
        kappa_ldp=kappa_ldp,
        B=barrier,
    )
    weights = np.asarray(output["pi_star"], dtype=float)
    cash = float(output["pi_cash"])
    if weights.shape != (n,) or not np.isfinite(weights).all() or not np.isfinite(cash):
        raise ValueError("Mode 3 must return one finite stock weight per ticker and a finite cash weight.")
    if (weights < -1e-8).any() or cash < -1e-8:
        raise ValueError("Mode 3 returned a negative allocation weight.")
    if not np.isclose(weights.sum() + cash, 1.0, atol=1e-6):
        raise ValueError("Mode 3 stock and cash weights must sum to 1.")

    evaluation_prices = panel.iloc[cutoff_position : last_eval + 1].to_numpy(dtype=float)
    relative_prices = evaluation_prices / evaluation_prices[0]
    dates = panel.index[cutoff_position : last_eval + 1]
    if cash_index is None:
        cash_growth = np.ones(len(dates))
    else:
        cash_values = pd.to_numeric(cash_index, errors="coerce").reindex(pd.DatetimeIndex(dates))
        if cash_values.isna().any() or (cash_values <= 0).any():
            raise ValueError("The cash index must have a positive value on every date of the holding period.")
        cash_growth = cash_values.to_numpy(dtype=float) / float(cash_values.iloc[0])
    cost_rate = cost_bps / 10_000.0
    equal_weights = np.full(n, 1.0 / n)
    mode3_curve, mode3_cost = _portfolio_equity_curve(
        relative_prices, dates, weights, cash, capital, cost_rate, cash_growth
    )
    equal_curve, equal_cost = _portfolio_equity_curve(
        relative_prices, dates, equal_weights, 0.0, capital, cost_rate
    )
    mode3_terminal = float(mode3_curve.iloc[-1])
    equal_terminal = float(equal_curve.iloc[-1])
    prior_active_boundary = panel.index[cutoff_position - k]
    return Mode3BacktestResult(
        config=config,
        succeeded=True,
        ticker_weights=dict(zip(tickers, weights.tolist())),
        cash_weight=cash,
        mode3_terminal_value=mode3_terminal,
        equal_weight_terminal_value=equal_terminal,
        mode3_return=mode3_terminal / capital - 1.0,
        equal_weight_return=equal_terminal / capital - 1.0,
        training_start=panel.index[first],
        prior_active_boundary=prior_active_boundary,
        cutoff_date=cutoff,
        evaluation_start=panel.index[cutoff_position + 1],
        evaluation_end=panel.index[last_eval],
        mode3_equity_curve=mode3_curve,
        equal_weight_equity_curve=equal_curve,
        mode3_transaction_cost=mode3_cost,
        equal_weight_transaction_cost=equal_cost,
        diagnostics=_scalar_diagnostics(output.get("diagnostics")),
        cash_return=float(cash_growth[-1] - 1.0),
    )


def _scalar_diagnostics(values: Any) -> dict[str, Any] | None:
    """Keep only plain scalar entries (numbers, booleans, strings, None) of a diagnostics dict."""
    if not isinstance(values, dict):
        return None
    kept = {}
    for key, value in values.items():
        if isinstance(value, (np.generic,)):
            value = value.item()
        if value is None or isinstance(value, (bool, int, float, str)):
            kept[str(key)] = value
    return kept


def _portfolio_equity_curve(
    relative_prices: np.ndarray,
    dates: pd.Index,
    stock_weights: np.ndarray,
    cash_weight: float,
    initial_capital: float,
    cost_rate: float,
    cash_growth: np.ndarray | None = None,
) -> tuple[pd.Series, float]:
    """Value a fixed allocation, charging costs on entry and final liquidation.

    ``cash_growth`` is the value of 1 unit of cash on each date relative to the cutoff
    (all ones = no interest, the default)."""
    invested = float(stock_weights.sum())
    entry_cost = initial_capital * cost_rate * invested
    capital_after_entry = initial_capital - entry_cost
    stock_growth = relative_prices @ stock_weights
    growth = np.ones(len(dates)) if cash_growth is None else np.asarray(cash_growth, dtype=float)
    values = capital_after_entry * (stock_growth + cash_weight * growth)
    # The cutoff point is pre-trade capital; the entry fee appears in the first
    # forward-day value. Cash earns the cash_growth return and incurs no trading cost.
    values[0] = initial_capital
    exit_cost = capital_after_entry * cost_rate * float(stock_growth[-1])
    values[-1] -= exit_cost
    return pd.Series(values, index=dates, dtype=float), entry_cost + exit_cost


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive whole number.")
    return int(value)


def _positive_number(name: str, value: Any) -> float:
    result = _number(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return result


def _nonnegative_number(name: str, value: Any) -> float:
    result = _number(name, value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative.")
    return result


def _number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)
