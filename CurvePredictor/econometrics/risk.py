"""GARCH, DCC correlation, and historical tail-risk diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class EconometricRiskResult:
    """Forecasts and diagnostics produced from one aligned price panel."""

    asset_volatility: pd.DataFrame
    conditional_correlation: pd.DataFrame
    dcc_alpha: float
    dcc_beta: float
    mean_pairwise_correlation: float
    p90_pairwise_correlation: float
    portfolio_var_95: float
    portfolio_es_95: float
    portfolio_var_99: float
    portfolio_es_99: float
    observations: int


def analyze_econometric_risk(
    prices: pd.DataFrame,
    *,
    horizon: int,
    progress_callback: Callable[[float, str], None] | None = None,
) -> EconometricRiskResult:
    """Fit per-asset GARCH(1,1), DCC(1,1), and horizon historical VaR/ES.

    Returns are expressed in percent during GARCH fitting to improve optimizer
    scaling. Tail-risk metrics are decimal simple returns/losses. The function
    requires at least 252 complete observations and more observations than
    assets for a stable DCC correlation estimate.
    """
    matrix = _validate_prices(prices, horizon)
    if len(matrix) < 252:
        raise ValueError(
            f"At least 252 complete daily price observations are required; "
            f"only {len(matrix)} are available."
        )
    if len(matrix) <= matrix.shape[1] + 10:
        raise ValueError(
            "DCC-GARCH needs more complete observations than assets. "
            f"Received {len(matrix)} observations for {matrix.shape[1]} assets."
        )

    try:
        from arch import arch_model
    except (ImportError, TypeError) as exc:
        raise ImportError(
            "GARCH analysis could not load a compatible 'arch' package. "
            "Install or upgrade it in the app environment with: "
            "python -m pip install --upgrade 'arch>=9.0,<10'"
        ) from exc

    log_returns_pct = np.log(matrix).diff().dropna() * 100.0
    horizon_volatility: dict[str, float] = {}
    last_daily_volatility: dict[str, float] = {}
    standardized_residuals: dict[str, pd.Series] = {}
    failures: list[str] = []

    if progress_callback:
        progress_callback(0.0, f"Fitting GARCH for {matrix.shape[1]} assets")
    for asset_index, ticker in enumerate(matrix.columns):
        series = log_returns_pct[ticker]
        if float(series.std()) <= 1e-12:
            failures.append(f"{ticker} has near-constant returns")
            continue
        try:
            fitted = arch_model(
                series,
                mean="Constant",
                vol="GARCH",
                p=1,
                q=1,
                dist="t",
                rescale=False,
            ).fit(disp="off", show_warning=False)
            if fitted.convergence_flag != 0:
                failures.append(f"{ticker} GARCH optimizer did not converge")
                continue
            forecast_variance = fitted.forecast(
                horizon=horizon,
                method="analytic",
                reindex=False,
            ).variance.iloc[-1].to_numpy(dtype=float)
            horizon_volatility[ticker] = float(np.sqrt(forecast_variance.sum()) / 100.0)
            last_daily_volatility[ticker] = float(fitted.conditional_volatility.iloc[-1] / 100.0)
            standardized_residuals[ticker] = fitted.std_resid
        except Exception as exc:
            failures.append(f"{ticker}: {exc}")
        if progress_callback:
            fraction = 0.68 * (asset_index + 1) / matrix.shape[1]
            progress_callback(
                fraction,
                f"Fitted GARCH for {asset_index + 1}/{matrix.shape[1]} assets",
            )

    if failures:
        sample = "; ".join(failures[:5])
        remaining = len(failures) - min(5, len(failures))
        suffix = f" (and {remaining} more)" if remaining else ""
        raise ValueError(f"GARCH fitting failed for {len(failures)} assets: {sample}{suffix}")

    residual_frame = pd.DataFrame(standardized_residuals).dropna(how="any")
    residual_values = residual_frame.to_numpy(dtype=float)
    residual_std = residual_values.std(axis=0, ddof=1)
    if not np.isfinite(residual_values).all() or np.any(residual_std <= 1e-12):
        raise ValueError("Standardized residuals are invalid for DCC estimation.")
    residual_values = (residual_values - residual_values.mean(axis=0)) / residual_std

    if progress_callback:
        progress_callback(0.70, "Estimating DCC dynamic correlations")
    alpha, beta, current_correlation = _fit_dcc(
        residual_values,
        progress_callback=progress_callback,
    )
    if progress_callback:
        progress_callback(1.0, "Calculating historical portfolio tail risk")
    upper_triangle = current_correlation[np.triu_indices_from(current_correlation, k=1)]
    asset_volatility = pd.DataFrame(
        {
            "current_daily_volatility": pd.Series(last_daily_volatility),
            "forecast_horizon_volatility": pd.Series(horizon_volatility),
        }
    ).sort_values("forecast_horizon_volatility", ascending=False)
    portfolio_var_95, portfolio_es_95, portfolio_var_99, portfolio_es_99 = (
        _historical_portfolio_tail_risk(matrix, horizon)
    )

    return EconometricRiskResult(
        asset_volatility=asset_volatility,
        conditional_correlation=pd.DataFrame(
            current_correlation,
            index=matrix.columns,
            columns=matrix.columns,
        ),
        dcc_alpha=alpha,
        dcc_beta=beta,
        mean_pairwise_correlation=float(np.mean(upper_triangle)),
        p90_pairwise_correlation=float(np.quantile(upper_triangle, 0.90)),
        portfolio_var_95=portfolio_var_95,
        portfolio_es_95=portfolio_es_95,
        portfolio_var_99=portfolio_var_99,
        portfolio_es_99=portfolio_es_99,
        observations=len(matrix),
    )


def _fit_dcc(
    residuals: np.ndarray,
    *,
    progress_callback: Callable[[float, str], None] | None = None,
) -> tuple[float, float, np.ndarray]:
    """Estimate DCC(1,1) parameters and return its latest correlation matrix."""
    from scipy.optimize import minimize
    from scipy.linalg import solve

    observations, n_assets = residuals.shape
    if observations <= n_assets + 10:
        raise ValueError("Too few standardized residuals for DCC estimation.")

    q_bar = np.corrcoef(residuals, rowvar=False)
    # Small diagonal shrinkage improves conditioning with many assets.
    q_bar = 0.98 * q_bar + 0.02 * np.eye(n_assets)
    diagonal_scale = np.sqrt(np.maximum(np.diag(q_bar), 1e-12))
    q_bar = q_bar / np.outer(diagonal_scale, diagonal_scale)

    def objective(parameters: np.ndarray) -> float:
        nonlocal objective_evaluations
        objective_evaluations += 1
        if progress_callback and objective_evaluations % 5 == 0:
            fraction = min(0.98, 0.70 + objective_evaluations / 800.0)
            progress_callback(
                fraction,
                f"Estimating DCC parameters (evaluation {objective_evaluations})",
            )
        alpha, beta = float(parameters[0]), float(parameters[1])
        if alpha <= 0 or beta <= 0 or alpha + beta >= 0.999:
            return 1e12
        q = q_bar.copy()
        total = 0.0
        for t in range(1, observations):
            previous = residuals[t - 1]
            q = (1.0 - alpha - beta) * q_bar + alpha * np.outer(previous, previous) + beta * q
            scale = np.sqrt(np.maximum(np.diag(q), 1e-12))
            correlation = q / np.outer(scale, scale)
            correlation = (correlation + correlation.T) / 2.0
            sign, log_determinant = np.linalg.slogdet(correlation)
            if sign <= 0 or not np.isfinite(log_determinant):
                return 1e12
            try:
                solved = solve(
                    correlation,
                    residuals[t],
                    assume_a="pos",
                    check_finite=False,
                )
            except np.linalg.LinAlgError:
                return 1e12
            total += log_determinant + float(residuals[t] @ solved)
        return total / (observations - 1)

    objective_evaluations = 0
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        result = minimize(
            objective,
            x0=np.array([0.03, 0.90]),
            method="SLSQP",
            bounds=((1e-6, 0.998), (1e-6, 0.998)),
            constraints=(
                {"type": "ineq", "fun": lambda values: 0.999 - values[0] - values[1]},
            ),
            options={"maxiter": 100, "ftol": 1e-7},
        )
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"DCC parameter estimation did not converge: {result.message}")

    alpha, beta = map(float, result.x)
    q = q_bar.copy()
    for t in range(1, observations):
        previous = residuals[t - 1]
        q = (1.0 - alpha - beta) * q_bar + alpha * np.outer(previous, previous) + beta * q
    scale = np.sqrt(np.maximum(np.diag(q), 1e-12))
    correlation = q / np.outer(scale, scale)
    correlation = np.clip((correlation + correlation.T) / 2.0, -1.0, 1.0)
    np.fill_diagonal(correlation, 1.0)
    return alpha, beta, correlation


def _historical_portfolio_tail_risk(
    prices: pd.DataFrame, horizon: int
) -> tuple[float, float, float, float]:
    """Compute rolling equal-weight portfolio loss VaR and Expected Shortfall."""
    daily_returns = prices.pct_change().dropna(how="any").mean(axis=1)
    horizon_returns = (1.0 + daily_returns).rolling(horizon).apply(np.prod, raw=True) - 1.0
    losses = -horizon_returns.dropna()
    if losses.empty:
        raise ValueError("Not enough historical portfolio returns for the selected horizon.")

    def var_es(level: float) -> tuple[float, float]:
        var = float(losses.quantile(level))
        tail = losses.loc[losses >= var]
        return var, float(tail.mean())

    var_95, es_95 = var_es(0.95)
    var_99, es_99 = var_es(0.99)
    return var_95, es_95, var_99, es_99


def _validate_prices(prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame) or prices.empty or prices.shape[1] < 2:
        raise ValueError("Prices must be a non-empty table with at least two assets.")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive whole number.")
    matrix = prices.astype(float).sort_index().dropna(axis=0, how="any")
    if not np.isfinite(matrix.to_numpy()).all() or (matrix <= 0).any().any():
        raise ValueError("Prices must be finite, positive, and complete.")
    if not matrix.columns.is_unique:
        raise ValueError("Asset names must be unique for econometric analysis.")
    return matrix
