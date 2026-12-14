"""Historical dataset: what each model said at each past date, and what happened.

For every historical cutoff date and every run setup (windows, barrier B,
crash count k) one row is produced with:

* the setup itself (k_prior, k_active, horizon, b_percent, k_target, N, q);
* market features computed only from prices up to the cutoff;
* the true outcome: how many assets crossed the barrier during the following
  ``horizon`` observations (``crash_count``) and whether that reached k
  (``crash``);
* the crash probability from algorithm Mode 1 and Mode 2 (fast numpy version)
  and from Mode 1+ / Mode 2+ (``method/algorithm_plus.py``) for the same
  windows and setup.

This table is the base for the backtest page, for training ML models on many
setups, and for training a meta-model on the models' answers.

The crash label is the same event the ML models already use
(``machine_learning.dataset``): an asset crosses when its future cumulative
log return, minus the per-step drift estimated from the prior window, reaches
``B`` at any point within the horizon. This matches Mode 1's event exactly.
Mode 2 scales the barrier by each asset's volatility, so its event is close to
but not identical with this label.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from numbers import Integral
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from machine_learning.dataset import future_barrier_crossings, prior_drift, window_features
from method.algorithm_fast import calibrate_mode1, calibrate_mode2, predict_from_calibration
from method.algorithm_plus import calibrate_mode1_plus, calibrate_mode2_plus, predict_plus

# Each mode: Stages 1-3 (calibration, independent of k). Stage 4 per k is in PREDICTORS.
MODES = {
    "mode1": calibrate_mode1,
    "mode2": calibrate_mode2,
    "mode1plus": calibrate_mode1_plus,
    "mode2plus": calibrate_mode2_plus,
}
PREDICTORS = {"mode1plus": predict_plus, "mode2plus": predict_plus}
LABEL_DRIFTS = ("prior", "zero")
# Sampling intervals the history can be built for, with trading days per step.
# Hourly is not offered: Yahoo keeps only about two years of hourly prices,
# which holds too few crashes to train or test on.
INTERVALS = {"1d": 1, "1wk": 5}


def resample_prices(prices: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Daily prices -> prices at ``interval`` ("1d" unchanged, "1wk" weekly).

    A week's price is its last trading day's close, dated on that real day
    (as a weekly Yahoo bar closes on the week's last trading day).
    """
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {sorted(INTERVALS)}; hourly history is too short to use.")
    if interval == "1d":
        return prices
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must have a date index.")
    weeks = prices.index.to_period("W-FRI")
    return prices.groupby(weeks).tail(1)


@dataclass(frozen=True)
class RunSetup:
    """One algorithm setup: windows in observations, barrier in percent, crash count."""

    k_prior: int
    k_active: int
    horizon: int
    b_percent: float
    k_target: int

    @property
    def setup_id(self) -> str:
        return (
            f"Kp{self.k_prior}_K{self.k_active}_H{self.horizon}"
            f"_B{self.b_percent:g}_k{self.k_target}"
        )


def make_setups(
    n_assets: int,
    *,
    window_triples: Iterable[Sequence[int]],
    b_percents: Iterable[float],
    target_fractions: Iterable[float],
    minimum_k: int = 3,
) -> list[RunSetup]:
    """All combinations of windows, barriers and crash shares for N assets.

    The crash count is ``k = max(minimum_k, ceil(fraction * N))``, as in the
    existing ML training (the app requires k >= 3). Duplicates created by the
    rounding are kept only once.
    """
    if isinstance(n_assets, bool) or not isinstance(n_assets, Integral) or n_assets < minimum_k:
        raise ValueError(f"At least {minimum_k} assets are needed.")
    windows = [tuple(int(v) for v in triple) for triple in window_triples]
    barriers = [float(b) for b in b_percents]
    fractions = [float(f) for f in target_fractions]
    if not windows or not barriers or not fractions:
        raise ValueError("Give at least one window triple, barrier and target fraction.")
    for triple in windows:
        if len(triple) != 3 or min(triple) < 1:
            raise ValueError("Each window triple must be three whole numbers (k_prior, k_active, horizon) >= 1.")
    for b in barriers:
        if not math.isfinite(b) or not -100 < b < 0:
            raise ValueError("Barriers must be percentages between -100 and 0 (exclusive).")
    for f in fractions:
        if not math.isfinite(f) or not 0 < f <= 1:
            raise ValueError("Target fractions must be in (0, 1].")

    setups: list[RunSetup] = []
    seen: set[RunSetup] = set()
    for k_prior, k_active, horizon in windows:
        for b in barriers:
            for f in fractions:
                k_target = min(n_assets, max(minimum_k, math.ceil(f * n_assets)))
                setup = RunSetup(k_prior, k_active, horizon, b, k_target)
                if setup not in seen:
                    seen.add(setup)
                    setups.append(setup)
    return setups


def random_subportfolios(
    columns: Sequence[str], *, size: int, count: int, seed: int = 0
) -> list[list[str]]:
    """``count`` different random asset subsets of ``size`` columns (reproducible)."""
    columns = list(columns)
    if not 3 <= size <= len(columns):
        raise ValueError(f"Portfolio size must be between 3 and {len(columns)}.")
    if count < 1:
        raise ValueError("count must be at least 1.")
    maximum = math.comb(len(columns), size)
    if count > maximum:
        raise ValueError(f"Only {maximum} different portfolios of size {size} exist.")
    rng = np.random.default_rng(seed)
    chosen: list[list[str]] = []
    seen: set[tuple[int, ...]] = set()
    while len(chosen) < count:
        picked = tuple(sorted(rng.choice(len(columns), size=size, replace=False).tolist()))
        if picked not in seen:
            seen.add(picked)
            chosen.append([columns[i] for i in picked])
    return chosen


def build_history_dataset(
    prices: pd.DataFrame,
    setups: Sequence[RunSetup],
    *,
    dataset_name: str = "dataset",
    portfolio_id: str = "all",
    interval: str = "1d",
    stride: int = 5,
    modes: Sequence[str] = ("mode1", "mode2"),
    label_drift: str = "prior",
    start=None,
    end=None,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """One row per (cutoff, setup) with features, true outcome and model probabilities.

    ``stride`` is the spacing between cutoffs in observations. Cutoffs are on
    a fixed grid (every ``stride`` rows of the price table), so different
    setups share the same dates. A cutoff is used only when the setup's prior
    and active windows fit before it and its whole horizon fits after it.
    ``start``/``end`` limit the cutoff dates.

    ``interval`` only labels the rows: pass prices already sampled at that
    interval (see ``resample_prices``). Windows, horizon and stride count
    steps of that interval, as in the app.

    ``label_drift``: ``"prior"`` subtracts the prior-window drift from the
    future path (same as Mode 1 and the existing ML label); ``"zero"`` uses the
    plain future log return.
    """
    matrix = _validate_prices(prices)
    if not setups:
        raise ValueError("Give at least one run setup.")
    n_assets = matrix.shape[1]
    for setup in setups:
        if not 1 <= setup.k_target <= n_assets:
            raise ValueError(f"{setup.setup_id}: k_target must be between 1 and N={n_assets}.")
    if isinstance(stride, bool) or not isinstance(stride, Integral) or stride < 1:
        raise ValueError("stride must be a whole number of at least 1.")
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"Unknown modes {unknown}; choose from {sorted(MODES)}.")
    if label_drift not in LABEL_DRIFTS:
        raise ValueError(f"label_drift must be one of {LABEL_DRIFTS}.")
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {sorted(INTERVALS)}.")
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError("workers must be a whole number of at least 1.")

    dates = prices.index
    longest_history = max(s.k_prior + s.k_active for s in setups)
    shortest_horizon = min(s.horizon for s in setups)
    first = longest_history - longest_history % stride
    if first < longest_history:
        first += stride
    candidates = range(first, len(matrix) - shortest_horizon, stride)
    cutoffs = [
        c for c in candidates
        if (start is None or dates[c] >= pd.Timestamp(start))
        and (end is None or dates[c] <= pd.Timestamp(end))
    ]
    if not cutoffs:
        raise ValueError("No cutoff dates fit the windows, horizon and date limits.")

    job = _Job(
        matrix=matrix,
        setups=[asdict(s) for s in setups],
        modes=list(modes),
        label_drift=label_drift,
    )
    chunks = [cutoffs[i : i + 50] for i in range(0, len(cutoffs), 50)]
    rows: list[dict] = []
    done = 0
    if workers == 1:
        for chunk in chunks:
            rows.extend(job.run(chunk))
            done += len(chunk)
            if progress:
                progress(done, len(cutoffs))
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            for chunk, chunk_rows in zip(chunks, pool.map(job.run, chunks)):
                rows.extend(chunk_rows)
                done += len(chunk)
                if progress:
                    progress(done, len(cutoffs))

    if not rows:
        raise ValueError("No rows were produced: the setups' windows do not fit the price history.")
    frame = pd.DataFrame(rows)
    frame.insert(0, "cutoff", dates[frame.pop("cutoff_row").to_numpy()])
    frame.insert(0, "portfolio_id", portfolio_id)
    frame.insert(0, "step_days", INTERVALS[interval])
    frame.insert(0, "interval", interval)
    frame.insert(0, "dataset", dataset_name)
    frame["tickers"] = "|".join(map(str, prices.columns))
    return frame.sort_values(["cutoff", "setup_id"], kind="stable").reset_index(drop=True)


@dataclass
class _Job:
    """Work for a list of cutoffs. A plain class so worker processes can receive it."""

    matrix: np.ndarray
    setups: list[dict]
    modes: list[str]
    label_drift: str

    def run(self, cutoffs: Sequence[int]) -> list[dict]:
        setups = [RunSetup(**s) for s in self.setups]
        # Calibration does not depend on k, so group setups by (windows, barrier).
        groups: dict[tuple, list[RunSetup]] = {}
        for setup in setups:
            key = (setup.k_prior, setup.k_active, setup.horizon, setup.b_percent)
            groups.setdefault(key, []).append(setup)

        rows: list[dict] = []
        n_rows, n_assets = self.matrix.shape
        for cutoff in cutoffs:
            for (k_prior, k_active, horizon, b_percent), group in groups.items():
                if cutoff - k_active - k_prior < 0 or cutoff + horizon >= n_rows:
                    continue
                prior = self.matrix[cutoff - k_active - k_prior : cutoff - k_active + 1]
                active = self.matrix[cutoff - k_active : cutoff + 1]
                future = self.matrix[cutoff + 1 : cutoff + horizon + 1]
                barrier = b_percent / 100.0

                drift = prior_drift(prior) if self.label_drift == "prior" else np.zeros(n_assets)
                crash_count = int(np.count_nonzero(
                    future_barrier_crossings(future, self.matrix[cutoff], drift, barrier)
                ))
                features = {**window_features(prior, active, barrier), **market_features(active)}

                calibrations: dict[str, object] = {}
                errors: dict[str, str] = {}
                for mode in self.modes:
                    try:
                        calibrations[mode] = MODES[mode](prior.T, active.T, n_assets, k_prior, k_active, barrier)
                    except Exception as exc:  # recorded per row; one bad date must not stop a long build
                        errors[mode] = f"{type(exc).__name__}: {exc}"

                for setup in group:
                    row = {
                        "cutoff_row": cutoff,
                        "setup_id": setup.setup_id,
                        "k_prior": setup.k_prior,
                        "k_active": setup.k_active,
                        "horizon": setup.horizon,
                        "b_percent": setup.b_percent,
                        "k_target": setup.k_target,
                        "N": n_assets,
                        "q": setup.k_target / n_assets,
                        **features,
                        "crash_count": crash_count,
                        "crash": int(crash_count >= setup.k_target),
                    }
                    for mode in self.modes:
                        row.update(_mode_columns(mode, calibrations.get(mode), setup.k_target, errors.get(mode)))
                    rows.append(row)
        return rows


def _mode_columns(mode: str, calibration, k_target: int, error: str | None) -> dict:
    empty = {
        f"{mode}_probability": np.nan,
        f"{mode}_log_probability": np.nan,
        f"{mode}_p_star": np.nan,
        f"{mode}_I_q": np.nan,
        f"{mode}_beta_star": np.nan,
        f"{mode}_error": error or "",
    }
    if calibration is None:
        return empty
    try:
        result = PREDICTORS.get(mode, predict_from_calibration)(calibration, k_target)
    except Exception as exc:
        return {**empty, f"{mode}_error": f"{type(exc).__name__}: {exc}"}
    return {
        f"{mode}_probability": float(result["crash_probability"]),
        f"{mode}_log_probability": float(result["log_crash_probability"]),
        f"{mode}_p_star": float(result["p_star"]),
        f"{mode}_I_q": float(result["I_q"]),
        f"{mode}_beta_star": float(calibration.beta_star),
        f"{mode}_error": "",
    }


def market_features(active: np.ndarray) -> dict[str, float]:
    """Market-level features of the active window (rows = time, columns = assets).

    These describe the market situation for a meta-model: how the equal-weight
    market moved, how volatile it was, and how strongly assets moved together.
    """
    returns = np.diff(np.log(active), axis=0)
    market = returns.mean(axis=1)
    market_path = np.concatenate([[0.0], np.cumsum(market)])
    drawdown = float(np.min(market_path - np.maximum.accumulate(market_path)))
    correlation = _mean_pairwise_correlation(returns)
    return {
        "market_return": float(market_path[-1]),
        "market_volatility": float(np.std(market, ddof=0)),
        "market_drawdown": drawdown,
        "mean_pairwise_correlation": correlation,
        "share_assets_down": float(np.mean(np.log(active[-1] / active[0]) < 0)),
    }


def _mean_pairwise_correlation(returns: np.ndarray) -> float:
    n_assets = returns.shape[1]
    if n_assets < 2 or len(returns) < 2:
        return float("nan")
    centred = returns - returns.mean(axis=0)
    scale = np.sqrt(np.sum(centred ** 2, axis=0))
    valid = scale > 1e-12
    if valid.sum() < 2:
        return float("nan")
    normalised = centred[:, valid] / scale[valid]
    corr = normalised.T @ normalised
    upper = np.triu_indices(corr.shape[0], k=1)
    return float(np.mean(corr[upper]))


def _validate_prices(prices: pd.DataFrame) -> np.ndarray:
    if not isinstance(prices, pd.DataFrame) or prices.empty or prices.shape[1] < 3:
        raise ValueError("prices must be a DataFrame with at least 3 asset columns.")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must have a date index.")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("Price dates must be unique and in chronological order.")
    if not prices.columns.is_unique:
        raise ValueError("Asset columns must be unique.")
    values = prices.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Prices must be finite, positive and complete (no gaps are filled).")
    return values


def model_probability_columns(frame: pd.DataFrame) -> list[str]:
    """Names of the model-probability columns present in a history table."""
    return [c for c in frame.columns if c.endswith("_probability") and not c.endswith("_log_probability")]


def describe_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-setup summary: rows, crash rate, and mean model probability."""
    probability_columns = model_probability_columns(frame)
    aggregations = {"rows": ("crash", "size"), "crashes": ("crash", "sum"), "crash_rate": ("crash", "mean")}
    for column in probability_columns:
        aggregations[f"mean_{column}"] = (column, "mean")
    keys = [c for c in ("dataset", "interval", "N", "setup_id") if c in frame.columns]
    return frame.groupby(keys).agg(**aggregations)


__all__ = [
    "INTERVALS",
    "LABEL_DRIFTS",
    "MODES",
    "RunSetup",
    "build_history_dataset",
    "describe_history",
    "make_setups",
    "market_features",
    "model_probability_columns",
    "random_subportfolios",
    "resample_prices",
]
