"""What actually happened after a past analysis date.

The algorithm's question is: within the next K steps after the target date,
will at least k of the N assets fall to the barrier B? This module answers that
question with real prices, using the same rule as the history tables and the
ML label (``machine_learning.dataset``):

* each asset's path is its log return measured from the target-date price;
* the per-step drift of the prior window is subtracted, as in the algorithm's
  centred paths;
* an asset "crosses" when that path reaches B at any step within the horizon.

Four states are possible:

``crash``        at least k assets crossed (can be known before the horizon ends);
``no_crash``     the full K steps have passed and fewer than k crossed;
``pending``      only part of the horizon has passed and fewer than k crossed so far;
``not_started``  no price after the target date exists yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from machine_learning.dataset import prior_drift

STATUSES = ("crash", "no_crash", "pending", "not_started")


@dataclass
class Outcome:
    """The observed result of one analysis, ready for the page to show."""

    status: str
    horizon: int                 # K: steps the forecast covers
    steps_observed: int          # steps after the target date with prices for every asset
    k_target: int
    asset_count: int
    barrier_percent: float
    cutoff_date: pd.Timestamp
    crossed: list[str] = field(default_factory=list)          # assets that reached B so far
    first_crossing: dict[str, pd.Timestamp] = field(default_factory=dict)
    paths: pd.DataFrame | None = None   # drift-adjusted log return in percent; first row = target date
    missing_assets: list[str] = field(default_factory=list)  # assets with no price after the target date
    skipped_rows: int = 0               # rows dropped because some asset had no price that day

    @property
    def crash_count(self) -> int:
        return len(self.crossed)

    @property
    def steps_remaining(self) -> int:
        return max(self.horizon - self.steps_observed, 0)

    @property
    def is_final(self) -> bool:
        return self.status in ("crash", "no_crash")

    @property
    def last_observed_date(self) -> pd.Timestamp | None:
        if self.paths is None or len(self.paths) <= 1:
            return None
        return self.paths.index[-1]


def evaluate_outcome(
    prices: pd.DataFrame,
    future_prices: pd.DataFrame | None,
    *,
    k_prior: int,
    k: int,
    k_target: int,
    b_percent: float,
) -> Outcome:
    """Compare the run's forecast event with what the prices did afterwards.

    ``prices`` are the prices the run used; their last row is the target date
    (the last observation on or before it). ``future_prices`` are prices
    downloaded from that date forward; they may include the target-date row
    itself, which is then used as the starting price so that both ends of each
    return come from the same download (adjusted prices can change between
    downloads when dividends are paid). Missing prices are never filled: a row
    is used only when every asset has a price.
    """
    if k < 1 or k_prior < 1:
        raise ValueError("K and K_prior must be at least 1 step.")
    needed = k_prior + k + 1
    if len(prices) < needed:
        raise ValueError(f"The run's prices have {len(prices)} rows; {needed} are needed.")
    assets = list(prices.columns)
    cutoff = prices.index[-1]
    window = prices.iloc[-needed:].to_numpy(dtype=float)
    drift = prior_drift(window[: k_prior + 1])
    barrier = b_percent / 100.0

    base = prices.iloc[-1].to_numpy(dtype=float)
    future = pd.DataFrame(columns=assets, dtype=float)
    missing: list[str] = []
    skipped = 0
    if future_prices is not None and not future_prices.empty:
        frame = future_prices.reindex(columns=assets).apply(pd.to_numeric, errors="coerce")
        frame = frame.sort_index()
        same_day = frame.loc[frame.index == cutoff]
        if len(same_day) and same_day.iloc[-1].notna().all():
            base = same_day.iloc[-1].to_numpy(dtype=float)
        after = frame.loc[frame.index > cutoff]
        missing = [a for a in assets if after[a].isna().all()] if len(after) else []
        usable = [a for a in assets if a not in missing]
        if usable:
            complete = after.loc[(after[usable] > 0).all(axis=1)]  # NaN compares False
        else:
            complete = after.iloc[0:0]
        future = complete.iloc[:k]
        # Rows inside the used span that were dropped for a missing price.
        if len(future):
            skipped = int((after.index <= future.index[-1]).sum() - len(future))
        else:
            skipped = int(len(after))

    usable_mask = np.array([a not in missing for a in assets])
    steps_observed = len(future)
    if steps_observed:
        values = future.to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_returns = np.log(values / base[None, :])
        steps = np.arange(1, steps_observed + 1, dtype=float)[:, None]
        residuals = log_returns - steps * drift[None, :]
        residuals[:, ~usable_mask] = np.nan
        path_values = np.vstack([np.zeros((1, len(assets))), residuals])
        path_values[0, ~usable_mask] = np.nan
        paths = pd.DataFrame(path_values * 100.0, index=[cutoff, *future.index], columns=assets)
        paths.index.name = "Date"
        reached = residuals <= barrier
        crossed = [a for i, a in enumerate(assets) if usable_mask[i] and reached[:, i].any()]
        first = {
            a: future.index[int(np.argmax(reached[:, assets.index(a)]))]
            for a in crossed
        }
    else:
        paths = None
        crossed, first = [], {}

    if len(crossed) >= k_target:
        status = "crash"
    elif steps_observed == 0:
        status = "not_started"
    elif steps_observed >= k:
        status = "no_crash"
    else:
        status = "pending"

    return Outcome(
        status=status,
        horizon=k,
        steps_observed=steps_observed,
        k_target=k_target,
        asset_count=len(assets),
        barrier_percent=float(b_percent),
        cutoff_date=cutoff,
        crossed=crossed,
        first_crossing=first,
        paths=paths,
        missing_assets=missing,
        skipped_rows=skipped,
    )


def check_market_outcome(
    prices: pd.DataFrame,
    *,
    k_prior: int,
    k: int,
    k_target: int,
    b_percent: float,
    interval: str,
    today=None,
    loader=None,
) -> Outcome:
    """Download the prices after the run's target date and evaluate them.

    ``loader`` defaults to ``provider.fetch_prices_after``; tests pass their own.
    When the provider has nothing after the target date yet, the outcome is
    ``not_started`` rather than an error.
    """
    from data_acess import provider

    load = loader or provider.fetch_prices_after
    cutoff = prices.index[-1]
    try:
        future = load(list(prices.columns), cutoff.date(), interval, k, today)
    except provider.NoMarketDataError:
        future = None
    return evaluate_outcome(prices, future, k_prior=k_prior, k=k, k_target=k_target, b_percent=b_percent)


__all__ = ["Outcome", "STATUSES", "check_market_outcome", "evaluate_outcome"]
