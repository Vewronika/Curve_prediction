"""Backtest: how well did the crash probability predict real outcomes?

Two sources give the same kind of table, one row per past date (``cutoff``)
with the model probabilities and the real outcome (``crash`` = at least k
assets reached the barrier B within the K steps after that date):

* research history tables in ``artifacts/history`` (built by
  ``build_history_dataset.py`` from Ken French data, so no survivorship bias);
* a live run on the user's own portfolio, built here with the same builder and
  the same crash rule, from Yahoo prices (today's index members, so it has
  survivorship bias).

Everything below works on plain arrays/frames so it can be tested without
Streamlit or the network.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from machine_learning.history_dataset import RunSetup, build_history_dataset
from machine_learning.stacking import BASE_MODELS, LABELS as STACK_LABELS, META, predict_frame

HISTORY_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "history"

MODEL_LABELS = dict(STACK_LABELS)
ML_KEYS = [*BASE_MODELS, META]

# Columns the page needs; everything else in a history table is ML features.
_BASE_COLUMNS = [
    "dataset", "interval", "step_days", "portfolio_id", "cutoff", "setup_id",
    "k_prior", "k_active", "horizon", "b_percent", "k_target", "N", "q",
    "crash_count", "crash",
]


def model_label(mode: str) -> str:
    return MODEL_LABELS.get(mode, mode)


# ---------------------------------------------------------------- scoring

@dataclass
class Scores:
    """Headline numbers for one model on one set of dates."""

    dates: int
    crashes: int
    crash_rate: float          # how often the event really happened
    mean_forecast: float       # the model's average probability
    brier: float               # mean squared error of the probability (lower is better)
    brier_climatology: float   # the same for always forecasting the crash rate
    skill: float               # 1 - brier / brier_climatology; > 0 beats "always say the average"
    auc: float | None          # chance a crash date got a higher forecast than a calm date


def score_forecasts(probabilities: Sequence[float], outcomes: Sequence[int]) -> Scores:
    """Brier score, skill against the average rate, and AUC.

    The comparison forecast ("climatology") is the crash rate of these same
    dates. It is known only afterwards, so it is a slightly generous yardstick.
    """
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError("Probabilities and outcomes must be two lists of the same length.")
    keep = np.isfinite(p)
    p, y = np.clip(p[keep], 0.0, 1.0), y[keep]
    if len(p) == 0:
        raise ValueError("No dates with a model probability to score.")
    rate = float(y.mean())
    brier = float(np.mean((p - y) ** 2))
    brier_clim = float(np.mean((rate - y) ** 2))
    skill = 1.0 - brier / brier_clim if brier_clim > 0 else float("nan")
    return Scores(
        dates=len(p),
        crashes=int(y.sum()),
        crash_rate=rate,
        mean_forecast=float(p.mean()),
        brier=brier,
        brier_climatology=brier_clim,
        skill=skill,
        auc=area_under_curve(p, y),
    )


def area_under_curve(scores: Sequence[float], outcomes: Sequence[int]) -> float | None:
    """ROC AUC by ranks (ties count half). None when only one outcome occurs."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(outcomes).astype(bool)
    positives, negatives = int(y.sum()), int((~y).sum())
    if positives == 0 or negatives == 0:
        return None
    ranks = rankdata(s)
    return float((ranks[y].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def calibration_table(probabilities: Sequence[float], outcomes: Sequence[int], bins: int = 8) -> pd.DataFrame:
    """Group dates by forecast size and compare forecast with what happened.

    Groups hold roughly equal numbers of dates (many forecasts are tiny, so
    equal-width groups would leave most of them empty). Columns:
    ``mean_forecast``, ``observed_rate``, ``dates``.
    """
    frame = pd.DataFrame({"p": np.asarray(probabilities, float), "y": np.asarray(outcomes, float)})
    frame = frame[np.isfinite(frame["p"])]
    if frame.empty:
        return pd.DataFrame(columns=["mean_forecast", "observed_rate", "dates"])
    ranks = frame["p"].rank(method="first")
    groups = pd.qcut(ranks, q=min(bins, len(frame)), labels=False)
    table = frame.groupby(groups).agg(
        mean_forecast=("p", "mean"), observed_rate=("y", "mean"), dates=("y", "size")
    )
    return table.reset_index(drop=True)


def top_risk_dates(rows: pd.DataFrame, column: str, count: int = 10) -> pd.DataFrame:
    """The dates with the highest forecast and what happened on each."""
    table = rows.nlargest(count, column)[["cutoff", column, "crash_count", "k_target", "crash"]]
    return table.reset_index(drop=True)


# ---------------------------------------------------------------- research tables

def list_history_tables(directory: Path = HISTORY_DIR) -> list[dict]:
    """History tables that have their metadata file, newest first."""
    tables = []
    for path in sorted(Path(directory).glob("*.csv")):
        meta_path = path.with_suffix(".json")
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        tables.append({"path": path, "name": path.stem, "meta": meta, "label": describe_table(path.stem, meta)})
    tables.sort(key=lambda t: t["meta"].get("created", ""), reverse=True)
    return tables


def describe_table(name: str, meta: dict) -> str:
    dataset = meta.get("dataset", name)
    intervals = meta.get("intervals") or ["1d"]
    first = str(meta.get("price_first_date", ""))[:4]
    last = str(meta.get("price_last_date", ""))[:4]
    rows = meta.get("rows")
    span = f"{first}–{last}" if first and last else ""
    size = f"{rows:,} rows" if isinstance(rows, int) else ""
    every = {"1d": "daily", "1wk": "weekly"}
    parts = [dataset, "/".join(every.get(i, i) for i in intervals), span, size]
    return f"{name}  ({', '.join(p for p in parts if p)})"


def load_history_table(path: Path | str) -> pd.DataFrame:
    """Read the columns the backtest needs (the ML feature columns are skipped)."""
    header = pd.read_csv(path, nrows=0).columns
    wanted = [c for c in header if c in _BASE_COLUMNS or c.endswith("_probability") or c.endswith("_error")]
    wanted = [c for c in wanted if not c.endswith("_log_probability")]
    frame = pd.read_csv(path, usecols=wanted, parse_dates=["cutoff"])
    if "interval" not in frame:  # tables built before weekly data existed
        frame.insert(1, "interval", "1d")
    if "portfolio_id" not in frame:
        frame.insert(2, "portfolio_id", "all")
    return frame


def probability_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.endswith("_probability") and not c.endswith("_log_probability")]


def mode_of(column: str) -> str:
    return column[: -len("_probability")]


def setup_rows(
    frame: pd.DataFrame,
    *,
    interval: str,
    portfolio_id: str,
    k_prior: int,
    k_active: int,
    b_percent: float,
    k_target: int,
) -> pd.DataFrame:
    """Rows of one setup, oldest date first."""
    mask = (
        (frame["interval"] == interval)
        & (frame["portfolio_id"] == portfolio_id)
        & (frame["k_prior"] == k_prior)
        & (frame["k_active"] == k_active)
        & np.isclose(frame["b_percent"], b_percent)
        & (frame["k_target"] == k_target)
    )
    return frame.loc[mask].sort_values("cutoff").reset_index(drop=True)


# ---------------------------------------------------------------- live portfolio

def rows_needed(interval: str, start, end, k_prior: int, k: int) -> int:
    """Price observations to download so that cutoffs from ``start`` to ``end`` fit."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end <= start:
        raise ValueError("The end date must be after the start date.")
    business_days = len(pd.bdate_range(start, end))
    steps = {"1d": business_days, "1wk": business_days // 5 + 1, "1h": business_days * 7}
    if interval not in steps:
        raise ValueError(f"Unsupported interval: {interval}")
    return steps[interval] + k_prior + k + 1


def estimated_dates(interval: str, start, end, stride: int) -> int:
    return max(rows_needed(interval, start, end, 1, 1) - 3, 0) // stride


def run_live_backtest(
    prices: pd.DataFrame,
    *,
    k_prior: int,
    k: int,
    k_target: int,
    b_percent: float,
    interval: str,
    modes: Iterable[str] = ("mode1",),
    stride: int = 5,
    start=None,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """The backtest table for the user's own prices.

    Uses the history builder with a single setup (horizon = K, as in the app),
    so the crash rule and model calls are exactly those of the research tables.
    Only dates whose K following steps are all in ``prices`` get a row.
    """
    setup = RunSetup(int(k_prior), int(k), int(k), float(b_percent), int(k_target))
    if start is not None:
        start = pd.Timestamp(start)
        tz = getattr(prices.index, "tz", None)
        if tz is not None and start.tzinfo is None:  # hourly prices carry a time zone
            start = start.tz_localize(tz)
    # The builder only labels the interval; hourly prices are handled the same way.
    frame = build_history_dataset(
        prices,
        [setup],
        dataset_name="your portfolio",
        interval="1d",
        stride=int(stride),
        modes=list(modes),
        start=start,
        progress=progress,
    )
    frame["interval"] = interval
    frame["step_days"] = {"1d": 1.0, "1wk": 5.0, "1h": 1.0 / 7.0}.get(interval, 1.0)
    return frame


def prefill_from_run(context: dict, universe: str | None = None) -> dict:
    """Backtest settings taken from a finished Predictor Engine run.

    The Backtest page reads these as its widget values (keys without the
    ``bt_`` prefix), so the user lands on the same companies and setup.
    """
    prefill = {
        "tickers": [str(t) for t in context["prices"].columns],
        "interval": context.get("frequency") or "1d",
        "k_prior": int(context["k_prior"]),
        "k": int(context["k"]),
        "b_percent": float(context["b_percent"]),
        "k_target": int(context["k_target"]),
    }
    if universe:
        prefill["universe"] = universe
    return prefill


def attach_holdout(rows: pd.DataFrame, holdout: pd.DataFrame | None, table_name: str) -> pd.DataFrame:
    """Add the ML models' test-year predictions to research-table rows (NaN outside the test years)."""
    if holdout is None or holdout.empty:
        return rows
    part = holdout[holdout["table"] == table_name] if "table" in holdout else holdout
    if part.empty:
        return rows
    keys = [c for c in ("dataset", "interval", "portfolio_id", "cutoff", "setup_id") if c in rows and c in part]
    columns = [f"{k}_probability" for k in ML_KEYS if f"{k}_probability" in part]
    merged = rows.merge(part[keys + columns].drop_duplicates(keys), on=keys, how="left")
    return merged


def add_ml_predictions(table: pd.DataFrame, trained) -> pd.DataFrame:
    """Probabilities of the trained ML models and meta-model for every row of a backtest table."""
    predictions = predict_frame(trained, table)
    out = table.copy()
    for key in ML_KEYS:
        out[f"{key}_probability"] = predictions[key].to_numpy()
    return out


def crash_spans(rows: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Runs of consecutive crash dates, as (first, last) pairs for chart shading."""
    spans = []
    start = previous = None
    for date, crash in zip(rows["cutoff"], rows["crash"]):
        if crash and start is None:
            start = date
        if not crash and start is not None:
            spans.append((start, previous))
            start = None
        previous = date
    if start is not None:
        spans.append((start, previous))
    return spans


__all__ = [
    "HISTORY_DIR", "ML_KEYS", "MODEL_LABELS", "Scores", "add_ml_predictions", "area_under_curve",
    "attach_holdout", "calibration_table",
    "crash_spans", "describe_table", "estimated_dates", "list_history_tables",
    "load_history_table", "mode_of", "model_label", "prefill_from_run", "probability_columns", "rows_needed",
    "run_live_backtest", "score_forecasts", "setup_rows", "top_risk_dates",
]
