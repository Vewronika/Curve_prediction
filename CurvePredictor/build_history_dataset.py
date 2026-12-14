"""Build the historical dataset: model answers and true outcomes at past dates.

Each output row is one (cutoff date, run setup) with market features, the true
crash outcome over the following horizon, and the Mode 1 / Mode 2 crash
probabilities. See machine_learning/history_dataset.py for the definitions.

Examples (from the CurvePredictor folder):
    python build_history_dataset.py --source industries --workers 4
    python build_history_dataset.py --source industries --intervals 1d,1wk --portfolio-sizes 4,6,8,all --portfolios 3
    python build_history_dataset.py --source sector-etf --barriers -5:-30:5
    python build_history_dataset.py --source top200 --portfolio-sizes 20 --portfolios 10
    python build_history_dataset.py --price-file my_prices.csv --name my_test

Grids: numbers can be listed (-5,-10,-20) or given as a range start:stop:step
(-5:-30:5 gives -5,-10,...,-30). Each interval, asset group, window triple,
barrier and crash share is combined with every other one.

Intervals: 1d (daily) and 1wk (weekly, the last daily price of each week).
Windows, horizon and k count steps of the interval, as in the app; --stride is
in trading days so both intervals use the same spacing in time. Hourly is not
offered: Yahoo keeps only about two years of hourly prices.

Asset groups: --portfolio-sizes 4,6,all draws --portfolios random groups of
each size (all = every asset, once), so the table covers different N.

Price sources:
    industries   Ken French 12 US industry portfolios, daily, 1926 onwards
                 (data/french_12_industries_daily_vw.csv; no survivorship bias)
    industries49 Ken French 49 US industry portfolios from July 1963 (47 that
                 have no gaps after that date); no survivorship bias
    size-bm100   Ken French 100 size x book-to-market portfolios from July 1963
                 (95 without gaps); no survivorship bias
                 (both French sets are downloaded once and saved in data/)
    sector-etf   the 9 original Select Sector SPDR ETFs, 1999 onwards (Yahoo)
    country-etf  the 17 iShares MSCI country ETFs from 1996 (Yahoo)
    top200       today's 200 largest US stocks (data/yahoo_us_equities_market_cap_200.csv);
                 has survivorship bias, use with care
    --universe   a universe from the app database (current members; survivorship bias)
    --price-file a wide CSV: first column dates, other columns prices

Downloaded prices are saved in artifacts/history/ and reused next time
(--refresh downloads again), so a dataset can always be rebuilt from the same
prices.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "artifacts" / "history"

SECTOR_ETFS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
COUNTRY_ETFS = [
    "EWA", "EWC", "EWD", "EWG", "EWH", "EWI", "EWJ", "EWK", "EWL",
    "EWM", "EWN", "EWO", "EWP", "EWQ", "EWS", "EWU", "EWW",
]
SOURCE_START = {"sector-etf": "1998-12-22", "country-etf": "1996-03-18", "top200": "2021-01-01"}
# French sets: before July 1963 several portfolios have no firms on some days.
FRENCH_START = {"industries49": "1963-07-01", "size-bm100": "1963-07-01"}


def gap_free_from(prices: pd.DataFrame, start: str) -> pd.DataFrame:
    """Rows from ``start`` on, keeping only the columns with no missing price there."""
    block = prices.loc[prices.index >= pd.Timestamp(start)]
    gappy = block.columns[block.isna().any()].tolist()
    if gappy:
        print(f"Dropped {len(gappy)} portfolios with gaps after {start}: {', '.join(map(str, gappy))}")
    return block.drop(columns=gappy)


def parse_windows(text: str) -> list[tuple[int, int, int]]:
    """'30,30,30;60,30,30' -> [(30, 30, 30), (60, 30, 30)]."""
    triples = []
    for part in text.split(";"):
        values = [int(v) for v in part.split(",") if v.strip()]
        if len(values) != 3:
            raise argparse.ArgumentTypeError(f"Window '{part}' must be k_prior,k_active,horizon.")
        triples.append(tuple(values))
    return triples


def parse_numbers(text: str) -> list[float]:
    """'-5,-10' -> [-5, -10]; '-5:-20:5' -> [-5, -10, -15, -20] (stop included).

    The step's sign does not matter: a range always walks from start to stop.
    """
    values: list[float] = []
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        if ":" not in part:
            values.append(float(part))
            continue
        pieces = part.split(":")
        if len(pieces) != 3:
            raise argparse.ArgumentTypeError(f"Range '{part}' must be start:stop:step.")
        start, stop, step = (float(v) for v in pieces)
        if step == 0:
            raise argparse.ArgumentTypeError(f"Range '{part}' needs a non-zero step.")
        step = math.copysign(abs(step), stop - start)  # the step always walks from start to stop
        count = int(math.floor((stop - start) / step + 1e-9)) + 1
        values.extend(round(start + i * step, 10) for i in range(count))
    return list(dict.fromkeys(values))


def parse_sizes(text: str) -> list[int | str]:
    """'4,6,all' -> [4, 6, 'all']."""
    sizes: list[int | str] = []
    for part in (p.strip().lower() for p in text.split(",")):
        if part:
            sizes.append("all" if part == "all" else int(part))
    return sizes


def parse_intervals(text: str) -> list[str]:
    from machine_learning.history_dataset import INTERVALS

    intervals = [p.strip() for p in text.split(",") if p.strip()]
    unknown = [i for i in intervals if i not in INTERVALS]
    if unknown or not intervals:
        raise argparse.ArgumentTypeError(f"Intervals must be from {sorted(INTERVALS)} (hourly history is too short).")
    return intervals


def asset_groups(columns, sizes, count: int, seed: int) -> list[tuple[str, list[str]]]:
    """(portfolio_id, columns) for every requested size; 'all' is the whole universe once."""
    from machine_learning.history_dataset import random_subportfolios

    columns = list(columns)
    groups: list[tuple[str, list[str]]] = []
    for size in sizes:
        if size == "all" or size == len(columns):
            groups.append(("all", columns))
            continue
        available = math.comb(len(columns), size) if 3 <= size <= len(columns) else 0
        picked = random_subportfolios(columns, size=size, count=min(count, available) or count, seed=seed + size)
        groups.extend((f"N{size}_p{number:02d}", group) for number, group in enumerate(picked, start=1))
    unique = list(dict(groups).items())
    return unique


def load_prices(args) -> tuple[pd.DataFrame, str]:
    """Return (prices, dataset name) for the chosen source, with complete rows only."""
    if args.price_file:
        frame = pd.read_csv(args.price_file)
        from data_acess.provider import validate_dataframe

        return validate_dataframe(frame), args.name or Path(args.price_file).stem
    if args.source == "industries":
        frame = pd.read_csv(DATA_DIR / "french_12_industries_daily_vw.csv")
        from data_acess.provider import validate_dataframe

        return validate_dataframe(frame), "industries"
    if args.source in FRENCH_START:
        from data_acess.french_data import load_french_prices

        prices = gap_free_from(load_french_prices(args.source, refresh=args.refresh), FRENCH_START[args.source])
        print(f"{args.source}: {prices.shape[1]} portfolios, {len(prices)} days "
              f"({prices.index[0].date()} to {prices.index[-1].date()})")
        return prices, args.source

    if args.universe:
        from data_acess.db_utils import fetch_companies_by_dataset

        tickers = fetch_companies_by_dataset(args.universe)["ticker"].dropna().astype(str).tolist()
        name = args.universe.lower().replace(" ", "-").replace("&", "and")
        start = args.start or (dt.date.today() - dt.timedelta(days=365 * 10)).isoformat()
    elif args.source == "sector-etf":
        tickers, name = SECTOR_ETFS, "sector-etf"
        start = SOURCE_START[name]
    elif args.source == "country-etf":
        tickers, name = COUNTRY_ETFS, "country-etf"
        start = SOURCE_START[name]
    elif args.source == "top200":
        tickers = pd.read_csv(DATA_DIR / "yahoo_us_equities_market_cap_200.csv")["ticker"].astype(str).tolist()
        name = "top200"
        start = SOURCE_START[name]
    else:
        raise SystemExit("Choose --source, --universe or --price-file.")

    cache = OUTPUT_DIR / f"prices_{name}.csv"
    if cache.exists() and not args.refresh:
        print(f"Using saved prices {cache.relative_to(ROOT)} (add --refresh to download again)")
        from data_acess.provider import validate_dataframe

        return validate_dataframe(pd.read_csv(cache)), name

    prices = download_prices(tickers, start)
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache, index_label="Date")
    print(f"Saved downloaded prices to {cache.relative_to(ROOT)}")
    return prices, name


def download_prices(tickers: list[str], start: str) -> pd.DataFrame:
    """Daily adjusted closes from Yahoo; drops assets with gaps, then incomplete dates."""
    from data_acess.provider import fetch_stock_data

    end = dt.date.today()
    days = (end - dt.date.fromisoformat(start)).days
    raw = fetch_stock_data(tickers, end, interval="1d", required_rows=math.ceil(days / 1.7) + 1)
    raw = raw.loc[raw.index >= pd.Timestamp(start)]
    first_valid = raw.apply(lambda column: column.first_valid_index())
    late = first_valid[first_valid > raw.index[0] + pd.Timedelta(days=10)].index.tolist()
    if late:
        print(f"Dropped {len(late)} assets whose history starts later than {start}: {', '.join(late)}")
    prices = raw.drop(columns=late).dropna(axis=0, how="any")
    prices = prices.loc[(prices > 0).all(axis=1)]
    print(f"Downloaded {prices.shape[1]} assets, {len(prices)} complete days "
          f"({prices.index[0].date()} to {prices.index[-1].date()})")
    return prices


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["industries", "industries49", "size-bm100", "sector-etf", "country-etf", "top200"])
    parser.add_argument("--universe", help="Universe name from the app database")
    parser.add_argument("--price-file", help="Wide CSV of prices (first column dates)")
    parser.add_argument("--name", help="Dataset name used in the output (default: from the source)")
    parser.add_argument("--windows", type=parse_windows, default=parse_windows("30,30,30;60,30,30;120,60,60"),
                        help="k_prior,k_active,horizon triples separated by ';' (default: 30,30,30;60,30,30;120,60,60)")
    parser.add_argument("--barriers", type=parse_numbers, default=parse_numbers("-5:-25:5"),
                        help="Barrier B values in percent, list or start:stop:step (default: -5:-25:5)")
    parser.add_argument("--fractions", type=parse_numbers, default=[0.2, 0.33, 0.5],
                        help="Crash shares q = k/N; k = max(3, ceil(q*N)) (default: 0.2,0.33,0.5)")
    parser.add_argument("--intervals", type=parse_intervals, default=["1d"],
                        help="Sampling intervals, from 1d,1wk (default: 1d)")
    parser.add_argument("--stride", type=int, default=5,
                        help="Trading days between cutoff dates; weekly uses stride/5 weeks, at least 1 (default: 5)")
    parser.add_argument("--start", help="First cutoff date, YYYY-MM-DD")
    parser.add_argument("--end", help="Last cutoff date, YYYY-MM-DD")
    parser.add_argument("--modes", default="mode1,mode2,mode1plus,mode2plus",
                        help="Algorithm modes to run (default: mode1,mode2,mode1plus,mode2plus)")
    parser.add_argument("--label-drift", choices=["prior", "zero"], default="prior",
                        help="Drift removed from the future path in the label (default: prior, as Mode 1)")
    parser.add_argument("--portfolio-sizes", type=parse_sizes, default=["all"],
                        help="Asset-group sizes N, e.g. 4,6,all (default: all = every asset)")
    parser.add_argument("--portfolios", type=int, default=1,
                        help="Random groups drawn for each size other than all (default: 1)")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the random groups (default: 0)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel processes (default: 1)")
    parser.add_argument("--refresh", action="store_true", help="Download prices again instead of reusing the saved file")
    parser.add_argument("--output", help="Output CSV path (default: artifacts/history/<automatic name>.csv)")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output file")
    args = parser.parse_args(argv)

    from machine_learning.history_dataset import (
        INTERVALS,
        build_history_dataset,
        describe_history,
        make_setups,
        resample_prices,
    )

    prices, name = load_prices(args)
    groups = asset_groups(prices.columns, args.portfolio_sizes, args.portfolios, args.seed)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.output:
        output = Path(args.output)
    else:
        size_part = "" if args.portfolio_sizes == ["all"] else (
            "_N" + "-".join(map(str, args.portfolio_sizes)) + f"x{args.portfolios}seed{args.seed}")
        interval_part = "" if args.intervals == ["1d"] else "_" + "-".join(args.intervals)
        dates_part = f"_{args.start or ''}to{args.end or ''}" if (args.start or args.end) else ""
        output = OUTPUT_DIR / f"history_{name}{interval_part}{size_part}_s{args.stride}_{args.label_drift}{dates_part}.csv"
    if output.exists() and not args.overwrite:
        raise SystemExit(f"{output} already exists. Choose another --output or add --overwrite.")

    print(f"Dataset: {name}; intervals {args.intervals}; {len(groups)} asset groups "
          f"(N = {sorted({len(c) for _, c in groups})}); barriers {args.barriers}; "
          f"{len(args.windows)} window triples; stride {args.stride} days; modes {modes}")
    started = time.perf_counter()
    frames = []
    all_setups: set[str] = set()
    for interval in args.intervals:
        sampled = resample_prices(prices, interval)
        stride = max(1, round(args.stride / INTERVALS[interval]))
        for portfolio_id, columns in groups:
            setups = make_setups(len(columns), window_triples=args.windows,
                                 b_percents=args.barriers, target_fractions=args.fractions)
            all_setups.update(s.setup_id for s in setups)
            label = f"{interval} {portfolio_id}"

            def report(done, total, _label=label):
                elapsed = time.perf_counter() - started
                print(f"\r  {_label}: {done}/{total} cutoff dates ({elapsed:.0f} s)   ",
                      end="", file=sys.stderr, flush=True)

            try:
                frames.append(build_history_dataset(
                    sampled[columns],
                    setups,
                    dataset_name=name,
                    portfolio_id=portfolio_id,
                    interval=interval,
                    stride=stride,
                    modes=modes,
                    label_drift=args.label_drift,
                    start=args.start,
                    end=args.end,
                    workers=args.workers,
                    progress=report,
                ))
            except ValueError as exc:
                print(f"\n  {label}: skipped ({exc})", file=sys.stderr)
            print(file=sys.stderr)
    if not frames:
        raise SystemExit("No rows were produced.")
    history = pd.concat(frames, ignore_index=True)
    elapsed = time.perf_counter() - started

    output.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(output, index=False)
    errors = {m: int((history[f"{m}_error"] != "").sum()) for m in modes}
    metadata = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "dataset": name,
        "price_first_date": str(prices.index[0].date()),
        "price_last_date": str(prices.index[-1].date()),
        "assets": list(map(str, prices.columns)),
        "intervals": args.intervals,
        "portfolios": {portfolio_id: columns for portfolio_id, columns in groups},
        "setups": sorted(all_setups),
        "stride_days": args.stride,
        "modes": modes,
        "label_drift": args.label_drift,
        "rows": int(len(history)),
        "cutoff_dates": int(history["cutoff"].nunique()),
        "crash_rate": float(history["crash"].mean()),
        "model_errors": errors,
        "seconds": round(elapsed, 1),
        "command": " ".join(sys.argv),
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved {len(history)} rows ({history['cutoff'].nunique()} dates) to {output} in {elapsed:.0f} s")
    print(f"Rows where a model failed: {errors}")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(describe_history(history).round(4).to_string())


if __name__ == "__main__":
    main()
