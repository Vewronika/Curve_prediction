# Mode 3 v2 — crash-signal test plan (fixed before any result was seen)

Written 2026-12-13, before the runs below were made. The rules in this file are not
changed after the results are known. Anything decided later is reported as exploratory.

## Why this test

The 2023–2026 pilot (30 current large-cap stocks, 21 cutoffs) had only 5 stress dates, so it
could not tell whether the crash signal is useful. It also used today's largest companies,
which is survivorship-biased for any long history. This test uses a longer history and a
universe that existed for the whole period.

## Data

- Universe: the 9 original Select Sector SPDR ETFs (`data/us_sector_etfs_9.txt`:
  XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY), all trading since 1998-12-22.
  No survivorship bias: none of them were added later or removed.
- Daily adjusted prices from Yahoo Finance (dividends included), the same source as the app.
- Cutoffs every 63 trading days (3 months) from 1999-09-01 to 2026-09-01 (about 108 cutoffs).
  The holding period equals the crash window (3 months), so outcome windows do not overlap.
- "Development" before 2013-01-02 and "holdout" from 2013-01-02: reported separately for
  information only. No parameter is tuned on either part.

## Model settings (all fixed; the same as the 2023–2026 pilot except where stated)

v2 calibration: barrier z = 2 × total volatility, downside co-movement only, one-sided null
band (0, 0.95) with 2000 replicates, 1000 synthetic paths, seed 42, K = K_prior = 3 months.
Portfolio: λ = 5, Ledoit–Wolf covariance, James–Stein returns, return target `anchor` (10% per
year), crash penalty `systemic` with κ_ldp = 0.5, rate cap 2, 5 bp transaction cost.

Differences from the pilot, decided before any result:
- N = 9 ETFs instead of 30 stocks. The existing rule k_target = max(3, ceil(0.2·N)) gives
  k_target = 3, so a "systemic crash" here means at least 3 of the 9 sectors crash (q = 1/3).
- Per-asset cap 30% instead of 10% (9 × 10% would force 10% cash; 30% is about 3× an equal
  share, as 10% was for 30 stocks).
- Holding period 3 months instead of 2, so that it equals the crash window.

## Runs

1. With crash module: `--crash-penalty systemic`.
2. Without crash module: `--kappa-ldp 0 --rate-cap 0` (same everything else).

## Test A — does the crash probability forecast real crashes?

- Event: an ETF "crashes" when its cumulative log return from the cutoff touches its barrier
  b_i = B · σ_i / σ_avg at any time in the next 63 trading days. B, σ_i and σ_avg are the model's
  own values at the cutoff (prices up to the cutoff only). Price drift is not removed.
  Outcome Y = 1 when at least k_target = 3 ETFs crash.
- Forecast: the model's `crash_probability` at the cutoff.
- Benchmarks:
  - calm forecast: the same formula with the stress signal off (binomial tail at p0);
  - climatology: the share of crashes among earlier cutoffs whose outcome was already known.
- The first 8 cutoffs with known history are used only as history. All three forecasts are
  scored on the same remaining cutoffs.
- Score: the Brier score. Test: one-sided paired t-test on the per-cutoff loss difference.
- **Pass:** the model's Brier score is lower than BOTH benchmarks, each with one-sided p < 0.05.
- Also reported (not a pass criterion):
  - crash rate on flagged dates (τ < 0) versus other dates, with Fisher's exact test;
  - hits, misses and false alarms;
  - results per phase.

## Test B — does the crash module earn money?

- Paired per-cutoff returns: run 1 minus run 2.
- **Pass:** mean difference > 0 with one-sided p < 0.05.
- Also reported (not a pass criterion):
  - both runs versus equal weight;
  - the difference on flagged dates;
  - extra cash held on flagged dates;
  - compounded return, worst period, and maximum drawdown at cutoff dates.

## How to read the outcome

- A pass on A without B means the signal has forecasting value but the portfolio does not use
  it profitably. That would point at the penalty or λ step, not at the calibration.
- Failing A means no evidence that the signal forecasts crashes in this universe. It is not
  proof that it never can: sector ETFs are not single stocks, and about 108 cutoffs with
  perhaps 10–20 crash events is still a modest sample.
- Whatever the result, the 2023–2026 pilot findings stand as they were reported.

## Commands

```powershell
.\.venv\Scripts\python.exe run_mode3_parameter_sweep.py --mode sector-etf --variant v2 --return-target anchor --crash-penalty systemic
.\.venv\Scripts\python.exe run_mode3_parameter_sweep.py --mode sector-etf --variant v2 --return-target anchor --kappa-ldp 0 --rate-cap 0
.\.venv\Scripts\python.exe evaluate_crash_signal.py --with-crash artifacts\mode3_parameter_sweep_sector-etf_v2_cap30pct_z2.0_q0.2_down_band0-0.95_shrestimated_pensystemic_anchor0.1_lam5_kap0.5_paths1000_seed42_cutoffs.csv --without-crash artifacts\mode3_parameter_sweep_sector-etf_v2_cap30pct_z2.0_q0.2_down_band0-0.95_shrestimated_anchor0.1_lam5_kap0_paths1000_seed42_rc0_cutoffs.csv
```

---

# Round 2 — final test on fresh data (fixed 2026-12-13, before these runs were made)

## What happened since round 1

Round 1 on the sector ETFs did not pass Tests A or B. Looking at the flagged dates showed a
design flaw: before stress is measured, each asset's drift is estimated from the previous
3 months, so normal growth after a rally looks like a fall. The new option
`--calibration-drift anchor` removes the long-run drift instead: log(1.10) per year, the
same 10% the return target uses. On the sector ETFs this removed the false rebound alarms.
Its Brier score improved from 0.110 to 0.078, still worse than both benchmarks (about 0.070).
**The sector-ETF data is therefore development data now.** It cannot confirm anything.

## Fresh data (never used to design or tune the model)

1. **Primary: US industry portfolios, 1926–1998.** Kenneth French's 12 value-weighted industry
   portfolios (CRSP, delisted firms included, so no survivorship bias), downloaded by
   `fetch_french_industries.py`. Settings:
   - cutoffs 1927-01-03 to 1998-09-01, so no outcome window reaches the ETF period;
   - N = 12, k_target = 3, cap 25%;
   - "holdout" from 1963 (reported for information only).
2. **Secondary: 17 iShares MSCI country ETFs, 1996–2026.** These are different assets, but the
   period overlaps the sector-ETF years, so this check is less independent. Settings:
   - cutoffs 1996-10-01 to 2026-09-01;
   - N = 17, k_target = 4, cap 20%;
   - "holdout" from 2011.

All other settings are exactly as in round 1. Holding period and window are 3 months.

## Runs on each dataset

1. **Primary model:** `--crash-penalty systemic --calibration-drift anchor`
2. **Crash module off:** `--kappa-ldp 0 --rate-cap 0`
3. **Old drift rule, for comparison:** `--crash-penalty systemic` (prior-window drift)

## Criteria (one-sided p < 0.05 unless stated)

- **A** (crash forecast), as in round 1: the primary model beats BOTH benchmarks.
- **B** (money), as in round 1: the primary model's returns are higher than run 2's.
- **C1** (risk reduction, descriptive): the primary model has lower volatility AND a smaller
  maximum drawdown than equal weight.
- **C2** (risk-adjusted return): the primary model's Sharpe ratio is higher than equal weight's
  (Jobson–Korkie test with the Memmel correction, per-period returns).
- **Secondary, descriptive:** the anchor-drift Brier score is lower than the old prior-drift
  Brier score on each dataset.

**Verdict rule:** a claim is supported only if it passes on the primary dataset (industries
1926–1998). The country ETFs are a confirmation; disagreements between the two are reported.

## Known limitations, stated in advance

- Cash earns 0% in the backtest. In 1926–1998, Treasury bills paid on average about 3–4% a
  year, so Mode 3's return is understated by about (cash share × rate).
- The Sharpe ratios use rf = 0. This slightly favours the lower-volatility strategy, which is
  usually Mode 3.
- Before 1952 the NYSE also traded on Saturdays, so 63 rows were a little under 3 months.
- Country ETFs trade during US hours while their home markets close earlier. Over 3-month
  windows this matters little.

## Commands

```powershell
.\.venv\Scripts\python.exe fetch_french_industries.py
.\.venv\Scripts\python.exe run_mode3_parameter_sweep.py --mode industries-1926 --variant v2 --return-target anchor --crash-penalty systemic --calibration-drift anchor
.\.venv\Scripts\python.exe run_mode3_parameter_sweep.py --mode industries-1926 --variant v2 --return-target anchor --kappa-ldp 0 --rate-cap 0
.\.venv\Scripts\python.exe run_mode3_parameter_sweep.py --mode industries-1926 --variant v2 --return-target anchor --crash-penalty systemic
```

Then run the same three commands with `--mode country-etf`, and `evaluate_crash_signal.py` with:
- run 1 as `--with-crash` and run 2 as `--without-crash` (main result);
- run 3 as `--with-crash` and run 2 as `--without-crash` (old drift rule).

## Round 2b — interest on cash (added 2026-12-13, after the round-2 results)

Round 2 listed "cash earns 0%" and "Sharpe ratios use rf = 0" as known limitations. This
addendum corrects both, nothing else:

- **Interest on cash:** `--cash-rate tbill` pays the Treasury-bill rate on cash.
  - 1926–1998 industries: Kenneth French's daily 1-month T-bill return.
  - Country ETFs: Yahoo ^IRX, the 13-week bill yield. The previous day's quote is used,
    divided by 252 per day.
- **Sharpe ratios:** they now use returns above the T-bill rate.
- **What is re-run:** runs 1 and 2 on both datasets. Test A does not depend on returns, so
  it is unchanged. Tests B, C1 and C2 are re-evaluated with the same criteria.
- **Honest note:** the fresh data have now been seen once. This correction is an external
  fact (the actual T-bill rate), not a tuned choice, and it was stated before the round-2
  results. Both versions are reported.
