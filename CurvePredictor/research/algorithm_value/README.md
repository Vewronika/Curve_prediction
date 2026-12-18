# Can the algorithm add value to the meta-model?

Script: `run_experiments.py` (run from the CurvePredictor folder). Log: `run_log.txt`. Results: `results/`.
Run on 2026-12-14, about 10 minutes. Follows `research/meta_model_ablation`, which found that adding the
algorithm's probabilities to the meta-model made it slightly worse.

## Design

- **Data.** Four history tables (924,935 rows, 1927–2026), all with Modes 1, 2, 1+ and 2+:
  - 12 industries, daily and weekly (N = 4, 6, 8, 12);
  - 47 industries, daily (N = 5, 10, 25, 47);
  - 95 size/book-to-market portfolios, daily (N = 10, 25, 50, 95).
- **Same walk-forward design as the app:**
  - Training uses only rows whose outcome window ended before each test period starts.
  - The meta-model learns from out-of-sample predictions for 1965–2011.
  - Everything is scored on 2011–2026.
- **Intervals.** 95% intervals resample whole calendar years.
- **Meta-model fits.** The meta-model is fitted as the app's small neural network (5 seeds, averaged) and as a logistic regression (experiment C).

**A. Internal quantities instead of the final probability.**
- So far the meta-model got logit(probability), clipped at 10⁻⁹.
- Modes 1 and 2 are below that on about two thirds of rows, so the idea was that the clipping hides information.
- Here it gets, per mode:
  - log₁₀ of the probability (down to 10⁻⁵⁰);
  - logit(p*);
  - a flag for p* = 0;
  - log(1 + I*(q));
  - log₂(β*).
- 150,000 rows from all tables.

**B. Unfamiliar portfolio sizes.**
- Everything is trained only on the 12-industry tables (N ≤ 12, 150,000 rows).
- It is tested on the 47-industry and 95-portfolio tables with N = 25, 47, 50 and 95 (87,300 rows, 2011–2026).
- The algorithm is a formula valid for any N; the ML models have never seen such N.
- Reference: the same models scored on the 12-industry tables' own test years ("familiar sizes").

## A data finding first: the log-probability is wrong when p* = 0

- In most rows for Modes 1 and 2, no simulated asset path crosses the barrier, so p* = 0.
- The probability is then exactly 0, and I*(q) is 0, so the stored log-probability, −N·I*(q), comes out as **0**. That would mean probability 1.
- The original `method/algorithm.py` does the same (`log_crash_prob = math.log(p) if p > 0 else -exponent`). Only the log value is affected; the crash probability itself is correct.
- In these rows the algorithm has no gradation to give: the simulation saw no crossings. Experiment A therefore treats p* = 0 as "no information".

## Results

### A: internal quantities do not help (all sizes, test 2011–2026, 30,657 rows, crash rate 19.4%)

| Model | Brier ↓ | Skill |
|---|---|---|
| Average of the 4 ML models | 0.1022 | 0.347 |
| Meta (network), no algorithm | 0.1019 | 0.349 |
| Meta (network), all 4 modes, probability (as in the app) | 0.1037 | 0.337 |
| Meta (network), all 4 modes, internal quantities | 0.1035 | 0.338 |
| Meta (network), Modes 1+ and 2+, internal quantities | 0.1028 | 0.343 |
| Meta (logistic), no algorithm | 0.1017 | 0.350 |
| Meta (logistic), all 4 modes, internal quantities | 0.1041 | 0.334 |

- Internal quantities in place of the probability change the Brier score by less than 0.0002, with intervals across zero.
- Every algorithm variant is again slightly worse than no algorithm: +0.001 to +0.0024, borderline intervals, 4–5 of 16 years better.
- **So the clipping was not hiding useful information.** Where the algorithm has information, the market features already contain it.

### B: outside the training range the algorithm helps the meta-network, but not beyond a simple average

Test on N = 25–95 after training on N ≤ 12 (crash rate 22.0%):

| Model | Brier ↓ | Skill |
|---|---|---|
| Mode 1+ (the algorithm alone) | 0.1370 | 0.202 |
| Gradient boosting | 0.1113 | 0.351 |
| Average of the 4 ML models | 0.1115 | 0.350 |
| Meta (network), no algorithm | 0.1141 | 0.335 |
| **Meta (network), all 4 modes, probability** | **0.1106** | **0.356** |
| Meta (network), all 4 modes, internal quantities | 0.1108 | 0.354 |
| Meta (logistic), no algorithm | 0.1114 | 0.351 |
| Meta (logistic), all 4 modes, probability | 0.1168 | 0.319 |

| Comparison (Brier, negative = better) | Difference | 95% interval | Years better |
|---|---|---|---|
| Meta network: all 4 modes − no algorithm | −0.0036 | −0.0060 to −0.0012 | 12 of 16 |
| Meta network: Modes 1+ and 2+ − no algorithm | −0.0035 | −0.0060 to −0.0012 | 13 of 16 |
| Meta network, all 4 modes − average of the 4 ML models | −0.0009 | −0.0035 to +0.0021 | 10 of 16 |
| Meta network, no algorithm − average of the 4 ML models | +0.0027 | −0.0010 to +0.0071 | 8 of 16 |

Average forecast against the real frequency:

| N | Real | Average of ML | Meta network, no algorithm | Meta network + algorithm |
|---|---|---|---|---|
| 25 | 22.6% | 24.2% | 19.7% | 21.6% |
| 47 | 21.8% | 24.9% | 16.5% | 21.4% |
| 50 | 21.6% | 21.6% | 15.8% | 17.6% |
| 95 | 21.4% | 21.4% | 13.5% | 16.5% |

On familiar sizes (12-industry test years), the algorithm makes the network meta-model slightly worse again: +0.0012, interval +0.0000 to +0.0023.

## What this means

1. **The algorithm earns its place exactly where theory says it should: outside the data the models were trained on.**
   - For portfolios larger than any in training, the meta-network with the algorithm beats the one without (12 of 16 years, interval excludes zero).
   - Without the algorithm, the meta-network under-forecasts more and more as N grows: 13.5% at N = 95 against a real 21.4%. It extrapolates its "portfolio size" input badly.
   - The algorithm's probabilities carry the right dependence on N, because they come from a formula, and pull the meta-network back toward reality (16.5%).
2. **But the algorithm repairs a weakness of the meta-network rather than beating the ML models.**
   - A simple average of the four ML models stays well calibrated at every N (21–25% against 21–23% real).
   - It is as good as the meta-network with the algorithm: difference −0.0009, interval −0.0035 to +0.0021.
   - The ML models extrapolate well on their own because their inputs are scale-free: barrier in volatility units, share q = k/N rather than k.
3. **Inside the training range the algorithm adds nothing** (experiment A and familiar sizes in B), however its output is presented.
4. **A logistic meta-model is no safer** (experiment C). With the algorithm it over-forecasts outside the range (27.8% against 22.0%): a straight line through the algorithm's logits overshoots.
5. **On its own, the algorithm (Mode 1+) gets relatively better for large portfolios**: skill 0.20 at N = 25–95 against 0.14 at N ≤ 12. That fits its large-N theory.
6. **For the app**, which keeps all four modes in the meta-model:
   - The models are now trained on N = 4 to 95. A user who runs, say, all 500 S&P companies is outside that range.
   - These results support keeping the algorithm as a stabiliser there.
   - The simple average of the ML models would be an equally robust alternative.

## Limits

- One test period (2011–2026) and one row sample per experiment.
- B also changes the assets (different portfolios), not only N, so it measures "unfamiliar data" rather than N alone.
- Differences between meta variants are small, about 1–3% of the Brier score. The gap between the algorithm alone and the ML models is large, about 20%.

## Possible follow-ups

- **Improve the algorithm itself:**
  - forecast volatility (GARCH/EWMA) instead of window volatility;
  - fat-tailed paths;
  - time-varying correlation.

  These need new table builds.
- **Fix the log-probability reporting for p* = 0** (for example, report −∞ or "no crossings"). This is a change to `algorithm.py`, so it's the author's decision.
- **Test on even larger N**, for example S&P 500 members, to see whether the stabilising effect grows. That data has survivorship bias.
