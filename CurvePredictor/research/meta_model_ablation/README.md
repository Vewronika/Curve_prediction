# Does the meta-model need the algorithm modes?

Script: `run_ablation.py` (run from the CurvePredictor folder). Output: `results/`, log: `run_log.txt`.
Run on 2026-12-14 (about 20 minutes). Run twice; the second run added the Mode 2 only and Mode 2+ only variants and reproduced every earlier number exactly.

## Design

- **Data.** 150,000 rows sampled from four research history tables (924,935 rows in total, 1927–2026):
  - Ken French 12 industries, daily and weekly;
  - 47 industries, daily;
  - 95 size/book-to-market portfolios, daily.

  All four tables have Mode 1, Mode 2, Mode 1+ and Mode 2+.
- **Walk-forward test**, as in the app's training:
  - Dates are split into 5 time blocks.
  - Each block is predicted only by models trained on rows whose outcome window ended before the block starts.
  - The meta-model is trained on blocks 1–3 and scored on block 4: 30,757 rows from 2011-03-25 to 2026, crash rate 19.6%. Nothing was trained on block 4.
- **Fixed parts.** The four ML models (logistic regression, random forest, gradient boosting, MLP) see only market features. They are trained once and shared by every variant.
- **What changes per variant:**
  - the "recalibrated algorithm" model, which needs at least one mode;
  - the modes whose logits are given to the meta-model.
- **Extra variant.** The four modes are also given to the four ML models as features.
- **Seeds.** The meta-model is a small neural network, so it is fitted with 5 seeds. Scores use the seed-averaged probability.
- **Uncertainty.** 95% intervals resample whole calendar years of the test block (16 years), because rows from the same period are correlated.
- **Mode 3 is not included.** It is a portfolio optimiser on the `alg_mode3` branch and is not in the history tables. The crash test on that branch found no predictive value in its crash signal. Adding it would need a table rebuild (hours).

## Results (test block 2011–2026)

| Model | Average forecast | Brier ↓ | Skill ↑ | AUC | Timing AUC (within setup) |
|---|---|---|---|---|---|
| Mode 1 (original algorithm) | 5.5% | 0.1580 | −0.004 | 0.800 | 0.571 |
| Mode 2+ (best mode) | 16.8% | 0.1254 | 0.203 | 0.811 | 0.604 |
| Recalibrated algorithm (all four modes) | 23.9% | 0.1188 | 0.245 | 0.834 | 0.628 |
| Gradient boosting (best single ML model) | 21.0% | 0.1036 | 0.342 | 0.866 | 0.692 |
| Simple average of the 4 ML models | 21.3% | 0.1031 | 0.345 | 0.868 | 0.691 |
| **Meta: no algorithm modes** | 21.1% | **0.1031** | **0.345** | 0.866 | 0.685 |
| Meta: Mode 1 only | 23.3% | 0.1057 | 0.328 | 0.865 | 0.682 |
| Meta: Mode 2 only | 23.5% | 0.1057 | 0.328 | 0.866 | 0.680 |
| Meta: Mode 1+ only | 23.2% | 0.1062 | 0.325 | 0.864 | 0.681 |
| Meta: Mode 2+ only | 24.0% | 0.1067 | 0.322 | 0.865 | 0.680 |
| Meta: Modes 1 and 2 | 23.7% | 0.1064 | 0.324 | 0.866 | 0.686 |
| Meta: Modes 1+ and 2+ | 23.3% | 0.1056 | 0.329 | 0.866 | 0.684 |
| Meta: all four modes (the app's current setup) | 22.8% | 0.1055 | 0.330 | 0.865 | 0.681 |
| Meta: all four modes, also inside the ML models | 22.5% | 0.1054 | 0.330 | 0.864 | 0.680 |

Real crash frequency: 19.6%. Skill is measured against always forecasting that frequency.

### Paired differences (Brier, negative = better)

| Comparison | Difference | 95% interval | Years better |
|---|---|---|---|
| Meta Mode 1 only − Meta no modes | +0.0025 | −0.0000 to +0.0050 | 6 of 16 |
| Meta Mode 2 only − Meta no modes | +0.0026 | +0.0001 to +0.0051 | 5 of 16 |
| Meta Mode 1+ only − Meta no modes | +0.0031 | +0.0005 to +0.0058 | 7 of 16 |
| Meta Mode 2+ only − Meta no modes | +0.0036 | +0.0009 to +0.0064 | 4 of 16 |
| Meta all four modes − Meta no modes | +0.0024 | −0.0000 to +0.0048 | 6 of 16 |
| Meta Modes 1 and 2 − Meta no modes | +0.0033 | +0.0001 to +0.0065 | 5 of 16 |
| Meta Modes 1+ and 2+ − Meta no modes | +0.0025 | −0.0000 to +0.0052 | 7 of 16 |
| Meta no modes − simple average of the 4 ML models | +0.0001 | −0.0007 to +0.0008 | 9 of 16 |
| Meta four modes also inside ML − Meta all four modes | −0.0001 | −0.0005 to +0.0004 | 9 of 16 |

Seed stability of the meta-model (Brier standard deviation over 5 seeds): 0.0004 without modes, 0.0005–0.0028 with modes.

The intervals for "all four modes" and "Mode 1 only" touch zero at the fourth decimal; they are borderline, while Mode 2 only, Mode 1+ only and Mode 2+ only are clearly worse than no modes.

## What this means

1. **Adding the algorithm modes does not improve the meta-model; it makes it slightly worse.**
   - This holds for every set of modes. The best is the meta-model without modes.
   - Adding all four modes raises the Brier score by 0.0024 (about 2%). The 95% interval is borderline (it touches zero); with Mode 2, Mode 1+ or Mode 2+ alone it clearly excludes zero.
   - Timing within a setup (does the model know *when* risk rises?) does not improve either: 0.685 without modes, 0.681 with all four.
2. **Which modes are given makes no clear difference.**
   - 1 and 2, 1+ and 2+, all four, or any single mode (1, 2, 1+ or 2+) all land within about 0.001 Brier of each other.
   - Among the single modes, Mode 1 and Mode 2 cost the least (+0.0025) and Mode 2+ the most (+0.0036), the reverse of how good they are on their own.
   - On their own, 1+ and 2+ are much better than 1 and 2 (skill 0.18–0.20 against 0), but that advantage disappears once the ML models are present.
3. **The meta-model uses the algorithm, but what it learns doesn't carry over to new years.**
   - Shuffling the "recalibrated algorithm" input raises its Brier by 56% (`results/meta_importance.csv`), so the network leans on it heavily.
   - Yet the result on 2011–2026 is worse. The relationship learned from 1965–2011 does not hold later.
   - With modes, the meta-model forecasts more crashes than happen: an average of 22.8–23.7% against the real 19.6% (21.1% without modes).
   - The over-forecast is worst in calm years. In 2017 skill falls from 0.36 to 0.21, in 2024 from 0.40 to 0.33. In stress years the modes help slightly: 2011, 2018 and 2022 gain +0.01 to +0.03.
4. **The meta-model doesn't beat a simple average of the four ML models** (difference 0.0001, not significant). The ML models already agree closely, so a learned combination has little to add.
5. **Giving the modes to the ML models directly doesn't help either.** Gradient boosting scores 0.1036 with or without them; the MLP gets worse (0.1109 against 0.1055).
6. **Where the algorithm's information sits.** It is largely contained in the market features: volatility, drawdown, dispersion and the barrier in volatility units. The algorithm's main extra value is as a published, interpretable reference. Its added predictive information is not measurable here.

## Calibration (`results/calibration.csv`)

- **Mode 1:** 60% of test rows get a forecast of 0.000% or near it, while crashes still happen 3–13% of the time in those groups.
- **Meta-model:** close to calibrated, with a mild over-forecast in the middle groups (for example 21% forecast against 17% real, without modes). The over-forecast is larger with modes (24% against 18%).

## Limits

- One test period (2011–2026) and one row sample. The differences between meta variants are small (about 2% of the Brier score); the gap between the algorithm and the ML models is large (about 35%).
- Rows overlap in time (the same dates in many setups), so the year-level intervals are the honest ones; row-level tests would overstate significance.
- Mode 3 was not tested (see Design).

## Possible follow-ups

- Make the deployed meta-model use no modes, or use the simple average of the ML models. Either would be slightly better and more stable, and simpler to explain.
- Repeat with another row sample (`--seed 1`) to confirm the ranking.
- Add Mode 3's systemic crash probability to the table builder, if Mode 3 should take part.
