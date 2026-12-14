# Why Modes 1 and 2 predict crash probabilities that are too low

Research notes, 14 December 2026. Exploratory: nothing in `method/algorithm.py`
was changed. The scripts in this folder reproduce every number below.

## Setup

* Data: Ken French 12 US industries (daily, 1926-2026, N = 12) and 95 size x
  book-to-market portfolios (daily, 1963-2026, N = 95). Both have no
  survivorship bias.
* Windows: K_prior = K = horizon = 30 trading days. Barriers B = -5%, -10%,
  -15%. Crash counts k = 20%, 33%, 50% of N (at least 3). That gives 9 setups.
* A cutoff date every 20 trading days (1,314 dates for the industries, 793 for
  the portfolios).
* Two crash definitions (labels):
  * **prior** (the algorithm's own event): an asset crosses when its future
    log return *minus the trend estimated from the prior window* reaches B.
  * **zero** (plain price fall): an asset crosses when its future log return
    reaches B.
* Scores are computed within each setup and then averaged:
  * Brier score (lower is better);
  * skill against climatology, i.e. always predicting the setup's average
    crash rate (above 0 = better than climatology);
  * AUC (0.5 = no ranking ability).

## Diagnosis

The final probability is `P(X >= k)` with `X ~ Binomial(N, p*)`, where `p*` is
the Gibbs-weighted share of synthetic paths that cross B. Both parts are off.

**1. The single-asset crossing chance p\* is 10-30 times too low.**
These are averages over 437 dates (12 industries, K = 30):

| | B = -15% | B = -10% | B = -5% |
|---|---|---|---|
| real share of assets crossing, prior label | 7.1% | 16.3% | 37.8% |
| real share of assets crossing, zero label | 4.7% | 9.8% | 29.2% |
| Mode 1 p\* (today) | 0.2% | 1.3% | 8.9% |
| same paths, equal weights (no Gibbs step) | 0.3% | 1.8% | 12.0% |
| paths with **total** volatility, equal weights | 3.5% | 9.2% | 30.8% |
| paths with total volatility, Gibbs weights | 1.8% | 5.1% | 19.9% |

* Cause (a): Stage 1 removes the cross-sectional average from the increments
  before it estimates sigma_0. The synthetic paths therefore carry only the
  company-specific part of the risk. The market factor, which dominates in a
  crash, is missing: total volatility is 1.73 times the idiosyncratic
  volatility (median). Mode 2's sigma_hat has the same construction.
* Cause (b): the prior label subtracts a 30-day trend estimate. Its error
  grows linearly with time and adds variance that the driftless synthetic
  paths don't have. Compare 16.3% (prior label) with 9.8% (zero label).

**2. Crossings are strongly dependent, but the binomial assumes independence.**
The variance of the crash count is about 6.3 times the binomial variance. That
corresponds to a correlation of about 0.48 between assets' crossing events.
Independence makes "k assets together" far too rare.

Note: `I(q)` (the large-deviation rate) only sets the underflow flag. The
probability itself is always the binomial tail.

## Variants tested

Every variant keeps Stages 1-3 (centring, synthetic paths, Gibbs weights,
beta\* calibration) and changes only the pieces named here:

* `current`: Mode 1 as it is today.
* `total_factor`: total volatility for the synthetic paths. The tail comes
  from a one-factor Gaussian (Vasicek) model, P(X >= k) = E_Z[BinomTail(N, p(Z), k)]
  with p(Z) = Phi((Phi^-1(p\*) - sqrt(rho) Z) / sqrt(1 - rho)). Here rho is
  the mean pairwise return correlation in the active window.
* `drift_factor`: like `total_factor`, plus each synthetic path gets a random
  trend error with standard deviation sigma_step / sqrt(K_prior) per step.
  That is the error of the prior-window drift estimate.
* `uniform_*`: the same without the Gibbs step (equal weights). This checks
  whether the Gibbs calibration adds information.

## Results (average over the 9 setups)

12 industries, prior label (the algorithm's event):

| variant | mean forecast | Brier | skill vs climatology | AUC |
|---|---|---|---|---|
| current | 0.039 | 0.215 | -0.38 | 0.60 |
| total_factor | 0.114 | 0.173 | -0.11 | 0.69 |
| drift_factor | 0.138 | 0.165 | -0.06 | 0.69 |
| uniform_drift_factor | 0.235 | 0.163 | -0.04 | 0.64 |

The real crash rate is 0.242.

95 portfolios, prior label:

| variant | mean forecast | Brier | skill | AUC |
|---|---|---|---|---|
| current | 0.029 | 0.254 | -0.49 | 0.58 |
| total_factor | 0.119 | 0.192 | -0.13 | 0.66 |
| drift_factor | 0.145 | 0.183 | -0.08 | 0.70 |
| uniform_drift_factor | 0.249 | 0.181 | -0.06 | 0.58 |

The real crash rate is 0.271.

The same ordering holds in both halves of each history: before and from 1976
for the industries, before and from 1995 for the portfolios.

With the zero label, `uniform_total_factor` is best. Its AUC is 0.73 for the
industries and 0.65 for the portfolios, and the Gibbs step doesn't improve the
ranking.

**Recalibration.** A logistic recalibration of logit(p) was fitted on the
early years and scored on the later years, against climatology from the early
years:

| | current | drift_factor |
|---|---|---|
| 12 industries | -0.02 | +0.00 |
| 95 portfolios | -0.06 | +0.05 |

The improved variants reach or slightly beat climatology. The current version
doesn't.

## Conclusions

1. The underestimation has two concrete causes in the implementation, not in
   the idea:
   * the synthetic paths use only idiosyncratic volatility;
   * the final step assumes independent assets.
   Fixing both cuts the Brier score by about 20-25% and raises the AUC from
   about 0.59 to about 0.69, on two data sets and in both halves of the history.
2. The Gibbs calibration carries real ranking information for the algorithm's
   own event (prior label). Its AUC is 0.69-0.70 against 0.58-0.64 with equal
   weights. That supports the colleague's construction.
3. Even after the fixes the raw forecasts are still about half the real rate.
   Likely reasons are fat tails, volatility clustering and correlations that
   rise in crashes. A recalibration fitted on past data (or the meta-model)
   fixes the level. Ranking is where the algorithm adds value.

## Implementation

The `drift_factor` variant is now available as Mode 1+ / Mode 2+ in
`method/algorithm_plus.py` (tests in `tests/test_algorithm_plus.py`). For
Mode 2+ the same three fixes are applied to Mode 2. The history builder runs
both by default.

The first run of these scripts averaged over the market factor with 40
Gauss-Hermite points. That is about 0.005 off when N = 95, because the
integrand is almost a step. `variants.py` now uses the exact grid from
`algorithm_plus`. Re-run for the 12 industries: the numbers are the same to
two decimals, e.g. drift_factor Brier 0.165 and AUC 0.69.

## Limits

* Only Mode 1 and only 30/30/30 windows were tested. Mode 2 has the same
  sigma_hat construction, so the same fix should apply, but this is not tested.
* Cutoffs 20 days apart with 30-day horizons overlap, so no p-values are given.
* rho comes from the 30-day active window, which is a noisy estimate.
