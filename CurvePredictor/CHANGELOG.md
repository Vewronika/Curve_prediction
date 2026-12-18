# Change log (ML and software work with Claude, branch `ml_software`)

What was changed, why, and where to read more. Newest first. The algorithm and
Mode 3 work in the other chat (branch `alg_mode3`) is not listed here.

## 2026-12-19: log-probability fix when p* = 0

- **Bug.** When none of the 200 synthetic paths crosses the barrier, p* = 0 and
  the crash probability is 0. The rate I*(q) came out as 0 instead of
  infinity, so `log_crash_probability` = -N * I*(q) was 0, which means "certain".
- **Fix**, approved by the user: `find_rate_function_I` returns infinity when
  p* = 0, in `method/algorithm.py` and `method/algorithm_fast.py`. Modes 1+ and
  2+ use the fast version, so they are fixed too.
- **Effect, only for rows with p* = 0:** I_q 0 -> inf, log probability 0 -> -inf,
  `underflow_flag` False -> True. The crash probability stays 0, so scores,
  backtests and the ML models do not change. The Predictor Engine page now
  shows "inf" for the rate function in these cases.
- Tests: `tests/test_algorithm_fast.py`, class `NoCrossingPaths`.
- Not redone: the history tables in `artifacts/history` still hold the old
  `*_log_probability` and `*_I_q` values for p* = 0 rows. The app and the ML
  models do not read them. Only `research/algorithm_value/run_experiments.py`
  does, and it already treats p* = 0 rows separately and handles infinite values.
- Note for the colleague: "Log-probability bug when p* = 0" (Claude Docs).

## 2026-12-14: research on the algorithm and the meta-model

- `research/mode12_underestimation/`: why Modes 1 and 2 predict crash
  probabilities that are too low (idiosyncratic volatility, independent
  binomial tail, trend-estimation error).
- `method/algorithm_plus.py`: **Mode 1+ and Mode 2+**, with three fixes (total
  volatility, trend error in the synthetic paths, one-factor tail). Tests:
  `tests/test_algorithm_plus.py`. Explained for the colleague in the doc
  "Modes 1+ and 2+: mathematical changes to Modes 1 and 2".
- `research/meta_model_ablation/`: the meta-model with and without the
  algorithm modes. Adding the modes makes it slightly worse (Brier 0.1031 ->
  0.1055). Decision (user): keep all four modes in the app's meta-model.
- `research/algorithm_value/`: (A) algorithm internals instead of the
  probability give no gain; (B) on unfamiliar portfolio sizes (trained on
  N <= 12, tested on N = 25-95) the algorithm helps the meta-model
  (-0.0036 Brier).

## 2026-12-14: meta-model and ML models in the app

- `machine_learning/features.py`: scale-free features (for example `barrier_z`).
- `machine_learning/stacking.py`: walk-forward training over 5 time blocks.
  Base models: average rate, logistic regression, random forest, gradient
  boosting, small neural network, recalibrated algorithm. A small neural
  network (the meta-model) combines them.
- `train_models.py`: command-line training. The trained model is saved in
  `artifacts/ml/curvepredictor_models.joblib` (not in git).
- `application/model_comparison.py`, `application/trained_models.py`,
  `application/backtest.py`: the app's use of the trained models.
- Pages: Model Comparison and Model Lab rewritten; Predictor Engine shows
  Mode 1+ and the meta-model; Backtest offers the ML models; Home has a
  Backtest card.
- Speed: the comparison went from 4.6 s to 0.3 s (one thread for small inputs).
- Tests: `tests/test_stacking.py`, `tests/test_model_pages.py`,
  `tests/test_model_comparison_integration.py`.

## 2026-12-13: fast algorithm, history tables and backtest

- **Bug fix in `method/algorithm.py`** (approved by the user): in Mode 1 the
  drift was removed only from the last asset, because the `mu_hat` line sat
  outside the loop.
- `method/algorithm_fast.py`: numpy version of Modes 1 and 2, about 100 times
  faster, same results. Tests: `tests/test_algorithm_fast.py`.
- `machine_learning/history_dataset.py` and `build_history_dataset.py`: tables
  of algorithm predictions and real outcomes on historical data (Ken French
  industries and portfolios, ETFs). `data_acess/french_data.py` loads the
  French data.
- Backtest tab, the outcome card on the Predictor Engine page and the button
  from a run to its backtest. Committed in `0611db5`.
