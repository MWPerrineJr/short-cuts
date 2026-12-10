---
name: ds-modeling-standards
description: Apply Michael's data science modeling standards. Use whenever designing a spec, splitting data, building features, training or evaluating a model, or reporting model results in Python or R.
---
# Data science modeling standards

When you design, build or evaluate a model:

1. **Frame first.** State the problem type (prediction, causal, descriptive,
   generative). Do not answer a causal question with a predictive model's
   feature importances.
2. **Split like deployment.** Time-based split for anything that forecasts or
   scores future events; `GroupKFold` / grouped splits when rows share an
   entity; stratify on the target for imbalanced classification. Hold out a
   final test set that is touched once.
3. **No leakage.** Every transform that learns from data (scaling, encoding,
   imputation, feature selection, target encoding) lives inside a
   `sklearn.pipeline.Pipeline` / `tidymodels` recipe and is fit on the
   training fold only. No feature may use information from after the
   prediction point.
4. **Baseline first.** Fit a trivial baseline (majority class, last value,
   mean, or the current business rule) and a simple model (logistic/linear
   regression) before anything complex. Report every model against it.
5. **Metric matches the decision.** Choose the primary metric from the cost of
   errors in `docs/intent.md` (PR-AUC for rare positives, calibration/Brier
   when probabilities drive decisions, MAE vs RMSE by whether large errors
   matter more). Add guardrails: calibration, subgroup slices, latency or cost.
6. **Quantify uncertainty.** Report CV fold spread or bootstrap 95% CIs, never
   a single point estimate.
7. **Reproducible.** Fix seeds, write metrics to `reports/metrics.json` with
   the git SHA and package versions, and make the whole run one command.
8. **Explain responsibly.** Use permutation importance or SHAP on held-out
   data, and say plainly that importance is not causation.

Before reporting results, run `uv run python evals/check_thresholds.py` and
include its output.
