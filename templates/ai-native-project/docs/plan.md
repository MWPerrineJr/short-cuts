# Plan: <short name> (from spec.md <commit SHA or date>)

Approved by: <name> on <YYYY-MM-DD>

## Files that change
- `src/<pkg>/data.py` (new): load and validate raw data
- `src/<pkg>/features.py` (new): feature pipeline
- `tests/test_features.py` (new)
- <…>

## Order of work
1. Data loading plus data contract tests.
2. Baseline model and metrics written to `reports/metrics.json`.
3. Candidate model(s) behind the same interface.
4. Evaluation report and model gate (`evals/check_thresholds.py`).
5. Packaging / app / report.

## Risks
- <e.g. target leakage through <feature>; mitigated by <test>>
- <e.g. class imbalance; handled by <stratified split + PR-AUC>>

## Alternatives considered and rejected
- <approach>: rejected because <reason>

## Proof (how we know each step works)
- `uv run pytest` green, including `test_no_future_leakage`
- `uv run python evals/check_thresholds.py` passes
- <plots / screenshots match target>

## Deviations log
| Date | What changed from the plan | Why |
|---|---|---|
| | | |
