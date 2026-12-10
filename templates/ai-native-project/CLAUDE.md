# <Project name>

<One line: what this project does and for whom.>

Global rules: @~/short-cuts/AGENTS.md
Project lifecycle: follow @PLAYBOOK.md. Current artifacts: @docs/intent.md, @docs/spec.md, @docs/plan.md

## Commands
- Setup: `uv sync` (R: `Rscript -e 'renv::restore()'`)
- Test: `uv run pytest -q` → healthy output ends with `N passed`
- Lint: `uv run ruff check . && uv run ruff format --check .` → `All checks passed!`
- Model gate: `uv run python evals/check_thresholds.py` → `PASS` on every line
- R tests (if any): `Rscript -e 'testthat::test_dir("tests/testthat")'`

## Verifying your work
Run Test, Lint and Model gate before reporting any task complete, and paste
the output. If a test fails, fix the code, not the test. Never skip, delete or
loosen a failing test or threshold without asking.

## Layout
- `data/raw/` immutable inputs (git-ignored, edit-protected by hook)
- `data/processed/` derived data, reproducible from code
- `src/<pkg>/` reusable code; `notebooks/` exploration only, numbered `NN_topic`
- `reports/` metrics.json, figures, model cards
- `evals/` thresholds and eval cases; `monitoring/` drift bands
- `docs/` intent, spec, plan; `lessons/` post-mortems

## Conventions
- Fix random seeds; log package versions with every reported metric.
- Never fit anything (scalers, encoders, imputers) on data outside the training fold.
- Report metrics with uncertainty (CI or fold spread) and versus the baseline.
- <Project-specific convention>

## Things Claude gets wrong
<!-- Twice is a rule: when Claude repeats a mistake, add the correction here. -->
- <e.g. uses a random split; this project needs a time-based split on `event_date`>
