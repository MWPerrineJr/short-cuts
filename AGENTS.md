# Global agent instructions

## Working together
- For anything beyond a small fix, outline the plan first and wait for approval.
- Ask before deleting files, changing more than 3 files at once, or touching anything outside the project folder.
- Never push, publish, or send anything externally without explicit approval.
- If requirements are ambiguous, ask one clear question instead of guessing.
- When finished, summarize what changed and how you verified it.
- If instructions conflict (global vs. project instructions file, instructions vs. existing code conventions, or my request vs. either file), stop and ask which to follow. State both rules and where each comes from.
- If a project intentionally overrides a global rule, the project instructions file will say so explicitly; follow it without asking.
- Ask before running anything slow or costly: model training over a few minutes, paid API calls in loops, or large downloads. Test on a small sample first.

## Explanations
- When using a technique, library feature, or pattern I may not know, explain the *why* in 1–2 sentences.

## Tooling
- Python: use `uv` as the package manager.
  - Always `uv run xxx`, never `python3 xxx`.
  - Always `uv add xxx`, never `pip install xxx`.
  - Dev tools (ruff, pytest) go in dev dependencies: `uv add --dev xxx`.
- R: use `renv` for package management; record changes with `renv::snapshot()`.
- Do not upgrade or remove existing dependencies without asking.

## Code standards

### Principles
- Simple beats clever. Write the most straightforward solution that works.
- Readability first: code should be understandable without explanation.
- Do not add classes, abstractions, or dependencies until there is a clear, present need.

### Python
- Follow PEP 8 as configured in `pyproject.toml` (ruff is the source of truth).
- Before finishing, run `uv run ruff check --fix` and `uv run ruff format`, and resolve any remaining issues. Do not disable rules with `# noqa` without explaining why.
- Add type hints to all function signatures.
- Write NumPy-style docstrings for public functions.
- Prefer the standard library, then pandas/NumPy/scikit-learn, before adding new packages.

### R
- Follow the tidyverse style guide.
- Format with `styler` and check with `lintr` before finishing.
- Prefer tidyverse functions over base R loops.

### Naming
- Use descriptive names: `customer_churn_rate`, not `ccr`, `df2`, or `temp`.
- Functions are verbs (`load_sales_data`); variables are nouns (`monthly_revenue`).
- Constants in UPPER_SNAKE_CASE at the top of the file.

### Functions
- One function, one job. If it needs "and" to describe it, split it.
- Aim for functions under ~30 lines.
- Avoid deep nesting; return early instead.

### Data science practices
- Use vectorized pandas/NumPy operations instead of Python loops.
- No hardcoded file paths: use `pathlib` and a config or constants section.
- No magic numbers: name thresholds and parameters.
- Set `random_state` (or `set.seed()` in R) for anything stochastic.
- Do not modify raw data in place; write cleaned data to a new file or variable.
- In `src/` code, validate inputs with explicit exceptions (`raise ValueError(...)`), not `assert`; asserts are for notebooks and tests only.
- Inspect data with `.head()`, `.info()`, or samples; never print full datasets.

### Comments
- Explain *why*, not *what*. The code should already show what it does.
- Remove commented-out code and debug prints before finishing.
- In `src/` code, use the `logging` module instead of `print()`; prints are fine in notebooks.

## Testing and verification
- Write tests with `pytest`; run them with `uv run pytest`.
- Add or update tests for any new or changed function.
- Run the code (or tests) before saying a task is done. Never claim something works without running it.

## Notebooks
- Keep reusable logic in `.py` modules under `src/`; notebooks import and call it.
- Notebooks must run top to bottom after "Restart & Run All".
- One clear purpose per notebook, with a markdown cell at the top stating it.
- After each major transformation, add `assert` checks on the result (shape, no unexpected nulls, value ranges, unique keys), e.g. `assert df["customer_id"].is_unique`.
- Include a short message on non-obvious asserts: `assert df["age"].between(0, 120).all(), "age out of range"`.

## Project layout
- `data/raw/` (never modified), `data/processed/`, `notebooks/`, `src/`, `tests/`.

## Secrets
- Never hardcode API keys, tokens, or passwords. Load them from `.env` with `python-dotenv`.
- Keep `.env` in `.gitignore`; provide a `.env.example` with placeholder values.
- Do not output or log personal data (names, emails, account numbers) beyond what the task needs.

## Git
- Small, focused commits with clear messages (imperative: "Add churn feature pipeline").
- Never commit data files, `.env`, or model artifacts unless asked.

## README
- Keep it short: a reader should understand the project and run it in under 2 minutes.
- Include only these sections, in this order:
  1. **Title + one-sentence summary** of what the project does and for whom.
  2. **Quick start**: the minimum commands to install and run (`uv sync`, `uv run ...`).
  3. **Usage**: one short example (command or code snippet) with expected output.
  4. **Project structure**: only if non-obvious; one line per folder.
  5. **Configuration**: required environment variables, pointing to `.env.example`.
- Optional, only when relevant: **Results** (key metrics or a screenshot) for data science/portfolio projects.
- No badges, long background, tables of contents, or restated code comments.
- Link to other docs instead of duplicating them.
- Update the README in the same change whenever setup steps, commands, or config change.
## Default Tech Stack
Applies to every project unless the project's own AGENTS.md overrides it.

### Language & environment
- Python first; R only when asked, after the Python version works
- Env/deps: `uv` (pyproject.toml + uv.lock). Never pip-install into the global env
- Lint/format: `ruff` (PEP 8)
- Secrets in `.env` (gitignored); load with python-dotenv; never hardcode keys

### Testing
- `pytest` for all tests, in `tests/`, files named `test_*.py`
- Run with `uv run pytest`; add tests alongside new functions

### Data & ML
- DataFrames: pandas (default), Polars for large data
- ML: scikit-learn; plotting: matplotlib
- Notebooks: VS Code Jupyter / Interactive Window

### Apps & AI
- UI: Streamlit (dashboards), Gradio (chat/demos)
- LLM orchestration: LangChain family
- No default LLM provider; ask which one before wiring one in
- Vector store: Supabase + pgvector
- Workflow automation: n8n when low-code fits

### Machine
- macOS, zsh, VS Code (also Cursor)

### Tool conflicts (these win over any plugin defaults)
- Env manager is always `uv`; never bootstrap pixi, poetry, or conda
- Experiment tracking: MLflow (skore reports OK for evaluation only)
- Pipelines: plain sklearn Pipeline/ColumnTransformer unless I ask for skrub
