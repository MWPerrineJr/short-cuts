# Project: <name>
Inherits the global AGENTS.md (~/short-cuts/AGENTS.md). Only differences are listed here.

## Overrides global
<!-- Name what you are replacing, e.g. "Overrides global: use pip + requirements.txt, not uv (deploys to HF Spaces)" -->
- <override 1>
- <LLM provider for this project: e.g. OpenAI, model name>

## Project-specific
- Entry point: `<app.py>`
- Data lives in `data/` (never commit raw data)
- Run: `uv run <command>`
- Test: `uv run pytest`
