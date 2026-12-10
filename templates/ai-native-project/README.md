# AI-native project template

A copy-in kit that runs any data science, ML or AI project as the six-stage
AI-native loop from *The AI-Native SDLC Playbook* (`../../ai-native playbook.pdf`),
adapted for Python and R work.

## Use it in a new or existing project

```bash
~/short-cuts/templates/ai-native-project/install.sh ~/path/to/my-project
```

It copies everything below into the project (the template's `claude/` folder
lands as `.claude/`, where Claude Code reads it), never overwrites an existing file,
creates `data/raw`, `data/processed`, `reports/figures` and `notebooks`, and adds
the data and secrets paths to `.gitignore`. Then open `CLAUDE.md` and
`CHECKLIST.md`, fill the placeholders, and start Stage 1.

To use it without copying (for example in a Claude.ai project), upload
`PLAYBOOK.md`, `CHECKLIST.md` and the three files in `docs/`.

## What's inside

| File | Stage | Purpose |
|---|---|---|
| `PLAYBOOK.md` | All | The outline: what each stage does, steps, done-when, how to measure it |
| `CHECKLIST.md` | All | Per-project tracker with every gate as a checkbox, plus a decisions log |
| `docs/intent.md` | 1 Plan | Problem, decision, baseline, cost of errors, constraints |
| `docs/spec.md` | 2 Design | Data, target and timing, evaluation design, thresholds, concerns |
| `docs/plan.md` | 3 Build | Files that change, order of work, risks, proof, deviations |
| `CLAUDE.md` | 3 Build | Project memory for Claude; imports your global `AGENTS.md` |
| `claude/skills/ds-modeling-standards/` | 2-4 | Splitting, leakage, baselines, metrics, uncertainty |
| `claude/agents/verifier.md` | 3-4 | Fresh-context subagent that runs the checks and reports only |
| `claude/settings.json` + `claude/hooks/` | 3-5 | Protects `data/raw` and `.env`, locks tests during fixes, auto-formats |
| `evals/thresholds.yaml` + `check_thresholds.py` | 4 Test | Model gate: fails unless metrics meet the spec and beat the baseline |
| `evals/cases/` | 4 Test | Eval cases for LLM and agent work |
| `REVIEW.md` | 5 Deploy | PR review passes, including data and statistical validity |
| `monitoring/bands.yaml` + `detect.py` | 6 Maintain | Deterministic drift bands; a breach writes a draft intent |
| `lessons/` | 6 Maintain | Post-mortem template that feeds future investigations |

## Quick reference

- **Lock tests while fixing a bug:** `touch .claude/LOCK_TESTS`, ask Claude for
  the fix, then `rm .claude/LOCK_TESTS`.
- **Model gate:** `uv run python evals/check_thresholds.py` (needs
  `reports/metrics.json` with `model` and `baseline` blocks; `uv add --dev pyyaml`).
- **Monitoring:** `uv run python monitoring/detect.py --write-intent`; the exit
  code is the tier (0-3).
- **Hooks need** `python3` on the PATH; formatting uses `uv run ruff` and, for
  R files, `styler` if installed.
