# Project checklist: <project name>

Copy of the playbook gates for this project. Tick items as you go and commit
this file with the artifacts. Details for each step are in `PLAYBOOK.md`.

Started: <YYYY-MM-DD> · Owner: <name> · Source-of-truth for tickets: <repo | Jira | Notion | none>

## Setup (once per project)

- [ ] Template copied in (`install.sh`) and placeholders filled in `CLAUDE.md`
- [ ] Global `AGENTS.md` imported by `CLAUDE.md` (or overrides noted)
- [ ] Environment created (`uv sync` / `renv::restore()`), one-command test run works
- [ ] `data/raw/` is git-ignored and protected by the hook
- [ ] `.env.example` lists every secret the project needs (no real values)

## Stage 1: Plan

- [ ] Problem described to Claude in plain language and brainstormed
- [ ] Problem type named: prediction / causal / descriptive / generative
- [ ] Decision, decision maker and cost of errors written down
- [ ] Current baseline identified
- [ ] `docs/intent.md` written, corrected and committed
- [ ] Intent accepted (status: accepted)

## Stage 2: Design

- [ ] Spec produced from `intent.md` with skills loaded
- [ ] Target, prediction point and observation window defined
- [ ] Split strategy matches how the model will be used
- [ ] Primary metric, guardrail metrics, baseline and threshold set
- [ ] `evals/thresholds.yaml` filled from the spec
- [ ] Flagged concerns resolved or explicitly accepted
- [ ] `docs/spec.md` committed; go / no-go decided

## Stage 3: Build

- [ ] Plan made in plan mode, interrogated (risks, leakage, alternatives)
- [ ] `docs/plan.md` committed before implementation
- [ ] `CLAUDE.md` trimmed to one page; commands verified
- [ ] Any repeated mistake added to `CLAUDE.md` ("twice is a rule")
- [ ] Independent tasks split into worktrees (if useful)
- [ ] `plan.md` updated wherever implementation departed from it

## Stage 4: Test

- [ ] Unit tests for feature and transform code
- [ ] Data contract checks (schema, ranges, nulls, row counts)
- [ ] Leakage checks (time and entity)
- [ ] Bug fixes started from a failing test with `.claude/LOCK_TESTS` on
- [ ] Model gate passes: `uv run python evals/check_thresholds.py`
- [ ] LLM / agent work: eval cases in `evals/cases/` and pass rate recorded
- [ ] `verifier` subagent run before calling the work done

## Stage 5: Deploy

- [ ] `REVIEW.md` tailored; Claude review run on the PR
- [ ] Important findings fixed; repeat findings added to `CLAUDE.md`
- [ ] Human approved the PR
- [ ] Model card / README / changelog updated
- [ ] Release gate respected (no production push without approval)
- [ ] Rollback tested (previous model or release restorable in one command)

## Stage 6: Maintain

- [ ] Monitoring metric chosen and `monitoring/bands.yaml` configured
- [ ] `monitoring/detect.py` scheduled (cron / GitHub Actions)
- [ ] Triage owner named
- [ ] Incidents written up in `lessons/` and turned into evals or tests
- [ ] New intents from monitoring fed back to Stage 1

## Decisions log

| Date | Decision | Why | Artifact / commit |
|---|---|---|---|
| | | | |
