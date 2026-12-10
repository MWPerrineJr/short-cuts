# AI-Native Project Playbook (Data Science edition)

A reusable outline for running any data science, ML or AI project as an
AI-native loop. Adapted from *The AI-Native SDLC Playbook* (Anthropic) and
generalized for solo or small-team work in Python and R.

> Reference document. Don't edit it per project. Track a project's progress in
> `CHECKLIST.md` instead.

---

## The idea in one paragraph

Writing code is no longer the slow part. The slow parts are deciding what to
build, checking it is right, and shipping it safely. So every stage ends by
**committing an artifact** (a markdown file or code plus its evidence) and the
next stage **starts by reading it**. The chain of commits is your audit trail:
what was asked, what was decided, what was built, and how you know it works.
You stay above the loop, making the judgment calls at each gate.

```
  intent.md ──► spec.md ──► plan.md ──► code + tests ──► PR + review ──► release
      ▲                                                                   │
      └──────────── lessons/ + new intent.md ◄── monitoring (bands) ◄─────┘
```

## The artifact chain

| Stage | You start from | You commit | Gate (who says "go") |
|---|---|---|---|
| 1. Plan | An idea, ticket, stakeholder ask or alert | `docs/intent.md` | You (or the stakeholder) accept the intent |
| 2. Design | `intent.md` | `docs/spec.md` | You accept the spec, after resolving flagged concerns |
| 3. Build | `spec.md` | `docs/plan.md`, then code + tests | You accept the plan before any code is written |
| 4. Test | The code | Test output, eval scores vs thresholds | Checks pass on their own, not by your say-so |
| 5. Deploy | A green branch | PR with review findings, release notes | Human approval on the PR; release gate for production |
| 6. Maintain | A running model or app | `monitoring/bands.yaml` alerts, `lessons/*.md`, new `intent.md` | You triage: fix now, schedule or dismiss |

Rules that hold across every stage:

1. **One source of truth per artifact.** If a ticket in Jira or a Notion page
   already owns the record, either make the repo the source of truth or link
   the two (record ID in the markdown, commit SHA in the ticket).
2. **Advisory vs deterministic controls.** A skill or a CLAUDE.md line makes
   a mistake rare. A hook, a test or a CI check makes it close to impossible.
   Anything that must always hold gets the deterministic version.
3. **Twice is a rule.** When Claude makes the same mistake twice, the fix goes
   into `CLAUDE.md` (or a skill, if it is a reusable standard).
4. **The agent acts up to the gate, never past it.** It can open a PR; it
   cannot merge to `main` or deploy to production on its own.

---

## Stage 1: Plan, capture the intent

**Goal:** turn a vague ask into a short, version-controlled problem statement
in the originator's own words, before anyone touches data.

**Steps**

1. Describe the problem to Claude in plain language: what can't be done
   today, who is affected, what better looks like, what is out of scope.
2. Brainstorm until it is concrete. Have Claude ask the analyst questions:
   who is the decision maker, what decision will this change, what is the
   unit of analysis, what data might exist, what does success look like.
3. Ask Claude to write it up with `docs/intent.md` (template provided).
4. Correct anything Claude misunderstood. This is the cheapest place to fix
   a misunderstanding.
5. Commit `intent.md`. The commit author and timestamp are the record.

**Data science questions to settle here**

- Is this a **prediction**, **inference/causal**, **description** or
  **generation** problem? They need different designs, and mixing them up is
  the most common source of rework.
- What **action** will someone take with the output, and what is the cost of
  a wrong answer in each direction (false positive vs false negative)?
- What is the **current baseline** (rule of thumb, existing model, or "do
  nothing")? Every result will be judged against it.

**Done when:** `intent.md` is committed with status `accepted`.

**Measure:** time from first conversation to committed intent (hours, not
weeks); share of intents that survive to a spec.

---

## Stage 2: Design, requirements and design in one session

**Goal:** a spec you could hand to someone else to plan against, with risks
and policy conflicts flagged up front.

**Steps**

1. Open a session with your skills available (for example
   `ds-modeling-standards`) and point Claude at `docs/intent.md`.
2. Use the prompt below. Run it by hand first; once it stabilizes, save it as
   a slash command or skill.
3. Review the spec against the intent. Does it solve the stated problem? Are
   the intent's open questions answered or carried forward?
4. Work through the **flagged concerns first**. These are the points an
   analyst would have escalated (data access, privacy, label quality,
   leakage risk, metric disagreements).
5. Commit `spec.md` next to `intent.md`. The pair records what was asked for
   and what was decided.
6. Decide whether to proceed. Higher-risk work (personal data, regulated
   decisions, anything customer-facing) gets a second pair of eyes.

**Design prompt**

```text
Read docs/intent.md and produce a requirements and design spec for this
project. Apply the skills available to you (modeling standards, data
handling, house style). Write it to docs/spec.md using the template there.
Cover: data sources and grain, target/outcome definition, evaluation design
(split strategy, primary metric, baseline, acceptance threshold), candidate
approaches, constraints, and deliverables. List areas of concern explicitly,
especially leakage risks, data you cannot verify, and conflicting goals.
```

**Data science must-haves in the spec**

- Target definition, observation window and prediction point (when would
  this be run, and what is known at that moment?).
- **Split strategy that matches deployment** (time-based for anything that
  forecasts; grouped by entity when rows share an entity).
- One **primary metric** tied to the decision, plus guardrail metrics
  (calibration, fairness slices, latency, cost per call for LLM work).
- The **baseline** and the **acceptance threshold** to beat it by.

**Done when:** `spec.md` committed, concerns resolved or explicitly accepted.

**Measure:** time from intent commit to spec commit; spec edits made after
build starts (rework).

---

## Stage 3: Build, plan first then implement

### 3a. Plan mode by default

1. Start Claude Code in **plan mode** (Shift+Tab, or `claude --permission-mode plan`).
2. Give it `intent.md` and `spec.md`. Ask for a plan that names the files that
   change, the order of work, and the tests or checks that prove each step.
3. Interrogate it: what could this break, what is the riskiest step, what
   alternatives did you reject and why, where could leakage creep in?
4. Iterate until someone who never saw the conversation could build it from
   the plan alone.
5. Commit the plan as `docs/plan.md`, then let Claude implement.
6. If implementation departs from the plan, update `plan.md` in the same
   commit.

Once `CLAUDE.md`, skills, hooks and tests are in place, routine work (tight
spec, small blast radius, good test coverage) can run in **auto mode**, and
your review shifts from watching edits to reviewing the finished artifacts.

### 3b. CLAUDE.md, the project's working memory

1. Run `/init`, then cut the result down to what a new collaborator needs on
   day one: commands, conventions, layout, and the things Claude gets wrong.
2. Keep it under a page and commit it. The template imports your global
   `AGENTS.md` so you only write project differences.

### 3c. Skills for standards you want applied every time

1. Pick one standard you apply inconsistently today (leakage checks, plot
   style, SQL conventions, model card format).
2. Write it as `.claude/skills/<name>/SKILL.md` (example provided).
3. Test that it triggers by asking for the relevant task in several ways.
4. Back anything non-negotiable with a hook or a test.

### 3d. Hooks as build-time guardrails

Provided in `.claude/settings.json`:

- **Protect raw data and secrets:** blocks edits to `data/raw/**` and `.env*`.
- **Lock tests during a fix:** while `.claude/LOCK_TESTS` exists, Claude
  cannot edit `tests/`, so it must fix the code, not the check.
- **Auto-format:** runs `ruff format` / `ruff check --fix` on edited Python
  files (and `styler` on R files if installed).

Keep build hooks fast and scoped to the changed file. Heavy checks (full test
suite, model training) belong at commit or PR time.

### 3e. Parallel sessions and subagents

- Split independent work (for example: feature pipeline vs dashboard vs
  evaluation report) into separate git worktrees:
  `claude --worktree feature-pipeline`. Two or three at once is plenty; stop
  adding when your review can't keep up.
- Turn recurring jobs into subagents in `.claude/agents/`. The template ships
  a `verifier` that runs the checks with a fresh context and reports, without
  fixing anything.

**Done when:** code merged to a branch matches `plan.md` and the Stage 4
checks pass.

**Measure:** share of changes that pass on the first implementation pass;
rework cycles per change; repeat mistakes that `CLAUDE.md` should have caught.

---

## Stage 4: Test, give Claude a feedback loop

**Goal:** every session checks its own work before you see it.

### 4a. The feedback loop

1. Wrap each check in one command that exits non-zero on failure
   (`uv run pytest`, `uv run ruff check .`, `Rscript -e 'testthat::test_dir("tests")'`).
2. List those commands, with what healthy output looks like, in `CLAUDE.md`.
3. State quantified targets so Claude can check without asking: "AUC on the
   holdout ≥ 0.78 and ≥ 0.03 above the baseline", "all tests in
   `tests/test_features.py` pass", "the chart matches the attached mock".
4. **Bug fixes start with a failing test.** Ask Claude to reproduce the bug as
   a test, confirm it fails for the expected reason, commit it, create
   `.claude/LOCK_TESTS`, then ask for the fix.
5. For visual work (plots, dashboards, apps), give Claude a screenshot or
   browser tool and the target image, and let it iterate.
6. "Done" means the checks ran and the output is pasted.

### 4b. Data and model checks (the DS feedback loop)

Code tests are not enough for data work. Add:

- **Data contracts:** schema, ranges, null rates and row counts asserted in
  tests (pandera, great_expectations, `pointblank` / `validate` in R).
- **Leakage tests:** no feature computed after the prediction point; no entity
  in both train and test when splitting by group.
- **Model gate:** `evals/check_thresholds.py` compares `reports/metrics.json`
  with `evals/thresholds.yaml` and fails if the model misses the threshold or
  doesn't beat the baseline.

### 4c. Continuous evals (for LLM and agent work)

1. Collect 20 to 50 real examples with accepted outputs into `evals/cases/`.
2. Each case is the input plus the checks that define "acceptable".
3. Run the suite on a schedule and on any change to prompts, `CLAUDE.md`,
   skills, hooks or the model version.
4. A change that drops the pass rate gets reviewed before it merges.
5. Every production incident becomes a new eval case.

**Done when:** all checks green, evidence pasted in the session or PR.

**Measure:** first-pass CI success rate; eval pass rate over time; regressions
caught in CI vs found in production.

---

## Stage 5: Deploy, review and release behind gates

### 5a. AI in the PR review loop

1. `REVIEW.md` at the repo root defines the review passes: bugs, data and
   statistical validity, security and privacy, and compliance with
   `spec.md` and `plan.md`.
2. Have Claude review every PR (`/code-review`, the Claude GitHub app, or
   `claude-code-action` in CI). Findings inform you; they never approve.
3. Tag `@claude` on a review comment to have it address the comment and push.
4. When a review flags the same mistake twice, add it to `CLAUDE.md`.

### 5b. Approval gates as hooks

List the approvals that must survive (deploy to production, pushing a model
to a registry, writing to a shared database) and express each one as a
`PreToolUse` hook that blocks with a clear reason. A block should say how
to get approval.

### 5c. CI/CD

1. Start with read-only judgment steps in CI: triage a failed run, draft the
   changelog or the model card.
2. Add write steps only through PRs; the agent never pushes to `main`.
3. Tier autonomy by environment: dev deploys freely, staging is semi-gated,
   production needs your explicit approval.
4. Rehearse rollback (previous model version, previous app release) until it
   is one command.

**Done when:** PR approved by a human, released, rollback path known.

**Measure:** time to first review; defects caught before merge vs after;
DORA metrics if this ships continuously.

---

## Stage 6: Maintain, close the loop

**Goal:** monitoring finds problems and turns them into new `intent.md` files
without you having to notice first.

1. Pick one metric with a stable baseline: prediction drift (PSI), live
   accuracy once labels arrive, data volume or null rate, LLM eval pass rate,
   latency or cost per request.
2. Detection stays **deterministic**: `monitoring/detect.py` computes a
   rolling mean and standard deviation and applies tiered bands from
   `monitoring/bands.yaml`. No model is involved in deciding there is a
   problem.
3. Response tiers: 1σ log only; 2σ invoke Claude read-only to diagnose;
   3σ Claude may propose a fix as a PR or trigger a pre-approved runbook
   (for example, roll back to the previous model).
4. Claude writes its diagnosis as a new `docs/intent.md` (Stage 1 format), so
   it re-enters the loop.
5. You triage: fix now, schedule or dismiss. Dismissals tune the bands.
6. When a fix ships, add an eval or test for it and a note in `lessons/`.

**Done when:** the project is either retired or its monitoring is running and
someone owns the triage queue.

**Measure:** time from breach to intent in the queue; share of findings that
become merged fixes; repeat incidents of the same class.

---

## Adopting this gradually

You don't need all of it on day one. A sensible order:

1. **Every project:** `intent.md`, `spec.md`, `plan.md`, `CLAUDE.md`, one
   command for tests. These cost minutes and save the most rework.
2. **Once code exists:** hooks, the verifier subagent, the model gate.
3. **When it ships:** `REVIEW.md`, PR review, approval gates, CI.
4. **When it runs in production:** monitoring bands, lessons, eval suite.

Plays with no prerequisites (start anywhere): intent.md, CLAUDE.md, skills,
the feedback loop, hooks as gates.
