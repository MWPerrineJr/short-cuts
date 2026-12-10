# Review instructions

Used by Claude when reviewing a PR in this repo. Findings inform the human
reviewer; they never approve or block on their own.

## Passes
Run four passes and tag each finding with its pass:

- **Bugs:** logic errors, broken edge cases, off-by-one dates, silent
  dtype or NA handling, wrong joins (row count changes after a merge).
- **Data and statistical validity:** target or temporal leakage, preprocessing
  fit outside the training fold, split that doesn't match deployment,
  metric that doesn't match the decision, results reported without a baseline
  or uncertainty, multiple comparisons, p-hacking, Simpson's paradox risks.
- **Security and privacy:** secrets in code or notebooks, PII in logs, outputs
  or committed data, unsafe deserialization (pickle from untrusted sources),
  prompt injection paths in LLM features.
- **Compliance:** the change matches `docs/spec.md` and `docs/plan.md`; any
  deviation is recorded in the plan's deviations log; `CLAUDE.md` is still
  accurate after this change.

## What Important means here
Reserve **Important** for findings that would produce a wrong number, a
misleading result, leak data or break a run. Style and naming are **Nits**.

## Cap the nits
Report at most five nits per review; summarize the rest as a count.

## Do not report
Notebook output cells, files under `data/`, `reports/figures/`, and anything
ruff or CI already enforces.
