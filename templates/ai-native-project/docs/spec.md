# Spec: <short name>

From: docs/intent.md (<commit SHA or date>) · Author: <name> · Status: draft | accepted
Skills applied: <e.g. ds-modeling-standards v1>

## Summary
<Two or three sentences: what will be built and how success is judged.>

## Data
| Source | Grain (one row = …) | Time range | Owner / access | Known issues |
|---|---|---|---|---|
| | | | | |

- Joins and keys: <…>
- PII / sensitive fields and how they are handled: <…>

## Target and timing
- Target / outcome definition: <exact definition, including edge cases>
- Prediction point: <when the model runs and what is known at that moment>
- Observation window: <period used to build features>
- Label window: <period over which the outcome is observed>

## Evaluation design
- Split strategy: <time-based / grouped by entity / stratified random, and why it matches deployment>
- Primary metric: <metric> because <link to the decision and error costs>
- Guardrail metrics: <calibration, fairness slices, latency, cost per call, …>
- Baseline: <what and its score>
- Acceptance threshold: <primary metric ≥ X and ≥ Y above baseline> (copy into evals/thresholds.yaml)
- Uncertainty: <bootstrap CI, CV folds, or repeated seeds>

## Approach
- Candidate methods, simplest first: <baseline → linear/GLM → tree ensemble → …>
- For causal work: identification strategy and assumptions (<DAG, confounders, design>)
- For LLM work: model, prompt strategy, retrieval, eval set

## Deliverables
<Notebook / report / package / API / dashboard / model artifact, and where each lives.>

## Requirements
- Functional: <…>
- Non-functional: reproducible from a clean checkout with one command; seeds fixed; <runtime / cost limits>

## Areas of concern (resolve before build)
| Concern | Why it matters | Owner | Resolution |
|---|---|---|---|
| Leakage risk: <…> | | | |
| | | | |

## Open questions carried from intent.md
- <question> → <answer or still open>
