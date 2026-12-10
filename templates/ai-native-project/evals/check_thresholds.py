"""Model gate: compare reported metrics with the thresholds in the spec.

Usage:
    uv run python evals/check_thresholds.py [--config evals/thresholds.yaml]

Exits 0 when every rule passes and 1 otherwise, so it works as a CI step, a
pre-merge check, or a feedback loop Claude can run on its own.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("PyYAML is required: uv add --dev pyyaml")


def check_rule(rule: dict, model: dict, baseline: dict) -> tuple[bool, str]:
    """Check one rule and return (passed, message)."""
    name = rule["metric"]
    if name not in model:
        return False, f"FAIL {name}: missing from model metrics"
    value = float(model[name])
    higher = rule.get("direction", "higher") == "higher"
    problems = []

    if "min" in rule and value < rule["min"]:
        problems.append(f"{value:.4f} < min {rule['min']}")
    if "max" in rule and value > rule["max"]:
        problems.append(f"{value:.4f} > max {rule['max']}")

    margin = rule.get("beat_baseline_by")
    if margin is not None:
        if name not in baseline:
            problems.append("baseline value missing")
        else:
            base = float(baseline[name])
            gain = value - base if higher else base - value
            if gain < margin:
                problems.append(
                    f"beats baseline {base:.4f} by {gain:.4f}, needs {margin}"
                )

    if problems:
        return False, f"FAIL {name}: " + "; ".join(problems)
    return True, f"PASS {name}: {value:.4f}"


def main(argv: list[str] | None = None) -> int:
    """Run every rule in the config and print one line per rule."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="evals/thresholds.yaml")
    args = parser.parse_args(argv)

    config = yaml.safe_load(Path(args.config).read_text())
    metrics_path = Path(config.get("metrics_file", "reports/metrics.json"))
    if not metrics_path.exists():
        print(f"FAIL: {metrics_path} not found. Run training/evaluation first.")
        return 1

    metrics = json.loads(metrics_path.read_text())
    model = metrics.get("model", metrics)
    baseline = metrics.get("baseline", {})

    results = [check_rule(r, model, baseline) for r in config.get("rules", [])]
    for _, message in results:
        print(message)
    return 0 if all(ok for ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
