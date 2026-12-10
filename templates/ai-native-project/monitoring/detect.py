"""Deterministic control-band detector for one metric (Stage 6: Maintain).

Usage:
    uv run python monitoring/detect.py [--config monitoring/bands.yaml] [--write-intent]

Reads a timestamp,value CSV, builds a rolling baseline (mean and standard
deviation over the previous `baseline_window` points), applies Western
Electric rules to the most recent points, and reports the highest tier hit:

    0 ok · 1 log (1σ) · 2 diagnose (2σ) · 3 propose (3σ)

The result is written to monitoring/last_breach.json. With --write-intent, a
tier 2+ breach also writes a draft intent to docs/intents/ so the finding
re-enters the loop at Stage 1. The exit code is the tier, so a scheduler can
branch on it (for example, invoke Claude read-only when the code is 2).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("PyYAML is required: uv add --dev pyyaml")

TIER_NAMES = {0: "ok", 1: "1sigma", 2: "2sigma", 3: "3sigma"}


def load_series(path: Path) -> list[tuple[str, float]]:
    """Load (timestamp, value) pairs from a CSV with a header row."""
    with path.open(newline="") as f:
        return [(row["timestamp"], float(row["value"])) for row in csv.DictReader(f)]


def western_electric_tier(z: list[float]) -> tuple[int, str]:
    """Return (tier, rule) for the latest z-scores, most severe rule first.

    ``z`` holds the recent z-scores, oldest first, latest last.
    """

    def same_side(values: list[float], k: float, need: int) -> bool:
        return sum(v > k for v in values) >= need or sum(v < -k for v in values) >= need

    if abs(z[-1]) > 3:
        return 3, "1 point beyond 3σ"
    if len(z) >= 3 and same_side(z[-3:], 2, 2) and abs(z[-1]) > 2:
        return 2, "2 of 3 points beyond 2σ on one side"
    if len(z) >= 8 and (all(v > 0 for v in z[-8:]) or all(v < 0 for v in z[-8:])):
        return 2, "8 points in a row on one side of the mean (drift)"
    if len(z) >= 5 and same_side(z[-5:], 1, 4) and abs(z[-1]) > 1:
        return 1, "4 of 5 points beyond 1σ on one side"
    if abs(z[-1]) > 1:
        return 1, "latest point beyond 1σ"
    return 0, "within band"


def detect(series: list[tuple[str, float]], window: int) -> dict:
    """Score the most recent points against a rolling baseline before them."""
    if len(series) < window + 1:
        msg = f"need at least {window + 1} points, got {len(series)}"
        raise ValueError(msg)
    values = [v for _, v in series]
    recent = min(8, len(values) - window)
    zs = []
    for i in range(len(values) - recent, len(values)):
        base = values[i - window : i]
        mu, sd = statistics.fmean(base), statistics.stdev(base)
        zs.append((values[i] - mu) / sd if sd > 0 else 0.0)
    tier, rule = western_electric_tier(zs)
    latest_base = values[-window - 1 : -1]
    return {
        "timestamp": series[-1][0],
        "value": values[-1],
        "baseline_mean": statistics.fmean(latest_base),
        "baseline_std": statistics.stdev(latest_base),
        "z": round(zs[-1], 3),
        "tier": tier,
        "tier_name": TIER_NAMES[tier],
        "rule": rule,
    }


def write_intent(result: dict, metric: str, action: str) -> Path:
    """Write a draft intent for the breach so it re-enters Stage 1."""
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    path = Path("docs/intents") / f"{today}-{metric}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"# Intent: investigate {metric} breach\n\n"
        f"Author: monitoring/detect.py · Date: {today} · Status: draft\n"
        f"Source: monitoring alert {result['tier_name']} ({result['rule']})\n\n"
        "## Problem\n"
        f"{metric} was {result['value']:.4g} at {result['timestamp']}, "
        f"z = {result['z']} against a baseline of "
        f"{result['baseline_mean']:.4g} ± {result['baseline_std']:.4g}.\n\n"
        f"## Allowed response\n{action}\n\n"
        "## Diagnosis\n<Claude or on-call fills this in>\n\n"
        "## Proposed outcome\n<fix now | schedule | dismiss and tune the band>\n\n"
        "## Open questions\n- <question>\n",
    )
    return path


def main(argv: list[str] | None = None) -> int:
    """Run detection and return the tier as the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="monitoring/bands.yaml")
    parser.add_argument("--write-intent", action="store_true")
    args = parser.parse_args(argv)

    config = yaml.safe_load(Path(args.config).read_text())
    series = load_series(Path(config["data_file"]))
    result = detect(series, int(config.get("baseline_window", 30)))
    result["metric"] = config["metric"]

    out = Path("monitoring/last_breach.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))

    if result["tier"] >= 2 and args.write_intent:
        action = config.get("tiers", {}).get(result["tier_name"], {}).get("action", "")
        path = write_intent(result, config["metric"], action)
        print(f"Draft intent written to {path}")
    return result["tier"]


if __name__ == "__main__":
    sys.exit(main())
