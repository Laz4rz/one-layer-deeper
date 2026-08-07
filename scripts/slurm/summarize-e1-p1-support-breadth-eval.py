#!/usr/bin/env python3
"""Summarize p1 E1 unique-support breadth and step comparisons."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


METRICS = (
    "heldout_strict_exact_accuracy",
    "test_strict_exact_accuracy",
    "ood_strict_exact_accuracy",
    "heldout_gidd_loss",
    "train_strict_exact_accuracy",
    "final_training_loss",
    "optimizer_steps",
    "training_examples_processed",
)


def mean_sem(values: list[float]) -> dict[str, Any]:
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "seed_std": std,
        "seed_sem": std / math.sqrt(len(values)),
        "values": values,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--expected", default=32, type=int)
    args = parser.parse_args()
    run_ids = [
        line
        for line in (args.run_dir / "configs/run-list.txt").read_text().splitlines()
        if line
    ]
    if len(run_ids) != args.expected:
        raise ValueError(f"expected {args.expected}, found {len(run_ids)}")

    rows: list[dict[str, Any]] = []
    for run_id in run_ids:
        if int((args.run_dir / "status/runs" / f"{run_id}.exit-code").read_text()) != 0:
            raise RuntimeError(run_id)
        result = json.loads((args.run_dir / "results" / f"{run_id}.json").read_text())
        config = result["run_config"]
        splits = result["splits"]
        original = result["original_training"]
        rows.append(
            {
                "run_id": run_id,
                "condition": config["SUPPORT_CONDITION"],
                "seed": int(config["TRAINING_SEED"]),
                "max_steps": int(config["MAX_STEPS"]),
                "optimizer_steps": int(original["completed_training_steps"]),
                "training_examples_processed": int(original["training_examples_processed"]),
                "final_training_loss": float(original["final_train_loss"]),
                "train_strict_exact_accuracy": float(
                    splits["train"]["sampling_validation"]["metrics"]
                    ["strict_exact_accuracy"]["mean"]
                ),
                "heldout_strict_exact_accuracy": float(
                    result["score"]["strict_exact_accuracy"]
                ),
                "test_strict_exact_accuracy": float(
                    splits["test"]["sampling_validation"]["metrics"]
                    ["strict_exact_accuracy"]["mean"]
                ),
                "ood_strict_exact_accuracy": float(
                    splits["ood"]["sampling_validation"]["metrics"]
                    ["strict_exact_accuracy"]["mean"]
                ),
                "heldout_gidd_loss": float(result["score"]["heldout_gidd_loss"]),
            }
        )
    output_tsv = args.run_dir / "results/summary.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    seeds = sorted({row["seed"] for row in rows})
    by_key = {
        (row["condition"], row["max_steps"], row["seed"]): row for row in rows
    }
    cells = sorted({(row["condition"], row["max_steps"]) for row in rows})
    groups = {
        f"{condition}/step-{steps}": {
            metric: mean_sem(
                [float(by_key[(condition, steps, seed)][metric]) for seed in seeds]
            )
            for metric in METRICS
        }
        for condition, steps in cells
    }
    support_deltas = {}
    for steps in (1000, 1800):
        for left, right in (
            ("e2-narrow", "e1-repeat"),
            ("broad", "e1-repeat"),
            ("broad", "e2-narrow"),
        ):
            support_deltas[f"step-{steps}/{left}-minus-{right}"] = {
                metric: mean_sem(
                    [
                        float(by_key[(left, steps, seed)][metric])
                        - float(by_key[(right, steps, seed)][metric])
                        for seed in seeds
                    ]
                )
                for metric in METRICS
            }
    step_deltas = {}
    for condition in ("e1-repeat", "e2-narrow", "broad"):
        base = min(steps for current, steps in cells if current == condition)
        for steps in sorted(
            steps for current, steps in cells if current == condition and steps != base
        ):
            step_deltas[f"{condition}/step-{steps}-minus-{base}"] = {
                metric: mean_sem(
                    [
                        float(by_key[(condition, steps, seed)][metric])
                        - float(by_key[(condition, base, seed)][metric])
                        for seed in seeds
                    ]
                )
                for metric in METRICS
            }
    payload = {
        "status": "completed",
        "competition_compatible": False,
        "run_count": len(rows),
        "training_seeds_per_cell": len(seeds),
        "groups": groups,
        "paired_support_deltas": support_deltas,
        "paired_step_deltas": step_deltas,
        "summary_tsv": str(output_tsv),
    }
    output_json = args.run_dir / "results/summary.json"
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
