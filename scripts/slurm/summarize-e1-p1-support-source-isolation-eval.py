#!/usr/bin/env python3
"""Summarize fixed-E1-exposure p1 support-source isolation."""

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
    parser.add_argument("--reference-run-dir", required=True, type=Path)
    parser.add_argument("--expected", default=24, type=int)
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
                "origin": "source-isolation",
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
                "heldout_strict_exact_accuracy": float(result["score"]["strict_exact_accuracy"]),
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

    with (args.reference_run_dir / "results/summary.tsv").open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["condition"] != "e2-narrow" or int(row["max_steps"]) not in (1000, 1800):
                continue
            rows.append(
                {
                    "origin": "prior-support-breadth-reference",
                    "run_id": row["run_id"],
                    "condition": row["condition"],
                    "seed": int(row["seed"]),
                    "max_steps": int(row["max_steps"]),
                    **{metric: float(row[metric]) for metric in METRICS},
                }
            )

    output_tsv = args.run_dir / "results/summary.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    seeds = sorted({row["seed"] for row in rows})
    by_key = {(row["condition"], row["max_steps"], row["seed"]): row for row in rows}
    conditions = ("e2-narrow", "e3-narrow", "e5-narrow", "broad-quarter-e1")
    groups = {
        f"{condition}/step-{steps}": {
            metric: mean_sem(
                [float(by_key[(condition, steps, seed)][metric]) for seed in seeds]
            )
            for metric in METRICS
        }
        for condition in conditions
        for steps in (1000, 1800)
    }
    pairs = (
        ("e3-narrow", "e2-narrow"),
        ("e5-narrow", "e2-narrow"),
        ("broad-quarter-e1", "e2-narrow"),
        ("broad-quarter-e1", "e3-narrow"),
        ("broad-quarter-e1", "e5-narrow"),
        ("e5-narrow", "e3-narrow"),
    )
    paired = {
        f"step-{steps}/{left}-minus-{right}": {
            metric: mean_sem(
                [
                    float(by_key[(left, steps, seed)][metric])
                    - float(by_key[(right, steps, seed)][metric])
                    for seed in seeds
                ]
            )
            for metric in METRICS
        }
        for steps in (1000, 1800)
        for left, right in pairs
    }
    payload = {
        "status": "completed",
        "competition_compatible": False,
        "new_run_count": len(run_ids),
        "reference_run_dir": str(args.reference_run_dir),
        "reference_condition": "e2-narrow",
        "training_seeds_per_cell": len(seeds),
        "groups": groups,
        "paired_source_deltas": paired,
        "summary_tsv": str(output_tsv),
    }
    (args.run_dir / "results/summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
