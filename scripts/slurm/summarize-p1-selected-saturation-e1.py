#!/usr/bin/env python3
"""Summarize replicated p1 inference-budget saturation curves."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


METRICS = (
    "strict_exact_accuracy",
    "official_exact_accuracy",
    "length_exact_accuracy",
    "normalized_edit_accuracy",
    "digit_accuracy_given_correct_length",
)


def mean_sem(values: list[float | None]) -> dict[str, Any]:
    observed = [value for value in values if value is not None]
    if not observed:
        return {"n": 0, "mean": None, "seed_std": None, "seed_sem": None, "values": []}
    std = statistics.stdev(observed) if len(observed) > 1 else 0.0
    return {
        "n": len(observed),
        "mean": statistics.fmean(observed),
        "seed_std": std,
        "seed_sem": std / math.sqrt(len(observed)),
        "values": observed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--expected", default=12, type=int)
    parser.add_argument("--collapse-label")
    args = parser.parse_args()
    run_ids = [
        line.strip()
        for line in (args.run_dir / "configs/run-list.txt").read_text().splitlines()
        if line.strip()
    ]
    if len(run_ids) != args.expected:
        raise ValueError(f"expected {args.expected} runs, found {len(run_ids)}")

    rows: list[dict[str, Any]] = []
    for run_id in run_ids:
        status = int((args.run_dir / "status" / f"{run_id}.exit-code").read_text())
        if status != 0:
            raise RuntimeError(f"saturation failed for {run_id}: {status}")
        result = json.loads((args.run_dir / "results" / f"{run_id}.json").read_text())
        if result["status"] != "completed":
            raise RuntimeError(f"incomplete saturation result for {run_id}")
        seed = int(result["seed"])
        for point in result["points"]:
            if point["status"] != "completed":
                raise RuntimeError(
                    f"incomplete point for {run_id}: {point['sampling_steps']}"
                )
            row: dict[str, Any] = {
                "run_id": run_id,
                "selection_label": args.collapse_label or result["selection_label"],
                "seed": seed,
                "sampling_steps": int(point["sampling_steps"]),
                "evaluation_seconds": float(point["evaluation_seconds"]),
                "denoising_example_calls": int(point["denoising_example_calls"]),
            }
            for metric in METRICS:
                row[f"heldout_{metric}"] = point["score"][metric]["mean"]
                for split in ("test", "ood"):
                    row[f"{split}_{metric}"] = point["splits"][split]["metrics"][metric]["mean"]
            rows.append(row)

    summary_tsv = args.run_dir / "results/summary.tsv"
    with summary_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    labels = sorted({row["selection_label"] for row in rows})
    steps = sorted({row["sampling_steps"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})
    by_key = {
        (row["selection_label"], row["sampling_steps"], row["seed"]): row
        for row in rows
    }
    grouped_metrics = (
        *(f"heldout_{metric}" for metric in METRICS),
        *(f"test_{metric}" for metric in METRICS),
        *(f"ood_{metric}" for metric in METRICS),
        "evaluation_seconds",
        "denoising_example_calls",
    )
    groups = {
        f"{label}/steps-{step}": {
            metric: mean_sem(
                [by_key[(label, step, seed)][metric] for seed in seeds]
            )
            for metric in grouped_metrics
        }
        for label in labels
        for step in steps
    }
    reference_step = 4
    paired_step_deltas = {
        f"{label}/steps-{step}-minus-{reference_step}": {
            metric: mean_sem(
                [
                    float(by_key[(label, step, seed)][metric])
                    - float(by_key[(label, reference_step, seed)][metric])
                    if by_key[(label, step, seed)][metric] is not None
                    and by_key[(label, reference_step, seed)][metric] is not None
                    else None
                    for seed in seeds
                ]
            )
            for metric in grouped_metrics
        }
        for label in labels
        for step in steps
        if step != reference_step
    }
    best_steps = {
        label: max(
            steps,
            key=lambda step: groups[f"{label}/steps-{step}"]
            ["heldout_strict_exact_accuracy"]["mean"],
        )
        for label in labels
    }
    payload = {
        "status": "completed",
        "run_count": len(run_ids),
        "training_seeds_per_regime": len(seeds),
        "selection_labels": labels,
        "sampling_steps": steps,
        "sampling_draws_per_checkpoint": 8,
        "reference_sampling_steps": reference_step,
        "groups": groups,
        "paired_step_deltas": paired_step_deltas,
        "best_steps_by_mean_heldout_strict": best_steps,
        "summary_tsv": str(summary_tsv),
    }
    output = args.run_dir / "results/summary.json"
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
