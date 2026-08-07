#!/usr/bin/env python3
"""Summarize replicated M1 p1 architecture, LR, or batch refinements."""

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
    "heldout_official_exact_accuracy",
    "heldout_length_exact_accuracy",
    "heldout_normalized_edit_accuracy",
    "heldout_digit_accuracy_given_correct_length",
    "heldout_gidd_loss",
    "train_strict_exact_accuracy",
    "final_training_loss",
    "optimizer_steps",
    "training_examples_processed",
)

COMPARISONS = (
    ("d4-w512-lr4p641589e-4", "d4-w256-lr4p641589e-4"),
    ("d8-w256-lr4p641589e-4", "d4-w256-lr4p641589e-4"),
    ("d8-w512-lr4p641589e-4", "d4-w256-lr4p641589e-4"),
    ("d4-w256-lr4p641589e-4", "d4-w256-lr1p291550e-3"),
    ("d4-w256-lr1p668101e-4", "d4-w256-lr1p291550e-3"),
    ("d8-w512-lr4p641589e-4", "d8-w512-lr1p668101e-4"),
    ("d8-w512-lr4p641589e-5", "d8-w512-lr1p668101e-4"),
    ("d4-w256-bs64-lr1p291550e-3", "d4-w256-bs512-lr1p291550e-3"),
    ("d4-w256-bs256-lr1p291550e-3", "d4-w256-bs512-lr1p291550e-3"),
    ("d4-w256-bs64-lr4p641589e-4", "d4-w256-bs512-lr4p641589e-4"),
    ("d4-w256-bs512-lr4p641589e-4", "d4-w256-bs512-lr1p291550e-3"),
    ("d4-w256-bs64-lr4p641589e-4", "d4-w256-bs64-lr1p291550e-3"),
    ("d8-w512-bs64-lr1p668101e-4", "d8-w512-bs512-lr1p668101e-4"),
    ("d8-w512-bs256-lr1p668101e-4", "d8-w512-bs512-lr1p668101e-4"),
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
    parser.add_argument("--expected", default=32, type=int)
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
        status = int(
            (args.run_dir / "status/runs" / f"{run_id}.exit-code")
            .read_text()
            .strip()
        )
        if status != 0:
            raise RuntimeError(f"evaluation failed for {run_id}: {status}")
        result = json.loads(
            (args.run_dir / "results" / f"{run_id}.json").read_text()
        )
        config = result["run_config"]
        if config["DIFFUSION_ENDPOINT"] != "uniform-p1":
            raise ValueError(f"unexpected endpoint for {run_id}")
        original = result["original_training"]
        splits = result["splits"]
        digit_values = [
            splits[split]["sampling_validation"]["metrics"][
                "digit_accuracy_given_correct_length"
            ]["mean"]
            for split in ("test", "ood")
        ]
        observed_digits = [float(value) for value in digit_values if value is not None]
        rows.append(
            {
                "run_id": run_id,
                "variant": config["VARIANT"],
                "depth": int(config["NUM_BLOCKS"]),
                "width": int(config["D_MODEL"]),
                "learning_rate": float(config["LEARNING_RATE"]),
                "seed": int(config["TRAINING_SEED"]),
                "optimizer_steps": int(original["completed_training_steps"]),
                "training_examples_processed": int(
                    original["training_examples_processed"]
                ),
                "final_training_loss": float(original["final_train_loss"]),
                "train_strict_exact_accuracy": float(
                    splits["train"]["sampling_validation"]["metrics"][
                        "strict_exact_accuracy"
                    ]["mean"]
                ),
                "heldout_strict_exact_accuracy": float(
                    result["score"]["strict_exact_accuracy"]
                ),
                "test_strict_exact_accuracy": float(
                    splits["test"]["sampling_validation"]["metrics"][
                        "strict_exact_accuracy"
                    ]["mean"]
                ),
                "ood_strict_exact_accuracy": float(
                    splits["ood"]["sampling_validation"]["metrics"][
                        "strict_exact_accuracy"
                    ]["mean"]
                ),
                "heldout_official_exact_accuracy": float(
                    result["score"]["official_exact_accuracy"]
                ),
                "heldout_length_exact_accuracy": float(
                    result["score"]["length_exact_accuracy"]
                ),
                "heldout_normalized_edit_accuracy": float(
                    result["score"]["normalized_edit_accuracy"]
                ),
                "heldout_digit_accuracy_given_correct_length": (
                    statistics.fmean(observed_digits) if observed_digits else None
                ),
                "heldout_gidd_loss": float(result["score"]["heldout_gidd_loss"]),
            }
        )

    summary_tsv = args.run_dir / "results/summary.tsv"
    with summary_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    variants = sorted({row["variant"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})
    by_key = {(row["variant"], row["seed"]): row for row in rows}
    groups = {
        variant: {
            metric: mean_sem([by_key[(variant, seed)][metric] for seed in seeds])
            for metric in METRICS
        }
        for variant in variants
    }
    paired = {
        f"{left}_minus_{right}": {
            metric: mean_sem(
                [
                    float(by_key[(left, seed)][metric])
                    - float(by_key[(right, seed)][metric])
                    if by_key[(left, seed)][metric] is not None
                    and by_key[(right, seed)][metric] is not None
                    else None
                    for seed in seeds
                ]
            )
            for metric in METRICS
        }
        for left, right in COMPARISONS
        if left in variants and right in variants
    }
    payload = {
        "status": "completed",
        "run_count": len(rows),
        "training_seeds_per_cell": len(seeds),
        "sampling_draws_per_checkpoint": 8,
        "corruption_draws_per_checkpoint": 8,
        "groups": groups,
        "paired_deltas": paired,
        "summary_tsv": str(summary_tsv),
    }
    summary_json = args.run_dir / "results/summary.json"
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
