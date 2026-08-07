#!/usr/bin/env python3
"""Summarize compute-matched E1-only versus E1+E2 p1 trajectories."""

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


def heldout_digit(result: dict[str, Any]) -> float | None:
    values = [
        result["splits"][split]["sampling_validation"]["metrics"]
        ["digit_accuracy_given_correct_length"]["mean"]
        for split in ("test", "ood")
    ]
    observed = [float(value) for value in values if value is not None]
    return statistics.fmean(observed) if observed else None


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
        rows.append(
            {
                "run_id": run_id,
                "seed": int(config["TRAINING_SEED"]),
                "budget_seconds": int(config["TRAINING_BUDGET_SECONDS"]),
                "e2_added_train_size": int(config["E2_ADDED_TRAIN_SIZE"]),
                "total_unique_train_size": int(config["TOTAL_UNIQUE_TRAIN_SIZE"]),
                "physical_train_size": int(config["PHYSICAL_TRAIN_SIZE"]),
                "train_repeat_factor": int(config["TRAIN_REPEAT_FACTOR"]),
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
                "heldout_official_exact_accuracy": float(
                    result["score"]["official_exact_accuracy"]
                ),
                "heldout_length_exact_accuracy": float(
                    result["score"]["length_exact_accuracy"]
                ),
                "heldout_normalized_edit_accuracy": float(
                    result["score"]["normalized_edit_accuracy"]
                ),
                "heldout_digit_accuracy_given_correct_length": heldout_digit(result),
                "heldout_gidd_loss": float(result["score"]["heldout_gidd_loss"]),
            }
        )

    summary_tsv = args.run_dir / "results/summary.tsv"
    with summary_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    added_sizes = sorted({row["e2_added_train_size"] for row in rows})
    budgets = sorted({row["budget_seconds"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})
    by_key = {
        (row["e2_added_train_size"], row["budget_seconds"], row["seed"]): row
        for row in rows
    }
    groups = {
        f"e2-add-{added_size}/{budget}s": {
            metric: mean_sem(
                [by_key[(added_size, budget, seed)][metric] for seed in seeds]
            )
            for metric in METRICS
        }
        for added_size in added_sizes
        for budget in budgets
    }
    paired_data_deltas = {
        f"{budget}s/e2-add-1800-minus-e1-only": {
            metric: mean_sem(
                [
                    float(by_key[(1800, budget, seed)][metric])
                    - float(by_key[(0, budget, seed)][metric])
                    if by_key[(1800, budget, seed)][metric] is not None
                    and by_key[(0, budget, seed)][metric] is not None
                    else None
                    for seed in seeds
                ]
            )
            for metric in METRICS
        }
        for budget in budgets
    }
    paired_budget_deltas = {
        f"e2-add-{added_size}/{budget}s-minus-60s": {
            metric: mean_sem(
                [
                    float(by_key[(added_size, budget, seed)][metric])
                    - float(by_key[(added_size, 60, seed)][metric])
                    if by_key[(added_size, budget, seed)][metric] is not None
                    and by_key[(added_size, 60, seed)][metric] is not None
                    else None
                    for seed in seeds
                ]
            )
            for metric in METRICS
        }
        for added_size in added_sizes
        for budget in budgets
        if budget != 60
    }
    interaction_deltas = {
        f"{budget}s-minus-60s/data-effect": {
            metric: mean_sem(
                [
                    (
                        float(by_key[(1800, budget, seed)][metric])
                        - float(by_key[(0, budget, seed)][metric])
                    )
                    - (
                        float(by_key[(1800, 60, seed)][metric])
                        - float(by_key[(0, 60, seed)][metric])
                    )
                    if all(
                        by_key[(added_size, current_budget, seed)][metric]
                        is not None
                        for added_size in (0, 1800)
                        for current_budget in (60, budget)
                    )
                    else None
                    for seed in seeds
                ]
            )
            for metric in METRICS
        }
        for budget in budgets
        if budget != 60
    }
    payload = {
        "status": "completed",
        "competition_compatible": False,
        "run_count": len(rows),
        "training_seeds_per_cell": len(seeds),
        "e2_added_train_sizes": added_sizes,
        "budgets_seconds": budgets,
        "physical_train_size": 2400,
        "sampling_draws_per_checkpoint": 8,
        "corruption_draws_per_checkpoint": 8,
        "groups": groups,
        "paired_data_deltas": paired_data_deltas,
        "paired_budget_deltas": paired_budget_deltas,
        "data_by_budget_interaction_deltas": interaction_deltas,
        "summary_tsv": str(summary_tsv),
    }
    summary_json = args.run_dir / "results/summary.json"
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
