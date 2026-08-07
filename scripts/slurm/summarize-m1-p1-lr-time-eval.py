#!/usr/bin/env python3
"""Summarize the replicated M1 p1 learning-rate and training-time grid."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--expected", default=24, type=int)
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
        sampling = result["splits"]
        digit_values = [
            sampling[split]["sampling_validation"]["metrics"][
                "digit_accuracy_given_correct_length"
            ]["mean"]
            for split in ("test", "ood")
        ]
        observed_digits = [float(value) for value in digit_values if value is not None]
        rows.append(
            {
                "run_id": run_id,
                "variant": config["VARIANT"],
                "learning_rate": float(config["LEARNING_RATE"]),
                "seed": int(config["TRAINING_SEED"]),
                "budget_seconds": int(config["TRAINING_BUDGET_SECONDS"]),
                "competition_budget": config["COMPETITION_BUDGET"],
                "optimizer_steps": int(original["completed_training_steps"]),
                "training_examples_processed": int(
                    original["training_examples_processed"]
                ),
                "final_training_loss": float(original["final_train_loss"]),
                "train_strict_exact_accuracy": float(
                    sampling["train"]["sampling_validation"]["metrics"][
                        "strict_exact_accuracy"
                    ]["mean"]
                ),
                "heldout_strict_exact_accuracy": float(
                    result["score"]["strict_exact_accuracy"]
                ),
                "test_strict_exact_accuracy": float(
                    sampling["test"]["sampling_validation"]["metrics"][
                        "strict_exact_accuracy"
                    ]["mean"]
                ),
                "ood_strict_exact_accuracy": float(
                    sampling["ood"]["sampling_validation"]["metrics"][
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

    by_key = {
        (row["variant"], row["budget_seconds"], row["seed"]): row for row in rows
    }
    variants = sorted({row["variant"] for row in rows})
    budgets = sorted({row["budget_seconds"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})
    groups: dict[str, Any] = {}
    for variant in variants:
        for budget in budgets:
            groups[f"{variant}/{budget}s"] = {
                metric: mean_sem(
                    [by_key[(variant, budget, seed)][metric] for seed in seeds]
                )
                for metric in METRICS
            }

    paired_time: dict[str, Any] = {}
    for variant in variants:
        paired_time[variant] = {}
        for budget in budgets:
            if budget == 600:
                continue
            paired_time[variant][f"{budget}s_minus_600s"] = {
                metric: mean_sem(
                    [
                        float(by_key[(variant, budget, seed)][metric])
                        - float(by_key[(variant, 600, seed)][metric])
                        if by_key[(variant, budget, seed)][metric] is not None
                        and by_key[(variant, 600, seed)][metric] is not None
                        else None
                        for seed in seeds
                    ]
                )
                for metric in METRICS
            }

    high_lr, low_lr = sorted(
        variants,
        key=lambda variant: by_key[(variant, 600, seeds[0])]["learning_rate"],
        reverse=True,
    )
    paired_lr = {
        f"{low_lr}_minus_{high_lr}/{budget}s": {
            metric: mean_sem(
                [
                    float(by_key[(low_lr, budget, seed)][metric])
                    - float(by_key[(high_lr, budget, seed)][metric])
                    if by_key[(low_lr, budget, seed)][metric] is not None
                    and by_key[(high_lr, budget, seed)][metric] is not None
                    else None
                    for seed in seeds
                ]
            )
            for metric in METRICS
        }
        for budget in budgets
    }

    payload = {
        "status": "completed",
        "run_count": len(rows),
        "training_seeds_per_cell": len(seeds),
        "budgets_seconds": budgets,
        "non_competition_budgets_seconds": [budget for budget in budgets if budget != 600],
        "sampling_draws_per_checkpoint": 8,
        "corruption_draws_per_checkpoint": 8,
        "groups": groups,
        "paired_budget_deltas": paired_time,
        "paired_learning_rate_deltas": paired_lr,
        "summary_tsv": str(summary_tsv),
    }
    summary_json = args.run_dir / "results/summary.json"
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
