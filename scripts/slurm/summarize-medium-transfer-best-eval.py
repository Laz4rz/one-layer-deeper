#!/usr/bin/env python3
"""Summarize proper M2--M5 transfer evaluation with paired seed effects."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


METRICS = (
    "train_strict_exact_accuracy",
    "heldout_strict_exact_accuracy",
    "test_strict_exact_accuracy",
    "ood_strict_exact_accuracy",
    "heldout_official_exact_accuracy",
    "heldout_length_exact_accuracy",
    "heldout_normalized_edit_accuracy",
    "heldout_digit_accuracy_given_correct_length",
    "heldout_gidd_loss",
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
        line.strip()
        for line in (args.run_dir / "configs/run-list.txt").read_text().splitlines()
        if line.strip()
    ]
    if len(run_ids) != args.expected:
        raise ValueError(f"expected {args.expected} runs, found {len(run_ids)}")
    audit = json.loads((args.run_dir / "inputs/task-contract-audit.json").read_text())
    baselines = {
        row["task"]: {
            split: row["splits"][split]["constant_answer_accuracy"]
            for split in ("test", "ood")
        }
        for row in audit["tasks"]
    }

    rows: list[dict[str, Any]] = []
    for run_id in run_ids:
        status = int(
            (args.run_dir / "status/runs" / f"{run_id}.exit-code")
            .read_text()
            .strip()
        )
        if status != 0:
            raise RuntimeError(f"evaluation failed for {run_id}: {status}")
        result = json.loads((args.run_dir / "results" / f"{run_id}.json").read_text())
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
        digits = [float(value) for value in digit_values if value is not None]
        task = config["TASK_ID"]
        rows.append(
            {
                "run_id": run_id,
                "task": task,
                "variant": config["VARIANT"],
                "seed": int(config["TRAINING_SEED"]),
                "depth": int(config["NUM_BLOCKS"]),
                "width": int(config["D_MODEL"]),
                "learning_rate": float(config["LEARNING_RATE"]),
                "canvas_length": int(result["canvas_length"]),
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
                "heldout_digit_accuracy_given_correct_length": statistics.fmean(
                    digits
                )
                if digits
                else None,
                "heldout_gidd_loss": float(result["score"]["heldout_gidd_loss"]),
                "test_constant_answer_accuracy": baselines[task]["test"],
                "ood_constant_answer_accuracy": baselines[task]["ood"],
            }
        )

    output_tsv = args.run_dir / "results/summary.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    groups: dict[str, Any] = {}
    for task, variant in sorted({(row["task"], row["variant"]) for row in rows}):
        selected = [
            row for row in rows if row["task"] == task and row["variant"] == variant
        ]
        groups[f"{task}/{variant}"] = {
            metric: mean_sem([float(row[metric]) for row in selected if row[metric] is not None])
            for metric in METRICS
        }
        groups[f"{task}/{variant}"]["test_constant_answer_accuracy"] = baselines[task]["test"]
        groups[f"{task}/{variant}"]["ood_constant_answer_accuracy"] = baselines[task]["ood"]

    paired: dict[str, Any] = {}
    by_key = {(row["task"], row["variant"], row["seed"]): row for row in rows}
    for task in ("m2", "m3", "m4", "m5"):
        paired[task] = {
            metric: mean_sem(
                [
                    float(by_key[(task, "m1-xl", seed)][metric])
                    - float(by_key[(task, "e1-stable", seed)][metric])
                    for seed in (17, 31, 53, 97)
                ]
            )
            for metric in METRICS
            if all(
                by_key[(task, variant, seed)][metric] is not None
                for variant in ("e1-stable", "m1-xl")
                for seed in (17, 31, 53, 97)
            )
        }

    output_json = args.run_dir / "results/summary.json"
    output_json.write_text(
        json.dumps(
            {
                "status": "completed",
                "run_count": len(rows),
                "training_seeds_per_cell": 4,
                "sampling_draws_per_checkpoint": 8,
                "corruption_draws_per_checkpoint": 8,
                "groups": groups,
                "paired_m1_xl_minus_e1_stable": paired,
                "summary_tsv": str(output_tsv),
            },
            indent=2,
        )
        + "\n"
    )
    print(output_json)


if __name__ == "__main__":
    main()
