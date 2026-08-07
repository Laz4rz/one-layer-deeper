#!/usr/bin/env python3
"""Summarize fixed-step p0 E1 weight-decay replications."""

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
        result["splits"][split]["sample"]["digit_accuracy_given_correct_length"]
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
        if config["DIFFUSION_ENDPOINT"] != "masked-p0":
            raise ValueError(f"unexpected endpoint for {run_id}")
        original = result["original_training"]
        splits = result["splits"]
        rows.append(
            {
                "run_id": run_id,
                "variant": config["VARIANT"],
                "seed": int(config["TRAINING_SEED"]),
                "weight_decay": float(config["WEIGHT_DECAY"]),
                "max_steps": int(config["MAX_STEPS"]),
                "optimizer_steps": int(original["completed_training_steps"]),
                "training_examples_processed": int(original["training_examples_processed"]),
                "final_training_loss": float(original["final_train_loss"]),
                "train_strict_exact_accuracy": float(
                    splits["train"]["sample"]["strict_exact_accuracy"]
                ),
                "heldout_strict_exact_accuracy": float(
                    result["score"]["strict_mean_exact_accuracy"]
                ),
                "test_strict_exact_accuracy": float(
                    splits["test"]["sample"]["strict_exact_accuracy"]
                ),
                "ood_strict_exact_accuracy": float(
                    splits["ood"]["sample"]["strict_exact_accuracy"]
                ),
                "heldout_official_exact_accuracy": float(
                    result["score"]["official_mean_exact_accuracy"]
                ),
                "heldout_length_exact_accuracy": float(
                    result["score"]["length_mean_exact_accuracy"]
                ),
                "heldout_normalized_edit_accuracy": float(
                    result["score"]["normalized_edit_mean_accuracy"]
                ),
                "heldout_digit_accuracy_given_correct_length": heldout_digit(result),
                "heldout_gidd_loss": statistics.fmean(
                    splits[split]["diffusion_validation"]["metrics"]["gidd_loss"]
                    ["mean"]
                    for split in ("test", "ood")
                ),
            }
        )

    summary_tsv = args.run_dir / "results/summary.tsv"
    with summary_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    weight_decays = sorted({row["weight_decay"] for row in rows})
    step_targets = sorted({row["max_steps"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})
    by_key = {
        (row["weight_decay"], row["max_steps"], row["seed"]): row
        for row in rows
    }
    groups = {
        f"wd-{weight_decay:g}/step-{step_target}": {
            metric: mean_sem(
                [by_key[(weight_decay, step_target, seed)][metric] for seed in seeds]
            )
            for metric in METRICS
        }
        for weight_decay in weight_decays
        for step_target in step_targets
    }
    paired_weight_decay_deltas = {
        f"step-{step_target}/wd-{weight_decay:g}-minus-wd-0.03": {
            metric: mean_sem(
                [
                    float(by_key[(weight_decay, step_target, seed)][metric])
                    - float(by_key[(0.03, step_target, seed)][metric])
                    if by_key[(weight_decay, step_target, seed)][metric] is not None
                    and by_key[(0.03, step_target, seed)][metric] is not None
                    else None
                    for seed in seeds
                ]
            )
            for metric in METRICS
        }
        for step_target in step_targets
        for weight_decay in weight_decays
        if weight_decay != 0.03
    }
    paired_step_deltas = {
        f"wd-{weight_decay:g}/step-2000-minus-1600": {
            metric: mean_sem(
                [
                    float(by_key[(weight_decay, 2000, seed)][metric])
                    - float(by_key[(weight_decay, 1600, seed)][metric])
                    if by_key[(weight_decay, 2000, seed)][metric] is not None
                    and by_key[(weight_decay, 1600, seed)][metric] is not None
                    else None
                    for seed in seeds
                ]
            )
            for metric in METRICS
        }
        for weight_decay in weight_decays
    }
    payload = {
        "status": "completed",
        "competition_compatible": False,
        "run_count": len(rows),
        "training_seeds_per_cell": len(seeds),
        "fresh_training_seeds": seeds,
        "weight_decays": weight_decays,
        "fixed_step_targets": step_targets,
        "corruption_draws_per_checkpoint": 8,
        "groups": groups,
        "paired_weight_decay_minus_wd003": paired_weight_decay_deltas,
        "paired_step_deltas": paired_step_deltas,
        "summary_tsv": str(summary_tsv),
    }
    summary_json = args.run_dir / "results/summary.json"
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
