#!/usr/bin/env python3
"""Summarize the replicated E1 answer-length resampling response curve."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


SUMMARY_METRICS = (
    "heldout_strict_exact_accuracy",
    "test_strict_exact_accuracy",
    "ood_strict_exact_accuracy",
    "heldout_length_exact_accuracy",
    "heldout_normalized_edit_accuracy",
    "train_strict_exact_accuracy",
    "optimizer_steps",
    "training_examples_processed",
    "training_seconds",
)


def mean_sem(values: list[float]) -> dict[str, Any]:
    std = statistics.stdev(values)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "seed_std": std,
        "seed_sem": std / math.sqrt(len(values)),
        "values": values,
    }


def records_for(result: dict[str, Any], endpoint: str, split: str) -> list[dict[str, Any]]:
    if endpoint == "masked-p0":
        return result["splits"][split]["sample"]["records"]
    return [
        record
        for draw in result["splits"][split]["sampling_validation"]["draws"]
        for record in draw["records"]
    ]


def length_metrics(records: list[dict[str, Any]], target_length: int) -> dict[str, float]:
    selected = [
        record
        for record in records
        if int(record.get("target_length", len(record["target_tokens"]))) == target_length
    ]
    if not selected:
        raise ValueError(f"empty target-length group {target_length}")
    return {
        "strict": statistics.fmean(int(record["strict_exact"]) for record in selected),
        "length": statistics.fmean(int(record["length_exact"]) for record in selected),
        "edit": statistics.fmean(float(record["normalized_edit_accuracy"]) for record in selected),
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
        for suffix in ("exit-code", "wandb-exit-code"):
            status = int((args.run_dir / "status/runs" / f"{run_id}.{suffix}").read_text())
            if status != 0:
                raise RuntimeError(f"nonzero {suffix} for {run_id}: {status}")
        result = json.loads((args.run_dir / "results" / f"{run_id}.json").read_text())
        config = result["run_config"]
        endpoint = config["DIFFUSION_ENDPOINT"]
        original = result["original_training"]
        if endpoint == "masked-p0":
            train_strict = float(result["splits"]["train"]["sample"]["strict_exact_accuracy"])
            test_strict = float(result["splits"]["test"]["sample"]["strict_exact_accuracy"])
            ood_strict = float(result["splits"]["ood"]["sample"]["strict_exact_accuracy"])
        elif endpoint == "uniform-p1":
            train_strict = float(result["splits"]["train"]["sampling_validation"]["metrics"]["strict_exact_accuracy"]["mean"])
            test_strict = float(result["splits"]["test"]["sampling_validation"]["metrics"]["strict_exact_accuracy"]["mean"])
            ood_strict = float(result["splits"]["ood"]["sampling_validation"]["metrics"]["strict_exact_accuracy"]["mean"])
        else:
            raise ValueError(f"unknown endpoint {endpoint}")
        row: dict[str, Any] = {
            "run_id": run_id,
            "endpoint": endpoint,
            "condition": config["LENGTH_RESAMPLING"],
            "seed": int(config["TRAINING_SEED"]),
            "length1_physical_rows": int(config["LENGTH1_PHYSICAL_ROWS"]),
            "length2_physical_rows": int(config["LENGTH2_PHYSICAL_ROWS"]),
            "length3_physical_rows": int(config["LENGTH3_PHYSICAL_ROWS"]),
            "optimizer_steps": int(original["completed_training_steps"]),
            "training_examples_processed": int(original["training_examples_processed"]),
            "training_seconds": float(original["training_seconds"]),
            "train_strict_exact_accuracy": train_strict,
            "heldout_strict_exact_accuracy": float(result["score"]["strict_mean_exact_accuracy"] if endpoint == "masked-p0" else result["score"]["strict_exact_accuracy"]),
            "test_strict_exact_accuracy": test_strict,
            "ood_strict_exact_accuracy": ood_strict,
            "heldout_length_exact_accuracy": float(result["score"]["length_mean_exact_accuracy"] if endpoint == "masked-p0" else result["score"]["length_exact_accuracy"]),
            "heldout_normalized_edit_accuracy": float(result["score"]["normalized_edit_mean_accuracy"] if endpoint == "masked-p0" else result["score"]["normalized_edit_accuracy"]),
        }
        for split in ("test", "ood"):
            records = records_for(result, endpoint, split)
            for target_length in (1, 2, 3):
                metrics = length_metrics(records, target_length)
                for metric, value in metrics.items():
                    row[f"{split}_length{target_length}_{metric}_accuracy"] = value
        rows.append(row)

    output_tsv = args.run_dir / "results/summary.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    groups: dict[str, Any] = {}
    condition_order = {
        "natural": 0, "mild": 1, "mild-cycle-aware": 2,
        "sqrt": 3, "balanced": 4,
    }
    conditions = tuple(sorted({row["condition"] for row in rows}, key=condition_order.__getitem__))
    endpoints = tuple(sorted({row["endpoint"] for row in rows}))
    seeds = sorted({int(row["seed"]) for row in rows})
    length_metric_names = tuple(
        f"{split}_length{length}_{metric}_accuracy"
        for split in ("test", "ood")
        for length in (1, 2, 3)
        for metric in ("strict", "length", "edit")
    )
    for endpoint in endpoints:
        for condition in conditions:
            selected = [
                row for row in rows
                if row["endpoint"] == endpoint and row["condition"] == condition
            ]
            if len(selected) != len(seeds):
                raise ValueError(f"expected {len(seeds)} rows for {endpoint}/{condition}")
            groups[f"{endpoint}/{condition}"] = {
                metric: mean_sem([float(row[metric]) for row in selected])
                for metric in SUMMARY_METRICS + length_metric_names
            }

    paired: dict[str, Any] = {}
    by_key = {(row["endpoint"], row["condition"], row["seed"]): row for row in rows}
    for endpoint in endpoints:
        for condition in conditions[1:]:
            paired[f"{endpoint}/{condition}-minus-natural"] = {
                metric: mean_sem([
                    float(by_key[(endpoint, condition, seed)][metric])
                    - float(by_key[(endpoint, "natural", seed)][metric])
                    for seed in seeds
                ])
                for metric in SUMMARY_METRICS + length_metric_names
            }

    payload = {
        "status": "completed",
        "run_count": len(rows),
        "training_seeds_per_cell": len(seeds),
        "p1_sampling_draws_per_checkpoint": 8,
        "training_seed_is_inference_unit": True,
        "all_conditions_use_same_600_unique_public_train_rows": True,
        "groups": groups,
        "paired_condition_minus_natural": paired,
        "summary_tsv": str(output_tsv),
    }
    output_json = args.run_dir / "results/summary.json"
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
