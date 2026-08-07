#!/usr/bin/env python3
"""Summarize replicated p0/p1 E1 evaluations across training seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--expected", default=32, type=int)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected object in {path}")
    return payload


def _mean_sem(values: list[float]) -> dict[str, Any]:
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "seed_std": std,
        "seed_sem": std / math.sqrt(len(values)),
        "values": values,
    }


def _heldout_p0_gidd(result: dict[str, Any]) -> float:
    return statistics.fmean(
        result["splits"][split]["diffusion_validation"]["metrics"]["gidd_loss"][
            "mean"
        ]
        for split in ("test", "ood")
    )


def main() -> None:
    args = _parse_args()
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
        result = _load_json(args.run_dir / "results" / f"{run_id}.json")
        config = result["run_config"]
        endpoint = config["DIFFUSION_ENDPOINT"]
        original = result["original_training"]
        if endpoint == "masked-p0":
            strict = float(result["score"]["strict_mean_exact_accuracy"])
            official = float(result["score"]["official_mean_exact_accuracy"])
            heldout_gidd = _heldout_p0_gidd(result)
            train_strict = float(result["splits"]["train"]["sample"]["strict_exact_accuracy"])
        elif endpoint == "uniform-p1":
            strict = float(result["score"]["strict_exact_accuracy"])
            official = float(result["score"]["official_exact_accuracy"])
            heldout_gidd = float(result["score"]["heldout_gidd_loss"])
            train_strict = float(
                result["splits"]["train"]["sampling_validation"]["metrics"][
                    "strict_exact_accuracy"
                ]["mean"]
            )
        else:
            raise ValueError(f"unknown endpoint {endpoint}")
        rows.append(
            {
                "run_id": run_id,
                "endpoint": endpoint,
                "variant": config["VARIANT"],
                "seed": int(config["TRAINING_SEED"]),
                "depth": int(config["NUM_BLOCKS"]),
                "width": int(config["D_MODEL"]),
                "effective_batch": int(config["EFFECTIVE_BATCH_SIZE"]),
                "learning_rate": float(config["LEARNING_RATE"]),
                "warmup_steps": int(config["WARMUP_STEPS"]),
                "optimizer_steps": int(original["completed_training_steps"]),
                "training_examples_processed": int(
                    original["training_examples_processed"]
                ),
                "final_training_loss": float(original["final_train_loss"]),
                "train_strict_exact_accuracy": train_strict,
                "heldout_strict_exact_accuracy": strict,
                "heldout_official_exact_accuracy": official,
                "heldout_gidd_loss": heldout_gidd,
            }
        )

    summary_tsv = args.run_dir / "results/summary.tsv"
    with summary_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    groups: dict[str, Any] = {}
    for endpoint, variant in sorted({(row["endpoint"], row["variant"]) for row in rows}):
        selected = [
            row
            for row in rows
            if row["endpoint"] == endpoint and row["variant"] == variant
        ]
        groups[f"{endpoint}/{variant}"] = {
            metric: _mean_sem([float(row[metric]) for row in selected])
            for metric in (
                "heldout_strict_exact_accuracy",
                "heldout_official_exact_accuracy",
                "heldout_gidd_loss",
                "train_strict_exact_accuracy",
                "final_training_loss",
                "optimizer_steps",
                "training_examples_processed",
            )
        }

    paired_schedule: dict[str, Any] = {}
    comparisons = {
        "masked-p0": ("best-gidd-small", "best-gidd-small-warmup30"),
        "uniform-p1": ("stable-small", "stable-small-warmup30"),
    }
    for endpoint, (constant_variant, warmup_variant) in comparisons.items():
        by_key = {
            (row["variant"], row["seed"]): row
            for row in rows
            if row["endpoint"] == endpoint
        }
        paired_schedule[endpoint] = {}
        for metric in (
            "heldout_strict_exact_accuracy",
            "heldout_gidd_loss",
            "train_strict_exact_accuracy",
            "final_training_loss",
        ):
            deltas = [
                float(by_key[(warmup_variant, seed)][metric])
                - float(by_key[(constant_variant, seed)][metric])
                for seed in sorted(
                    row["seed"]
                    for row in rows
                    if row["endpoint"] == endpoint
                    and row["variant"] == constant_variant
                )
            ]
            paired_schedule[endpoint][metric] = _mean_sem(deltas)

    payload = {
        "status": "completed",
        "run_count": len(rows),
        "training_seeds_per_cell": 4,
        "sampling_draws_per_p1_checkpoint": 8,
        "corruption_draws_per_checkpoint": 8,
        "groups": groups,
        "paired_warmup30_minus_constant": paired_schedule,
        "summary_tsv": str(summary_tsv),
    }
    summary_json = args.run_dir / "results/summary.json"
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
