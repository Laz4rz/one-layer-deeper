#!/usr/bin/env python3
"""Summarize the mixed-data p1 fixed-step depth-by-width grid."""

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
    parser.add_argument("--expected", default=36, type=int)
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
                "depth": int(config["NUM_BLOCKS"]),
                "width": int(config["D_MODEL"]),
                "learning_rate": float(config["LEARNING_RATE"]),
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

    depths = sorted({row["depth"] for row in rows})
    widths = sorted({row["width"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})
    by_key = {(row["depth"], row["width"], row["seed"]): row for row in rows}
    groups = {
        f"d{depth}-w{width}": {
            metric: mean_sem(
                [by_key[(depth, width, seed)][metric] for seed in seeds]
            )
            for metric in METRICS
        }
        for depth in depths
        for width in widths
    }

    def paired_delta(
        left: tuple[int, int], right: tuple[int, int], metric: str
    ) -> dict[str, Any]:
        return mean_sem(
            [
                float(by_key[(*left, seed)][metric])
                - float(by_key[(*right, seed)][metric])
                if by_key[(*left, seed)][metric] is not None
                and by_key[(*right, seed)][metric] is not None
                else None
                for seed in seeds
            ]
        )

    paired_width_deltas = {
        f"d{depth}/w{left}-minus-w{right}": {
            metric: paired_delta((depth, left), (depth, right), metric)
            for metric in METRICS
        }
        for depth in depths
        for left, right in ((256, 128), (512, 256), (512, 128))
    }
    paired_depth_deltas = {
        f"w{width}/d{left}-minus-d{right}": {
            metric: paired_delta((left, width), (right, width), metric)
            for metric in METRICS
        }
        for width in widths
        for left, right in ((4, 2), (8, 4), (8, 2))
    }
    payload = {
        "status": "completed",
        "competition_compatible": False,
        "run_count": len(rows),
        "training_seeds_per_cell": len(seeds),
        "depths": depths,
        "widths": widths,
        "learning_rate": rows[0]["learning_rate"],
        "fixed_step_target": rows[0]["max_steps"],
        "sampling_draws_per_checkpoint": 8,
        "corruption_draws_per_checkpoint": 8,
        "groups": groups,
        "paired_width_deltas": paired_width_deltas,
        "paired_depth_deltas": paired_depth_deltas,
        "summary_tsv": str(summary_tsv),
    }
    summary_json = args.run_dir / "results/summary.json"
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
