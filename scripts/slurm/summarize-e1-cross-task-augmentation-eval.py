#!/usr/bin/env python3
"""Summarize the out-of-competition E1 + E2-train augmentation diagnostic."""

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


def _optional_mean_sem(values: list[float | None]) -> dict[str, Any]:
    observed = [value for value in values if value is not None]
    if not observed:
        return {"n": 0, "mean": None, "seed_std": None, "seed_sem": None, "values": []}
    return _mean_sem(observed)


def _p0_gidd(result: dict[str, Any]) -> float:
    return statistics.fmean(
        result["splits"][split]["diffusion_validation"]["metrics"]["gidd_loss"][
            "mean"
        ]
        for split in ("test", "ood")
    )


def _heldout_digit(result: dict[str, Any], endpoint: str) -> float | None:
    values: list[float] = []
    for split in ("test", "ood"):
        if endpoint == "masked-p0":
            value = result["splits"][split]["sample"][
                "digit_accuracy_given_correct_length"
            ]
        else:
            value = result["splits"][split]["sampling_validation"]["metrics"][
                "digit_accuracy_given_correct_length"
            ]["mean"]
        if value is not None:
            values.append(float(value))
    return statistics.fmean(values) if values else None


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
        original = result["original_training"]
        endpoint = config["DIFFUSION_ENDPOINT"]
        if endpoint == "masked-p0":
            strict = float(result["score"]["strict_mean_exact_accuracy"])
            official = float(result["score"]["official_mean_exact_accuracy"])
            length = float(result["score"]["length_mean_exact_accuracy"])
            edit = float(result["score"]["normalized_edit_mean_accuracy"])
            gidd = _p0_gidd(result)
            train_strict = float(result["splits"]["train"]["sample"]["strict_exact_accuracy"])
            test_strict = float(result["splits"]["test"]["sample"]["strict_exact_accuracy"])
            ood_strict = float(result["splits"]["ood"]["sample"]["strict_exact_accuracy"])
        elif endpoint == "uniform-p1":
            strict = float(result["score"]["strict_exact_accuracy"])
            official = float(result["score"]["official_exact_accuracy"])
            length = float(result["score"]["length_exact_accuracy"])
            edit = float(result["score"]["normalized_edit_accuracy"])
            gidd = float(result["score"]["heldout_gidd_loss"])
            train_strict = float(
                result["splits"]["train"]["sampling_validation"]["metrics"][
                    "strict_exact_accuracy"
                ]["mean"]
            )
            test_strict = float(result["splits"]["test"]["sampling_validation"]["metrics"]["strict_exact_accuracy"]["mean"])
            ood_strict = float(result["splits"]["ood"]["sampling_validation"]["metrics"]["strict_exact_accuracy"]["mean"])
        else:
            raise ValueError(f"unknown endpoint {endpoint}")
        examples = int(original["training_examples_processed"])
        total_unique = int(config["TOTAL_UNIQUE_TRAIN_SIZE"])
        rows.append(
            {
                "run_id": run_id,
                "endpoint": endpoint,
                "seed": int(config["TRAINING_SEED"]),
                "e2_added_train_size": int(config["E2_ADDED_TRAIN_SIZE"]),
                "total_unique_train_size": total_unique,
                "optimizer_steps": int(original["completed_training_steps"]),
                "training_examples_processed": examples,
                "implied_unique_exposures": examples / total_unique,
                "final_training_loss": float(original["final_train_loss"]),
                "train_strict_exact_accuracy": train_strict,
                "heldout_strict_exact_accuracy": strict,
                "test_strict_exact_accuracy": test_strict,
                "ood_strict_exact_accuracy": ood_strict,
                "heldout_official_exact_accuracy": official,
                "heldout_length_exact_accuracy": length,
                "heldout_normalized_edit_accuracy": edit,
                "heldout_digit_accuracy_given_correct_length": _heldout_digit(
                    result, endpoint
                ),
                "heldout_gidd_loss": gidd,
            }
        )

    summary_tsv = args.run_dir / "results/summary.tsv"
    with summary_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    group_metrics = (*METRICS, "implied_unique_exposures")
    groups: dict[str, Any] = {}
    for endpoint, added_size in sorted(
        {(row["endpoint"], row["e2_added_train_size"]) for row in rows}
    ):
        selected = [
            row
            for row in rows
            if row["endpoint"] == endpoint
            and row["e2_added_train_size"] == added_size
        ]
        groups[f"{endpoint}/e2-add-{added_size}"] = {
            metric: _optional_mean_sem(
                [
                    None if row[metric] is None else float(row[metric])
                    for row in selected
                ]
            )
            for metric in group_metrics
        }

    paired_deltas: dict[str, Any] = {}
    for endpoint in sorted({row["endpoint"] for row in rows}):
        endpoint_rows = [row for row in rows if row["endpoint"] == endpoint]
        by_key = {
            (row["e2_added_train_size"], row["seed"]): row for row in endpoint_rows
        }
        seeds = sorted(
            row["seed"] for row in endpoint_rows if row["e2_added_train_size"] == 0
        )
        paired_deltas[endpoint] = {}
        for added_size in (300, 900, 1800):
            comparison = f"e2-add-{added_size}_minus_e1-only"
            paired_deltas[endpoint][comparison] = {}
            for metric in group_metrics:
                differences: list[float | None] = []
                for seed in seeds:
                    augmented = by_key[(added_size, seed)][metric]
                    control = by_key[(0, seed)][metric]
                    differences.append(
                        None
                        if augmented is None or control is None
                        else float(augmented) - float(control)
                    )
                paired_deltas[endpoint][comparison][metric] = _optional_mean_sem(
                    differences
                )

    payload = {
        "status": "completed",
        "competition_compatible": False,
        "run_count": len(rows),
        "training_seeds_per_cell": 4,
        "e2_added_train_sizes": [0, 300, 900, 1800],
        "sampling_draws_per_p1_checkpoint": 8,
        "corruption_draws_per_checkpoint": 8,
        "groups": groups,
        "paired_augmented_minus_e1_only": paired_deltas,
        "summary_tsv": str(summary_tsv),
    }
    summary_json = args.run_dir / "results/summary.json"
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
