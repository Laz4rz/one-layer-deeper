#!/usr/bin/env python3
"""Summarize paired E1/E3 diffusion pilots."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


TASKS = ("e1", "e3")
ENDPOINTS = ("p0", "p1")
SEEDS = (17, 31)
METRICS = (
    "final_train_loss",
    "optimizer_steps",
    "train_strict",
    "test_strict",
    "ood_strict",
    "heldout_strict",
    "train_gidd_loss",
    "train_denoise_cross_entropy",
    "train_denoise_token_accuracy",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-training-root", required=True, type=Path)
    parser.add_argument("--reference-evaluation-root", required=True, type=Path)
    parser.add_argument("--candidate-training-root", required=True, type=Path)
    parser.add_argument("--candidate-evaluation-root", required=True, type=Path)
    parser.add_argument("--reference-label", required=True)
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--reference-name", default="reference")
    parser.add_argument("--candidate-name", default="candidate")
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-tsv", required=True, type=Path)
    return parser.parse_args()


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        result = json.load(handle)
    if not isinstance(result, dict):
        raise TypeError(f"expected JSON object: {path}")
    return result


def _mean_sem(values: list[float]) -> dict[str, float | int]:
    std = statistics.stdev(values)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "seed_std": std,
        "seed_sem": std / math.sqrt(len(values)),
    }


def _sampling(result: dict[str, Any], split: str) -> float:
    return float(
        result["splits"][split]["sampling_validation"]["metrics"]
        ["strict_exact_accuracy"]["mean"]
    )


def _diffusion(result: dict[str, Any], split: str, metric: str) -> float:
    return float(
        result["splits"][split]["diffusion_validation"]["metrics"]
        [metric]["mean"]
    )


def _row(
    training_root: Path,
    evaluation_root: Path,
    task: str,
    endpoint: str,
    seed: int,
    variant: str,
    label: str,
) -> dict[str, Any]:
    stem = f"{endpoint}-{task}-{label}-seed{seed}"
    training = _load(training_root / "results" / f"{stem}.json")["seeds"][0]
    evaluation = _load(evaluation_root / "results" / f"{stem}.json")
    test = _sampling(evaluation, "test")
    ood = _sampling(evaluation, "ood")
    return {
        "task": task,
        "endpoint": endpoint,
        "seed": seed,
        "variant": variant,
        "run_id": stem,
        "final_train_loss": float(training["final_train_loss"]),
        "optimizer_steps": float(training["completed_training_steps"]),
        "train_strict": _sampling(evaluation, "train"),
        "test_strict": test,
        "ood_strict": ood,
        "heldout_strict": (test + ood) / 2,
        "train_gidd_loss": _diffusion(evaluation, "train", "gidd_loss"),
        "train_denoise_cross_entropy": _diffusion(
            evaluation, "train", "denoise_masked_cross_entropy"
        ),
        "train_denoise_token_accuracy": _diffusion(
            evaluation, "train", "denoise_masked_token_accuracy"
        ),
    }


def main() -> None:
    args = _parse_args()
    rows: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for task in TASKS:
        for endpoint in ENDPOINTS:
            for seed in SEEDS:
                for variant, training_root, evaluation_root, label in (
                    (
                        "reference",
                        args.reference_training_root,
                        args.reference_evaluation_root,
                        args.reference_label,
                    ),
                    (
                        "candidate",
                        args.candidate_training_root,
                        args.candidate_evaluation_root,
                        args.candidate_label,
                    ),
                ):
                    rows[(task, endpoint, seed, variant)] = _row(
                        training_root,
                        evaluation_root,
                        task,
                        endpoint,
                        seed,
                        variant,
                        label,
                    )

    groups: dict[str, Any] = {}
    for task in TASKS:
        for endpoint in ENDPOINTS:
            key = f"{task}/{endpoint}"
            groups[key] = {}
            for variant in ("reference", "candidate"):
                groups[key][variant] = {
                    metric: _mean_sem(
                        [rows[(task, endpoint, seed, variant)][metric] for seed in SEEDS]
                    )
                    for metric in METRICS
                }
            groups[key]["candidate_minus_reference"] = {
                metric: _mean_sem(
                    [
                        rows[(task, endpoint, seed, "candidate")][metric]
                        - rows[(task, endpoint, seed, "reference")][metric]
                        for seed in SEEDS
                    ]
                )
                for metric in METRICS
            }

    payload = {
        "status": "completed",
        "reference": {
            "name": args.reference_name,
            "label": args.reference_label,
            "training_root": str(args.reference_training_root.resolve()),
            "evaluation_root": str(args.reference_evaluation_root.resolve()),
        },
        "candidate": {
            "name": args.candidate_name,
            "label": args.candidate_label,
            "training_root": str(args.candidate_training_root.resolve()),
            "evaluation_root": str(args.candidate_evaluation_root.resolve()),
        },
        "tasks": list(TASKS),
        "endpoints": list(ENDPOINTS),
        "seeds": list(SEEDS),
        "groups": groups,
        "rows": [rows[key] for key in sorted(rows)],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    columns = ["task", "endpoint"]
    for metric in METRICS:
        columns.extend(
            (
                f"reference_{metric}_mean",
                f"candidate_{metric}_mean",
                f"delta_{metric}_mean",
                f"delta_{metric}_seed_sem",
            )
        )
    with args.output_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for task in TASKS:
            for endpoint in ENDPOINTS:
                group = groups[f"{task}/{endpoint}"]
                row: dict[str, Any] = {"task": task, "endpoint": endpoint}
                for metric in METRICS:
                    row[f"reference_{metric}_mean"] = group["reference"][metric]["mean"]
                    row[f"candidate_{metric}_mean"] = group["candidate"][metric]["mean"]
                    row[f"delta_{metric}_mean"] = group["candidate_minus_reference"][metric]["mean"]
                    row[f"delta_{metric}_seed_sem"] = group["candidate_minus_reference"][metric]["seed_sem"]
                writer.writerow(row)


if __name__ == "__main__":
    main()
