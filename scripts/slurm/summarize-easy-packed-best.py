#!/usr/bin/env python3
"""Summarize corrected Easy packed-GIDD results against legacy controls."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


SEEDS = (17, 31, 53, 97)
TASKS = ("e1", "e2", "e3", "e4", "e5")
ENDPOINTS = ("p0", "p1")
METRICS = (
    "train_strict",
    "test_strict",
    "ood_strict",
    "heldout_strict",
    "heldout_length",
    "heldout_edit",
    "heldout_gidd",
    "optimizer_steps",
    "training_examples",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", required=True, type=Path)
    parser.add_argument("--training-root", required=True, type=Path)
    parser.add_argument("--legacy-e1-tsv", required=True, type=Path)
    parser.add_argument("--legacy-transfer-tsv", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-tsv", required=True, type=Path)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def _summary(values_by_seed: dict[int, float]) -> dict[str, Any]:
    if tuple(sorted(values_by_seed)) != SEEDS:
        raise ValueError(f"unexpected seeds: {sorted(values_by_seed)}")
    values = [values_by_seed[seed] for seed in SEEDS]
    std = statistics.stdev(values)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "seed_std": std,
        "seed_sem": std / math.sqrt(len(values)),
        "values_by_seed": {
            str(seed): values_by_seed[seed] for seed in SEEDS
        },
    }


def _sampling(result: dict[str, Any], split: str, metric: str) -> float:
    return float(
        result["splits"][split]["sampling_validation"]["metrics"][metric][
            "mean"
        ]
    )


def _diffusion(result: dict[str, Any], split: str, metric: str) -> float:
    return float(
        result["splits"][split]["diffusion_validation"]["metrics"][metric][
            "mean"
        ]
    )


def _new_rows(args: argparse.Namespace) -> dict[tuple[str, str, int], dict]:
    rows: dict[tuple[str, str, int], dict] = {}
    for path in sorted((args.evaluation_root / "results").glob("*.json")):
        result = _load_json(path)
        config = result["run_config"]
        task = str(config["TASK_ID"])
        endpoint = (
            "p0" if config["DIFFUSION_ENDPOINT"] == "masked-p0" else "p1"
        )
        seed = int(result["seed"])
        training = _load_json(
            args.training_root / "results" / f"{path.stem}.json"
        )["seeds"][0]
        test_strict = _sampling(result, "test", "strict_exact_accuracy")
        ood_strict = _sampling(result, "ood", "strict_exact_accuracy")
        row = {
            "run_id": path.stem,
            "task": task,
            "endpoint": endpoint,
            "seed": seed,
            "train_strict": _sampling(
                result, "train", "strict_exact_accuracy"
            ),
            "test_strict": test_strict,
            "ood_strict": ood_strict,
            "heldout_strict": (test_strict + ood_strict) / 2,
            "heldout_length": statistics.fmean(
                _sampling(result, split, "length_exact_accuracy")
                for split in ("test", "ood")
            ),
            "heldout_edit": statistics.fmean(
                _sampling(result, split, "normalized_edit_accuracy")
                for split in ("test", "ood")
            ),
            "heldout_gidd": statistics.fmean(
                _diffusion(result, split, "gidd_loss")
                for split in ("test", "ood")
            ),
            "optimizer_steps": float(training["completed_training_steps"]),
            "training_examples": float(training["training_examples_processed"]),
            "sampling_draws": int(result["sampling_draws"]),
            "corruption_draws": int(result["validation_draws"]),
        }
        key = (task, endpoint, seed)
        if key in rows:
            raise ValueError(f"duplicate new result: {key}")
        rows[key] = row
    expected = len(TASKS) * len(ENDPOINTS) * len(SEEDS)
    if len(rows) != expected:
        raise ValueError(f"expected {expected} new results, found {len(rows)}")
    return rows


def _legacy_rows(args: argparse.Namespace) -> dict[tuple[str, str, int], dict]:
    rows: dict[tuple[str, str, int], dict] = {}
    for path, default_task in (
        (args.legacy_e1_tsv, "e1"),
        (args.legacy_transfer_tsv, None),
    ):
        with path.open(encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle, delimiter="\t"):
                task = default_task or raw["task"]
                if task not in ("e1", "e2", "e3", "e5"):
                    continue
                endpoint = "p0" if raw["endpoint"] == "masked-p0" else "p1"
                if default_task == "e1" and raw.get("variant") != "control":
                    continue
                seed = int(raw["seed"])
                rows[(task, endpoint, seed)] = {
                    "train_strict": float(raw["train_strict_exact_accuracy"]),
                    "heldout_strict": float(
                        raw["heldout_strict_exact_accuracy"]
                    ),
                }
    expected = 4 * len(ENDPOINTS) * len(SEEDS)
    if len(rows) != expected:
        raise ValueError(f"expected {expected} legacy results, found {len(rows)}")
    return rows


def main() -> None:
    args = _parse_args()
    new = _new_rows(args)
    legacy = _legacy_rows(args)
    groups: dict[str, Any] = {}
    for task in TASKS:
        for endpoint in ENDPOINTS:
            group_rows = [new[(task, endpoint, seed)] for seed in SEEDS]
            group = {
                metric: _summary(
                    {seed: new[(task, endpoint, seed)][metric] for seed in SEEDS}
                )
                for metric in METRICS
            }
            if task != "e4":
                group["corrected_minus_legacy"] = {
                    metric: _summary(
                        {
                            seed: new[(task, endpoint, seed)][metric]
                            - legacy[(task, endpoint, seed)][metric]
                            for seed in SEEDS
                        }
                    )
                    for metric in ("train_strict", "heldout_strict")
                }
            group["sampling_draws"] = group_rows[0]["sampling_draws"]
            group["corruption_draws"] = group_rows[0]["corruption_draws"]
            groups[f"{task}/{endpoint}"] = group

    p1_minus_p0 = {
        task: {
            metric: _summary(
                {
                    seed: new[(task, "p1", seed)][metric]
                    - new[(task, "p0", seed)][metric]
                    for seed in SEEDS
                }
            )
            for metric in ("train_strict", "test_strict", "ood_strict", "heldout_strict")
        }
        for task in TASKS
    }
    payload = {
        "status": "completed",
        "training_root": str(args.training_root.resolve()),
        "evaluation_root": str(args.evaluation_root.resolve()),
        "training_seeds": list(SEEDS),
        "run_count": len(new),
        "groups": groups,
        "paired_p1_minus_p0": p1_minus_p0,
        "rows": [new[key] for key in sorted(new)],
        "legacy_sources": {
            "e1": str(args.legacy_e1_tsv.resolve()),
            "e2_e3_e5": str(args.legacy_transfer_tsv.resolve()),
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    columns = [
        "task",
        "endpoint",
        "train_strict_mean",
        "train_strict_seed_sem",
        "test_strict_mean",
        "test_strict_seed_sem",
        "ood_strict_mean",
        "ood_strict_seed_sem",
        "heldout_strict_mean",
        "heldout_strict_seed_sem",
        "corrected_minus_legacy_train_mean",
        "corrected_minus_legacy_train_seed_sem",
        "corrected_minus_legacy_heldout_mean",
        "corrected_minus_legacy_heldout_seed_sem",
        "heldout_length_mean",
        "heldout_edit_mean",
        "heldout_gidd_mean",
        "optimizer_steps_mean",
        "training_examples_mean",
        "sampling_draws",
        "corruption_draws",
    ]
    with args.output_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for task in TASKS:
            for endpoint in ENDPOINTS:
                group = groups[f"{task}/{endpoint}"]
                delta = group.get("corrected_minus_legacy", {})
                writer.writerow(
                    {
                        "task": task,
                        "endpoint": endpoint,
                        **{
                            f"{metric}_mean": group[metric]["mean"]
                            for metric in (
                                "train_strict",
                                "test_strict",
                                "ood_strict",
                                "heldout_strict",
                                "heldout_length",
                                "heldout_edit",
                                "heldout_gidd",
                                "optimizer_steps",
                                "training_examples",
                            )
                        },
                        **{
                            f"{metric}_seed_sem": group[metric]["seed_sem"]
                            for metric in (
                                "train_strict",
                                "test_strict",
                                "ood_strict",
                                "heldout_strict",
                            )
                        },
                        "corrected_minus_legacy_train_mean": (
                            delta.get("train_strict", {}).get("mean")
                        ),
                        "corrected_minus_legacy_train_seed_sem": (
                            delta.get("train_strict", {}).get("seed_sem")
                        ),
                        "corrected_minus_legacy_heldout_mean": (
                            delta.get("heldout_strict", {}).get("mean")
                        ),
                        "corrected_minus_legacy_heldout_seed_sem": (
                            delta.get("heldout_strict", {}).get("seed_sem")
                        ),
                        "sampling_draws": group["sampling_draws"],
                        "corruption_draws": group["corruption_draws"],
                    }
                )
    print(f"Wrote {args.output_json}")
    print(f"Wrote {args.output_tsv}")


if __name__ == "__main__":
    main()
