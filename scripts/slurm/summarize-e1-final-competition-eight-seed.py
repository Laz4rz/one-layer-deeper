#!/usr/bin/env python3
"""Combine two identical-contract four-seed E1 endpoint validations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any


METRICS = (
    "heldout_strict_exact_accuracy",
    "test_strict_exact_accuracy",
    "ood_strict_exact_accuracy",
    "test_nonreuse_subset_strict_exact_accuracy",
    "ood_nonreuse_subset_strict_exact_accuracy",
    "heldout_gidd_loss",
    "train_strict_exact_accuracy",
    "optimizer_steps",
    "training_examples_processed",
    "training_seconds",
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def mean_sem(values: list[float]) -> dict[str, Any]:
    std = statistics.stdev(values)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "seed_std": std,
        "seed_sem": std / math.sqrt(len(values)),
        "values": values,
    }


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", action="append", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if len(args.wave) != 2:
        raise ValueError("exactly two four-seed waves are required")

    rows: list[dict[str, Any]] = []
    source_hashes: dict[str, set[str]] = {"masked-p0": set(), "uniform-p1": set()}
    data_roots: set[str] = set()
    contract_fields: dict[str, set[tuple[str, ...]]] = {
        "masked-p0": set(),
        "uniform-p1": set(),
    }
    for wave_index, wave in enumerate(args.wave, start=1):
        summary = read_tsv(wave / "results/summary.tsv")
        reuse = {
            (row["endpoint"], int(row["seed"])): row
            for row in read_tsv(wave / "results/ood-label-reuse.tsv")
        }
        for row in summary:
            endpoint = row["endpoint"]
            seed = int(row["seed"])
            run_id = row["run_id"]
            result = json.loads((wave / "results" / f"{run_id}.json").read_text())
            original = result["original_training"]
            config = result["run_config"]
            manifest = json.loads((wave / config["MANIFEST"]).read_text())
            data_roots.add(manifest["data"]["data_root"])
            submission = wave / config["SUBMISSION"]
            source_hashes[endpoint].add(digest(submission))
            contract_fields[endpoint].add(
                tuple(
                    config[key]
                    for key in (
                        "NUM_BLOCKS",
                        "D_MODEL",
                        "PHYSICAL_BATCH_SIZE",
                        "LEARNING_RATE",
                        "WEIGHT_DECAY",
                        "MIN_LOSS_WEIGHT",
                        "TIME_CONDITIONING",
                        "WARMUP_STEPS",
                        "LR_MIN_FACTOR",
                        "TRAINING_BUDGET_SECONDS",
                    )
                )
            )
            reuse_row = reuse[(endpoint, seed)]
            rows.append(
                {
                    "wave": wave_index,
                    "run_id": run_id,
                    "endpoint": endpoint,
                    "seed": seed,
                    "heldout_strict_exact_accuracy": float(row["heldout_strict_exact_accuracy"]),
                    "test_strict_exact_accuracy": float(row["test_strict_exact_accuracy"]),
                    "ood_strict_exact_accuracy": float(row["ood_strict_exact_accuracy"]),
                    "test_nonreuse_subset_strict_exact_accuracy": float(reuse_row["test_nonreuse_subset_strict_exact_accuracy"]),
                    "ood_nonreuse_subset_strict_exact_accuracy": float(reuse_row["ood_nonreuse_subset_strict_exact_accuracy"]),
                    "heldout_gidd_loss": float(row["heldout_gidd_loss"]),
                    "train_strict_exact_accuracy": float(row["train_strict_exact_accuracy"]),
                    "optimizer_steps": int(row["optimizer_steps"]),
                    "training_examples_processed": int(row["training_examples_processed"]),
                    "training_seconds": float(original["training_seconds"]),
                }
            )
    seeds = sorted({row["seed"] for row in rows})
    if len(rows) != 16 or len(seeds) != 8:
        raise ValueError(f"expected 16 rows and 8 seeds, found {len(rows)} and {len(seeds)}")
    if len(data_roots) != 1:
        raise ValueError(f"dataset roots differ: {data_roots}")
    if any(len(values) != 1 for values in source_hashes.values()):
        raise ValueError(f"submission sources differ across waves: {source_hashes}")
    if any(len(values) != 1 for values in contract_fields.values()):
        raise ValueError(f"run contracts differ across waves: {contract_fields}")

    by_key = {(row["endpoint"], row["seed"]): row for row in rows}
    groups = {
        endpoint: {
            metric: mean_sem(
                [float(by_key[(endpoint, seed)][metric]) for seed in seeds]
            )
            for metric in METRICS
        }
        for endpoint in ("masked-p0", "uniform-p1")
    }
    paired = {
        metric: mean_sem(
            [
                float(by_key[("uniform-p1", seed)][metric])
                - float(by_key[("masked-p0", seed)][metric])
                for seed in seeds
            ]
        )
        for metric in METRICS
    }
    wave_groups = {
        f"wave-{wave_index}/{endpoint}": {
            metric: mean_sem(
                [
                    float(row[metric])
                    for row in rows
                    if row["wave"] == wave_index and row["endpoint"] == endpoint
                ]
            )
            for metric in METRICS
        }
        for wave_index in (1, 2)
        for endpoint in ("masked-p0", "uniform-p1")
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_tsv = args.output_dir / "combined-eight-seed.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "status": "completed",
        "competition_compatible": True,
        "contract_verified": True,
        "dataset_root": next(iter(data_roots)),
        "source_sha256": {key: next(iter(value)) for key, value in source_hashes.items()},
        "training_seeds": seeds,
        "groups": groups,
        "paired_p1_minus_p0": paired,
        "wave_groups": wave_groups,
        "rows_tsv": str(output_tsv),
    }
    output_json = args.output_dir / "combined-eight-seed.json"
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
