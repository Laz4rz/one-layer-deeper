#!/usr/bin/env python3
"""Decompose final eight-seed E1 endpoint errors by t and target length."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


METRICS = (
    "strict_exact_accuracy",
    "length_exact_accuracy",
    "normalized_edit_accuracy",
    "digit_accuracy_given_correct_length",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def mean_sem(values: list[float]) -> dict[str, Any]:
    std = statistics.stdev(values)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "seed_std": std,
        "seed_sem": std / math.sqrt(len(values)),
        "values": values,
    }


def records_for(result: dict[str, Any], endpoint: str, split: str) -> list[list[dict[str, Any]]]:
    if endpoint == "masked-p0":
        return [result["splits"][split]["sample"]["records"]]
    return [
        draw["records"]
        for draw in result["splits"][split]["sampling_validation"]["draws"]
    ]


def summarize_records(
    draws: list[list[dict[str, Any]]],
    dataset_rows: list[dict[str, Any]],
    dimension: str,
    value: int,
) -> dict[str, float | int]:
    selected: list[dict[str, Any]] = []
    for draw in draws:
        for record in draw:
            row = dataset_rows[int(record["index"])]
            group_value = row["time_steps"] if dimension == "time_steps" else len(row["labels"])
            if group_value == value:
                selected.append(record)
    total = len(selected)
    if total == 0:
        raise ValueError(f"empty group {dimension}={value}")
    length_selected = [record for record in selected if record["length_exact"]]
    digit_total = sum(len(record["target_tokens"]) for record in length_selected)
    digit_correct = sum(
        sum(
            int(prediction == target)
            for prediction, target in zip(record["prediction_tokens"], record["target_tokens"])
        )
        for record in length_selected
    )
    return {
        "prediction_count": total,
        "strict_exact_accuracy": sum(int(record["strict_exact"]) for record in selected) / total,
        "length_exact_accuracy": len(length_selected) / total,
        "normalized_edit_accuracy": statistics.fmean(float(record["normalized_edit_accuracy"]) for record in selected),
        "digit_accuracy_given_correct_length": digit_correct / digit_total if digit_total else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", action="append", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if len(args.wave) != 2:
        raise ValueError("exactly two evaluation waves are required")
    dataset = {split: load_jsonl(args.data_root / f"{split}.jsonl") for split in ("test", "ood")}

    rows: list[dict[str, Any]] = []
    for wave_index, wave in enumerate(args.wave, start=1):
        for result_path in sorted((wave / "results").glob("*.json")):
            if result_path.name in {
                "summary.json",
                "ood-label-reuse.json",
                "combined-eight-seed.json",
            }:
                continue
            result = json.loads(result_path.read_text())
            if "run_config" not in result:
                continue
            endpoint = result["run_config"]["DIFFUSION_ENDPOINT"]
            seed = int(result["run_config"]["TRAINING_SEED"])
            for split in ("test", "ood"):
                draws = records_for(result, endpoint, split)
                dimensions = {
                    "time_steps": sorted({int(row["time_steps"]) for row in dataset[split]}),
                    "target_length": sorted({len(row["labels"]) for row in dataset[split]}),
                }
                for dimension, values in dimensions.items():
                    for value in values:
                        summary = summarize_records(draws, dataset[split], dimension, value)
                        rows.append(
                            {
                                "wave": wave_index,
                                "endpoint": endpoint,
                                "seed": seed,
                                "split": split,
                                "dimension": dimension,
                                "value": value,
                                **summary,
                            }
                        )
    seeds = sorted({row["seed"] for row in rows})
    if len(seeds) != 8:
        raise ValueError(f"expected eight seeds, found {len(seeds)}")
    by_key = {
        (row["endpoint"], row["seed"], row["split"], row["dimension"], row["value"]): row
        for row in rows
    }
    cells = sorted({(row["split"], row["dimension"], row["value"]) for row in rows})
    groups = {
        f"{endpoint}/{split}/{dimension}/{value}": {
            metric: mean_sem(
                [float(by_key[(endpoint, seed, split, dimension, value)][metric]) for seed in seeds]
            )
            for metric in METRICS
        }
        for endpoint in ("masked-p0", "uniform-p1")
        for split, dimension, value in cells
    }
    paired = {
        f"{split}/{dimension}/{value}": {
            metric: mean_sem(
                [
                    float(by_key[("uniform-p1", seed, split, dimension, value)][metric])
                    - float(by_key[("masked-p0", seed, split, dimension, value)][metric])
                    for seed in seeds
                ]
            )
            for metric in METRICS
        }
        for split, dimension, value in cells
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_tsv = args.output_dir / "error-profile-eight-seed.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "status": "completed",
        "training_seeds": seeds,
        "p1_sampling_draws_per_seed": 8,
        "p0_sampling_draws_per_seed": 1,
        "training_seed_is_inference_unit": True,
        "groups": groups,
        "paired_p1_minus_p0": paired,
        "rows_tsv": str(output_tsv),
    }
    output_json = args.output_dir / "error-profile-eight-seed.json"
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
