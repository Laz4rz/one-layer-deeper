#!/usr/bin/env python3
"""Audit E1 exact accuracy on same-(N,x) cyclic target-reuse subsets."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def mean_sem(values: list[float]) -> dict[str, Any]:
    std = statistics.stdev(values)
    return {
        "n": len(values), "mean": statistics.fmean(values),
        "seed_std": std, "seed_sem": std / math.sqrt(len(values)), "values": values,
    }


def records_for(result: dict[str, Any], endpoint: str, split: str) -> list[dict[str, Any]]:
    if endpoint == "masked-p0":
        return result["splits"][split]["sample"]["records"]
    return [
        record
        for draw in result["splits"][split]["sampling_validation"]["draws"]
        for record in draw["records"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-prefix", default="input-pair-target-reuse")
    args = parser.parse_args()

    train = load_jsonl(args.dataset_root / "train.jsonl")
    prior: dict[tuple[int, int], set[tuple[int, ...]]] = {}
    for row in train:
        prior.setdefault((int(row["modulus"]), int(row["x"])), set()).add(tuple(row["labels"]))
    datasets = {split: load_jsonl(args.dataset_root / f"{split}.jsonl") for split in ("test", "ood")}
    reuse = {
        split: [
            tuple(row["labels"]) in prior.get((int(row["modulus"]), int(row["x"])), set())
            for row in rows
        ]
        for split, rows in datasets.items()
    }
    counts = {split: sum(flags) for split, flags in reuse.items()}
    if counts != {"test": 7, "ood": 8}:
        raise ValueError(f"unexpected reuse counts: {counts}")

    rows: list[dict[str, Any]] = []
    for path in sorted((args.run_dir / "results").glob("*.json")):
        result = json.loads(path.read_text())
        if "run_config" not in result:
            continue
        config = result["run_config"]
        endpoint = config["DIFFUSION_ENDPOINT"]
        row: dict[str, Any] = {
            "run_id": result["run_id"],
            "endpoint": endpoint,
            "condition": config["LENGTH_RESAMPLING"],
            "seed": int(config["TRAINING_SEED"]),
        }
        for split in ("test", "ood"):
            records = records_for(result, endpoint, split)
            flags = reuse[split]
            selected = {
                "reuse": [record for record in records if flags[int(record["index"])]],
                "nonreuse": [record for record in records if not flags[int(record["index"])]],
                "all": records,
            }
            for subset, subset_records in selected.items():
                row[f"{split}_{subset}_strict_exact_accuracy"] = statistics.fmean(
                    int(record["strict_exact"]) for record in subset_records
                )
            total_correct = sum(int(record["strict_exact"]) for record in records)
            reuse_correct = sum(int(record["strict_exact"]) for record in selected["reuse"])
            row[f"{split}_correct_fraction_from_reuse_subset"] = (
                reuse_correct / total_correct if total_correct else 0.0
            )
        rows.append(row)

    output_tsv = args.run_dir / "results" / f"{args.output_prefix}.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    metrics = tuple(key for key in rows[0] if key.startswith(("test_", "ood_")))
    groups = {
        f"{endpoint}/{condition}": {
            metric: mean_sem([
                float(row[metric]) for row in rows
                if row["endpoint"] == endpoint and row["condition"] == condition
            ])
            for metric in metrics
        }
        for endpoint, condition in sorted({(row["endpoint"], row["condition"]) for row in rows})
    }
    by_key = {(row["endpoint"], row["condition"], row["seed"]): row for row in rows}
    seeds = sorted({row["seed"] for row in rows})
    paired = {
        f"{endpoint}/{condition}-minus-natural": {
            metric: mean_sem([
                float(by_key[(endpoint, condition, seed)][metric])
                - float(by_key[(endpoint, "natural", seed)][metric])
                for seed in seeds
            ])
            for metric in metrics
        }
        for endpoint in sorted({row["endpoint"] for row in rows})
        for condition in sorted({row["condition"] for row in rows if row["condition"] != "natural"})
    }
    payload = {
        "status": "completed",
        "reuse_definition": "held-out target equals a public-train target for the same (N,x) at any train time step",
        "reference_training_data_only": True,
        "reuse_counts": counts,
        "groups": groups,
        "paired_condition_minus_natural": paired,
        "rows_tsv": str(output_tsv),
    }
    output_json = args.run_dir / "results" / f"{args.output_prefix}.json"
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
