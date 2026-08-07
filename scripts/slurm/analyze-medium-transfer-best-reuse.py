#!/usr/bin/env python3
"""Decompose M2--M5 transfer accuracy by same-input target reuse."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


METRICS = tuple(
    f"{split}_{metric}"
    for split in ("test", "ood")
    for metric in (
        "strict_exact_accuracy",
        "reuse_subset_strict_exact_accuracy",
        "nonreuse_subset_strict_exact_accuracy",
        "correct_fraction_from_reuse_subset",
    )
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value
    return values


def mean_sem(values: list[float | None]) -> dict[str, Any]:
    observed = [float(value) for value in values if value is not None]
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


def audit_split(
    result: dict[str, Any],
    split: str,
    split_rows: list[dict[str, Any]],
    reuse_indices: set[int],
) -> dict[str, Any]:
    draws = result["splits"][split]["sampling_validation"]["draws"]
    reuse_correct = 0
    nonreuse_correct = 0
    for draw in draws:
        records = draw["records"]
        if len(records) != len(split_rows):
            raise ValueError(f"{split} record count mismatch")
        correct = {
            int(record["index"]) for record in records if record["strict_exact"]
        }
        reuse_correct += len(correct & reuse_indices)
        nonreuse_correct += len(correct - reuse_indices)
    draw_count = len(draws)
    total_correct = reuse_correct + nonreuse_correct
    nonreuse_count = len(split_rows) - len(reuse_indices)
    return {
        f"{split}_strict_exact_accuracy": total_correct / (len(split_rows) * draw_count),
        f"{split}_reuse_subset_strict_exact_accuracy": (
            reuse_correct / (len(reuse_indices) * draw_count)
            if reuse_indices
            else None
        ),
        f"{split}_nonreuse_subset_strict_exact_accuracy": (
            nonreuse_correct / (nonreuse_count * draw_count)
            if nonreuse_count
            else None
        ),
        f"{split}_correct_fraction_from_reuse_subset": (
            reuse_correct / total_correct if total_correct else None
        ),
        f"{split}_reuse_correct": reuse_correct,
        f"{split}_nonreuse_correct": nonreuse_correct,
        f"{split}_sampling_draws": draw_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--data-workdir",
        default=Path("/fsx/mikolaj/data/one-layer-deeper"),
        type=Path,
    )
    args = parser.parse_args()
    run_ids = [
        line.strip()
        for line in (args.run_dir / "configs/run-list.txt").read_text().splitlines()
        if line.strip()
    ]
    if len(run_ids) != 32:
        raise ValueError(f"expected 32 runs, found {len(run_ids)}")
    configs = {
        run_id: load_env(args.run_dir / "configs/runs" / f"{run_id}.env")
        for run_id in run_ids
    }

    rows: list[dict[str, Any]] = []
    split_contracts: dict[str, Any] = {}
    for task in ("m2", "m3", "m4", "m5"):
        task_runs = [run_id for run_id in run_ids if configs[run_id]["TASK_ID"] == task]
        reference = task_runs[0]
        manifest = json.loads(
            (args.run_dir / configs[reference]["MANIFEST"]).read_text()
        )
        dataset_root = args.data_workdir / manifest["data"]["data_root"]
        train_rows = load_jsonl(dataset_root / "train.jsonl")
        train_prompts = {
            (int(row["modulus"]), int(row["x"]), int(row["time_steps"]))
            for row in train_rows
        }
        train_by_input: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)
        for row in train_rows:
            train_by_input[(int(row["modulus"]), int(row["x"]))].add(
                tuple(int(token) for token in row["labels"])
            )
        heldout = {
            split: load_jsonl(dataset_root / f"{split}.jsonl")
            for split in ("test", "ood")
        }
        reuse: dict[str, set[int]] = {}
        split_contracts[task] = {"dataset_root": str(dataset_root), "splits": {}}
        for split, split_rows in heldout.items():
            reuse[split] = {
                index
                for index, row in enumerate(split_rows)
                if tuple(int(token) for token in row["labels"])
                in train_by_input.get((int(row["modulus"]), int(row["x"])), set())
            }
            prompts = {
                (int(row["modulus"]), int(row["x"]), int(row["time_steps"]))
                for row in split_rows
            }
            same_input = sum(
                (int(row["modulus"]), int(row["x"])) in train_by_input
                for row in split_rows
            )
            split_contracts[task]["splits"][split] = {
                "example_count": len(split_rows),
                "exact_prompt_overlap": len(prompts & train_prompts),
                "same_input_count": same_input,
                "reuse_subset_count": len(reuse[split]),
                "nonreuse_count": len(split_rows) - len(reuse[split]),
            }

        for run_id in task_runs:
            result = json.loads((args.run_dir / "results" / f"{run_id}.json").read_text())
            config = configs[run_id]
            row: dict[str, Any] = {
                "run_id": run_id,
                "task": task,
                "variant": config["VARIANT"],
                "group": f"{task}/{config['VARIANT']}",
                "seed": int(config["TRAINING_SEED"]),
                "depth": int(config["NUM_BLOCKS"]),
                "width": int(config["D_MODEL"]),
                "learning_rate": float(config["LEARNING_RATE"]),
            }
            for split in ("test", "ood"):
                row.update(audit_split(result, split, heldout[split], reuse[split]))
            rows.append(row)

    output_tsv = args.run_dir / "results/input-pair-target-reuse.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    groups = {
        group: {
            metric: mean_sem([row[metric] for row in rows if row["group"] == group])
            for metric in METRICS
        }
        for group in sorted({row["group"] for row in rows})
    }
    by_key = {(row["task"], row["variant"], row["seed"]): row for row in rows}
    paired: dict[str, Any] = {}
    for task in ("m2", "m3", "m4", "m5"):
        paired[task] = {}
        for metric in METRICS:
            values: list[float] = []
            for seed in (17, 31, 53, 97):
                high = by_key[(task, "m1-xl", seed)][metric]
                low = by_key[(task, "e1-stable", seed)][metric]
                if high is not None and low is not None:
                    values.append(float(high) - float(low))
            paired[task][metric] = mean_sem(values)

    output_json = args.run_dir / "results/input-pair-target-reuse.json"
    output_json.write_text(
        json.dumps(
            {
                "status": "completed",
                "reuse_definition": "held-out target equals a public train target for the same (N,x) at any train time step",
                "split_contracts": split_contracts,
                "groups": groups,
                "paired_m1_xl_minus_e1_stable": paired,
                "rows_tsv": str(output_tsv),
            },
            indent=2,
        )
        + "\n"
    )
    print(output_json)


if __name__ == "__main__":
    main()
