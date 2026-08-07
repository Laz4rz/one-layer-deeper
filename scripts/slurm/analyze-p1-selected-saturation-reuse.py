#!/usr/bin/env python3
"""Decompose selected p1 saturation curves by finite-group label reuse."""

from __future__ import annotations

import argparse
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


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value
    return values


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--data-workdir",
        default=Path("/fsx/mikolaj/data/one-layer-deeper"),
        type=Path,
    )
    parser.add_argument("--expected", default=12, type=int)
    parser.add_argument("--collapse-label")
    args = parser.parse_args()

    selections: dict[str, tuple[str, Path, Path]] = {}
    with (args.run_dir / "configs/selection.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            selections[row["run_id"]] = (
                row["selection_label"],
                Path(row["training_run"]),
                Path(row["paired_eval_run"]),
            )
    if len(selections) != args.expected:
        raise ValueError(f"expected {args.expected} selections, found {len(selections)}")

    metadata_by_run: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for run_id, (label, training_run, _) in selections.items():
        label = args.collapse_label or label
        source_config = load_env(training_run / "configs/runs" / f"{run_id}.env")
        manifest = json.loads(
            (training_run / source_config["MANIFEST"]).read_text()
        )
        data_root = Path(manifest["data"]["data_root"])
        if not data_root.is_absolute():
            data_root = args.data_workdir / data_root
        train_rows = load_jsonl(data_root / "train.jsonl")
        train_by_input_t = {
            (row["modulus"], row["x"], row["time_steps"]): row["result"]
            for row in train_rows
        }
        train_time_steps = sorted({row["time_steps"] for row in train_rows})
        split_metadata: dict[str, Any] = {}
        for split in ("test", "ood"):
            split_rows = load_jsonl(data_root / f"{split}.jsonl")
            reuse_indices = {
                index
                for index, row in enumerate(split_rows)
                if any(
                    train_by_input_t.get(
                        (row["modulus"], row["x"], time_steps)
                    )
                    == row["result"]
                    for time_steps in train_time_steps
                )
            }
            split_metadata[split] = {
                "example_count": len(split_rows),
                "reuse_indices": reuse_indices,
                "reuse_subset_count": len(reuse_indices),
                "nonreuse_count": len(split_rows) - len(reuse_indices),
            }
        metadata_by_run[run_id] = {
            "dataset_root": str(data_root),
            "splits": split_metadata,
        }

        result = json.loads((args.run_dir / "results" / f"{run_id}.json").read_text())
        seed = int(result["seed"])
        for point in result["points"]:
            row: dict[str, Any] = {
                "run_id": run_id,
                "selection_label": label,
                "seed": seed,
                "sampling_steps": int(point["sampling_steps"]),
            }
            for split in ("test", "ood"):
                meta = split_metadata[split]
                reuse_correct = 0
                nonreuse_correct = 0
                draws = point["splits"][split]["draws"]
                for draw in draws:
                    correct_indices = {
                        int(record["index"])
                        for record in draw["records"]
                        if record["strict_exact"]
                    }
                    reuse_correct += len(correct_indices & meta["reuse_indices"])
                    nonreuse_correct += len(correct_indices - meta["reuse_indices"])
                total_correct = reuse_correct + nonreuse_correct
                draw_count = len(draws)
                row[f"{split}_strict_exact_accuracy"] = total_correct / (
                    meta["example_count"] * draw_count
                )
                row[f"{split}_reuse_subset_strict_exact_accuracy"] = (
                    reuse_correct / (meta["reuse_subset_count"] * draw_count)
                )
                row[f"{split}_nonreuse_subset_strict_exact_accuracy"] = (
                    nonreuse_correct / (meta["nonreuse_count"] * draw_count)
                )
                row[f"{split}_correct_fraction_from_reuse_subset"] = (
                    reuse_correct / total_correct if total_correct else None
                )
            rows.append(row)

    output_tsv = args.run_dir / "results/ood-label-reuse.tsv"
    with output_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    labels = sorted({row["selection_label"] for row in rows})
    steps = sorted({row["sampling_steps"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})
    by_key = {
        (row["selection_label"], row["sampling_steps"], row["seed"]): row
        for row in rows
    }
    groups = {
        f"{label}/steps-{step}": {
            metric: mean_sem(
                [by_key[(label, step, seed)][metric] for seed in seeds]
            )
            for metric in METRICS
        }
        for label in labels
        for step in steps
    }
    paired_step_deltas = {
        f"{label}/steps-{step}-minus-4": {
            metric: mean_sem(
                [
                    float(by_key[(label, step, seed)][metric])
                    - float(by_key[(label, 4, seed)][metric])
                    if by_key[(label, step, seed)][metric] is not None
                    and by_key[(label, 4, seed)][metric] is not None
                    else None
                    for seed in seeds
                ]
            )
            for metric in METRICS
        }
        for label in labels
        for step in steps
        if step != 4
    }
    payload = {
        "status": "completed",
        "run_count": len(selections),
        "training_seeds_per_regime": len(seeds),
        "selection_labels": labels,
        "sampling_steps": steps,
        "reuse_definition": "held-out target equals a source-train target for the same (N,x) at any train time step",
        "metadata_by_run": {
            run_id: {
                "dataset_root": metadata["dataset_root"],
                "splits": {
                    split: {
                        key: value
                        for key, value in split_meta.items()
                        if key != "reuse_indices"
                    }
                    for split, split_meta in metadata["splits"].items()
                },
            }
            for run_id, metadata in metadata_by_run.items()
        },
        "groups": groups,
        "paired_step_deltas": paired_step_deltas,
        "rows_tsv": str(output_tsv),
    }
    output_json = args.run_dir / "results/ood-label-reuse.json"
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
