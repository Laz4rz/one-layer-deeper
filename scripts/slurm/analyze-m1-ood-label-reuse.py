#!/usr/bin/env python3
"""Decompose held-out accuracy by finite-group label reuse."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


METRICS = (
    "test_strict_exact_accuracy",
    "test_reuse_subset_strict_exact_accuracy",
    "test_nonreuse_subset_strict_exact_accuracy",
    "test_correct_fraction_from_reuse_subset",
    "ood_strict_exact_accuracy",
    "ood_reuse_subset_strict_exact_accuracy",
    "ood_nonreuse_subset_strict_exact_accuracy",
    "ood_correct_fraction_from_reuse_subset",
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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--data-workdir",
        default=Path("/fsx/mikolaj/data/one-layer-deeper"),
        type=Path,
    )
    parser.add_argument("--expected", type=int)
    parser.add_argument(
        "--reference-run-id",
        help=(
            "Use this run's training data to define reuse while requiring every "
            "run to have byte-equivalent decoded test/OOD rows"
        ),
    )
    args = parser.parse_args()

    run_ids = [
        line.strip()
        for line in (args.run_dir / "configs/run-list.txt").read_text().splitlines()
        if line.strip()
    ]
    if args.expected is not None and len(run_ids) != args.expected:
        raise ValueError(f"expected {args.expected} runs, found {len(run_ids)}")
    reference_run_id = args.reference_run_id or run_ids[0]
    if reference_run_id not in run_ids:
        raise ValueError(f"reference run is not in run-list: {reference_run_id}")
    first_config = load_env(
        args.run_dir / "configs/runs" / f"{reference_run_id}.env"
    )
    manifest = json.loads((args.run_dir / first_config["MANIFEST"]).read_text())
    dataset_root = args.data_workdir / manifest["data"]["data_root"]
    train_rows = load_jsonl(dataset_root / "train.jsonl")
    heldout_rows = {
        split: load_jsonl(dataset_root / f"{split}.jsonl")
        for split in ("test", "ood")
    }
    train_prompts = {
        (row["modulus"], row["x"], row["time_steps"]) for row in train_rows
    }
    train_input_pairs = {(row["modulus"], row["x"]) for row in train_rows}
    train_by_input_t = {
        (row["modulus"], row["x"], row["time_steps"]): row["result"]
        for row in train_rows
    }
    train_time_steps = sorted({row["time_steps"] for row in train_rows})
    split_metadata: dict[str, dict[str, Any]] = {}
    for split, split_rows in heldout_rows.items():
        prompts = {
            (row["modulus"], row["x"], row["time_steps"])
            for row in split_rows
        }
        input_pairs = {(row["modulus"], row["x"]) for row in split_rows}
        reuse_indices = {
            index
            for index, row in enumerate(split_rows)
            if any(
                train_by_input_t.get((row["modulus"], row["x"], time_steps))
                == row["result"]
                for time_steps in train_time_steps
            )
        }
        split_metadata[split] = {
            "rows": split_rows,
            "reuse_indices": reuse_indices,
            "exact_prompt_overlap": len(train_prompts & prompts),
            "distinct_input_pairs": len(input_pairs),
            "input_pairs_seen_in_train": len(input_pairs & train_input_pairs),
            "nonreuse_count": len(split_rows) - len(reuse_indices),
        }

    def audit_split(result: dict[str, Any], split: str, run_id: str) -> dict[str, Any]:
        metadata = split_metadata[split]
        split_rows = metadata["rows"]
        reuse_indices = metadata["reuse_indices"]
        draws = result["splits"][split]["sampling_validation"]["draws"]
        reuse_correct = 0
        nonreuse_correct = 0
        for draw in draws:
            records = draw["records"]
            if len(records) != len(split_rows):
                raise ValueError(
                    f"{run_id} draw has {len(records)} {split} rows, "
                    f"expected {len(split_rows)}"
                )
            correct_indices = {
                int(record["index"])
                for record in records
                if record["strict_exact"]
            }
            reuse_correct += len(correct_indices & reuse_indices)
            nonreuse_correct += len(correct_indices - reuse_indices)
        draw_count = len(draws)
        total_correct = reuse_correct + nonreuse_correct
        return {
            f"{split}_strict_exact_accuracy": total_correct
            / (len(split_rows) * draw_count),
            f"{split}_reuse_subset_strict_exact_accuracy": (
                reuse_correct / (len(reuse_indices) * draw_count)
                if reuse_indices
                else None
            ),
            f"{split}_nonreuse_subset_strict_exact_accuracy": (
                nonreuse_correct / (metadata["nonreuse_count"] * draw_count)
                if metadata["nonreuse_count"]
                else None
            ),
            f"{split}_correct_fraction_from_reuse_subset": (
                reuse_correct / total_correct if total_correct else None
            ),
            f"{split}_reuse_correct": reuse_correct,
            f"{split}_nonreuse_correct": nonreuse_correct,
            f"{split}_sampling_draws": draw_count,
        }

    rows: list[dict[str, Any]] = []
    for run_id in run_ids:
        source_config = load_env(
            args.run_dir / "configs/runs" / f"{run_id}.env"
        )
        endpoint = source_config["DIFFUSION_ENDPOINT"]
        if endpoint not in {"masked-p0", "uniform-p1"}:
            continue
        source_manifest = json.loads(
            (args.run_dir / source_config["MANIFEST"]).read_text()
        )
        if source_manifest["data"]["data_root"] != manifest["data"]["data_root"]:
            if args.reference_run_id is None:
                raise ValueError(
                    "reuse audit requires a common dataset across runs; "
                    f"{run_id} uses {source_manifest['data']['data_root']}"
                )
            source_dataset_root = (
                args.data_workdir / source_manifest["data"]["data_root"]
            )
            for split, reference_rows in heldout_rows.items():
                source_rows = load_jsonl(source_dataset_root / f"{split}.jsonl")
                if source_rows != reference_rows:
                    raise ValueError(
                        f"{run_id} does not share the reference {split} rows"
                    )
        result_path = args.run_dir / "results" / f"{run_id}.json"
        result = json.loads(result_path.read_text())
        if endpoint == "masked-p0" and "records" not in result["splits"]["test"]["sample"]:
            continue
        config = result["run_config"]
        budget = config.get("TRAINING_BUDGET_SECONDS")
        group = f"{endpoint}/{config['VARIANT']}" + (
            f"/{budget}s" if budget is not None else ""
        )
        row = {
            "run_id": run_id,
            "group": group,
            "endpoint": endpoint,
            "variant": config["VARIANT"],
            "budget_seconds": budget,
            "depth": int(config["NUM_BLOCKS"]),
            "width": int(config["D_MODEL"]),
            "learning_rate": float(config["LEARNING_RATE"]),
            "seed": int(config["TRAINING_SEED"]),
        }
        if endpoint == "uniform-p1":
            for split in ("test", "ood"):
                row.update(audit_split(result, split, run_id))
        else:
            for split in ("test", "ood"):
                sample = result["splits"][split]["sample"]
                result["splits"][split]["sampling_validation"] = {
                    "draws": [{"records": sample["records"]}]
                }
                row.update(audit_split(result, split, run_id))
        rows.append(row)

    output_tsv = args.run_dir / "results/ood-label-reuse.tsv"
    with output_tsv.open("w", encoding="utf-8", newline="") as handle:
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
    payload = {
        "status": "completed",
        "dataset_root": str(dataset_root),
        "reference_run_id": reference_run_id,
        "reference_training_data_only": args.reference_run_id is not None,
        "audited_run_count": len(rows),
        "splits": {
            split: {
                key: value
                for key, value in metadata.items()
                if key not in {"rows", "reuse_indices"}
            }
            | {
                "example_count": len(metadata["rows"]),
                "reuse_subset_count": len(metadata["reuse_indices"]),
            }
            for split, metadata in split_metadata.items()
        },
        "reuse_definition": "held-out target equals a public train target for the same (N,x) at any train time step",
        "groups": groups,
        "rows_tsv": str(output_tsv),
    }
    output_json = args.run_dir / "results/ood-label-reuse.json"
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
