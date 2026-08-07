#!/usr/bin/env python3
"""Validate and summarize a completed 360-cell accuracy audit."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--expected", default=360, type=int)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return payload


def _metric(metrics: dict[str, Any], key: str) -> Any:
    value = metrics[key]
    return "" if value is None else value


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
    breakdown_rows: list[dict[str, Any]] = []
    wandb_failures: list[str] = []
    for run_id in run_ids:
        status = int(
            (args.run_dir / "status/runs" / f"{run_id}.exit-code")
            .read_text()
            .strip()
        )
        if status != 0:
            raise RuntimeError(f"accuracy audit failed for {run_id}: {status}")
        wandb_status = int(
            (args.run_dir / "status/runs" / f"{run_id}.wandb-exit-code")
            .read_text()
            .strip()
        )
        if wandb_status != 0:
            wandb_failures.append(run_id)
        result = _load_json(args.run_dir / "results" / f"{run_id}.json")
        config = result["run_config"]
        row: dict[str, Any] = {
            "run_id": run_id,
            "depth": int(config["NUM_BLOCKS"]),
            "width": int(config["D_MODEL"]),
            "effective_batch": int(config["EFFECTIVE_BATCH_SIZE"]),
            "lr_index": int(config["LEARNING_RATE_INDEX"]),
            "learning_rate": float(config["LEARNING_RATE"]),
            "parameters": result["model_state_elements"],
        }
        for split in ("train", "test", "ood"):
            metrics = result["splits"][split]["metrics"]
            for key in (
                "official_correct",
                "strict_correct",
                "strict_exact_accuracy",
                "length_correct",
                "length_exact_accuracy",
                "normalized_edit_accuracy",
                "mean_edit_distance",
                "length_matched_digit_correct",
                "length_matched_digit_count",
                "digit_accuracy_given_correct_length",
                "suffix_only_correct",
            ):
                row[f"{split}_{key}"] = _metric(metrics, key)
            for grouping, groups in (
                ("target_length", result["splits"][split]["by_target_length"]),
                ("time_steps", result["splits"][split]["by_time_steps"]),
            ):
                for group_value, group_metrics in groups.items():
                    breakdown_rows.append(
                        {
                            "run_id": run_id,
                            "depth": row["depth"],
                            "width": row["width"],
                            "effective_batch": row["effective_batch"],
                            "learning_rate": row["learning_rate"],
                            "split": split,
                            "grouping": grouping,
                            "group_value": group_value,
                            **{
                                key: _metric(group_metrics, key)
                                for key in (
                                    "example_count",
                                    "strict_correct",
                                    "strict_exact_accuracy",
                                    "length_correct",
                                    "length_exact_accuracy",
                                    "normalized_edit_accuracy",
                                    "length_matched_digit_correct",
                                    "length_matched_digit_count",
                                    "digit_accuracy_given_correct_length",
                                )
                            },
                        }
                    )
        row.update(
            {
                "official_mean_exact_accuracy": result["score"][
                    "official_exact_accuracy"
                ],
                "strict_mean_exact_accuracy": result["score"][
                    "strict_exact_accuracy"
                ],
                "length_mean_exact_accuracy": result["score"][
                    "length_exact_accuracy"
                ],
                "normalized_edit_mean_accuracy": result["score"][
                    "normalized_edit_accuracy"
                ],
                "wandb_url": result.get("wandb_url", ""),
            }
        )
        rows.append(row)

    summary_path = args.run_dir / "results/summary.tsv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    breakdown_path = args.run_dir / "results/breakdowns.tsv"
    with breakdown_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(breakdown_rows[0]), delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(breakdown_rows)
    summary = {
        "status": "completed",
        "run_count": len(rows),
        "single_training_seed": True,
        "wandb_failure_count": len(wandb_failures),
        "wandb_failures": wandb_failures,
        "summary_tsv": str(summary_path),
        "breakdowns_tsv": str(breakdown_path),
    }
    with (args.run_dir / "results/summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
