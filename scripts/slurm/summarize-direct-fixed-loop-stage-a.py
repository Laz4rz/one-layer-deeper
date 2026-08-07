#!/usr/bin/env python3
"""Aggregate direct fixed-loop checkpoint-screen results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--expected-runs", default=300, type=int)
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--output-prefix", default="stage-a")
    parser.add_argument(
        "--allowed-failure",
        action="append",
        default=[],
        help="Run ID whose nonzero status is expected and should not fail aggregation.",
    )
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    grid_path = args.grid or args.run_dir / "configs/stage-a-grid.tsv"
    grid = {row["run_id"]: row for row in read_tsv(grid_path)}
    results = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((args.run_dir / "results").glob("*.json"))
    ]
    rows = []
    training_rows = []
    for result in results:
        config = result["config"]
        grid_row = grid[config["run_id"]]
        checkpoints = {entry["label"]: entry for entry in result["checkpoints"]}
        grouped: dict[tuple[str, int], dict[str, dict]] = {}
        for evaluation in result["evaluations"]:
            key = (evaluation["checkpoint_label"], evaluation["inference_recurrence"])
            grouped.setdefault(key, {})[evaluation["split"]] = evaluation
        for (label, inference_recurrence), splits in grouped.items():
            if set(splits) != {"train", "test", "ood"}:
                raise ValueError(f"incomplete split evaluation for {config['run_id']} {label}")
            checkpoint = checkpoints[label]
            rows.append(
                {
                    "run_id": config["run_id"],
                    "task_id": config["task_id"],
                    "profile": grid_row["profile"],
                    "width": config["width"],
                    "physical_blocks": config["physical_blocks"],
                    "train_recurrence": config["train_recurrence"],
                    "heads": config["heads"],
                    "batch_size": config["batch_size"],
                    "learning_rate": config["learning_rate"],
                    "schedule": config["schedule"],
                    "warmup_fraction": config["warmup_fraction"],
                    "lr_min_factor": config["lr_min_factor"],
                    "train_sampling": config.get("train_sampling", "without_replacement"),
                    "parameters": config["parameters"],
                    "checkpoint_label": label,
                    "checkpoint_fraction": checkpoint["target_fraction"],
                    "checkpoint_elapsed_seconds": checkpoint["elapsed_seconds"],
                    "checkpoint_step": checkpoint["step"],
                    "inference_recurrence": inference_recurrence,
                    "train_accuracy": splits["train"]["strict_accuracy"],
                    "test_accuracy": splits["test"]["strict_accuracy"],
                    "ood_accuracy": splits["ood"]["strict_accuracy"],
                    "heldout_mean_accuracy": (
                        splits["test"]["strict_accuracy"] + splits["ood"]["strict_accuracy"]
                    ) / 2,
                    "train_total": splits["train"]["total"],
                    "test_total": splits["test"]["total"],
                    "ood_total": splits["ood"]["total"],
                }
            )
        final_trace = result["training_trace"][-1] if result["training_trace"] else {}
        training_rows.append(
            {
                "run_id": config["run_id"], "task_id": config["task_id"],
                "profile": grid_row["profile"], "parameters": config["parameters"],
                "train_sampling": config.get("train_sampling", "without_replacement"),
                "actual_steps": result["actual_steps"],
                "actual_elapsed_seconds": result["actual_elapsed_seconds"],
                "final_loss": final_trace.get("loss"),
                "final_token_accuracy": final_trace.get("token_accuracy"),
                "final_strict_batch_accuracy": final_trace.get("strict_batch_accuracy"),
            }
        )
    rows.sort(key=lambda row: (row["task_id"], row["run_id"], row["checkpoint_fraction"]))
    checkpoint_screen = args.run_dir / f"{args.output_prefix}-checkpoint-screen.tsv"
    training_summary = args.run_dir / f"{args.output_prefix}-training-summary.tsv"
    summary_path = args.run_dir / f"{args.output_prefix}-summary.json"
    write_tsv(checkpoint_screen, rows)
    write_tsv(training_summary, training_rows)
    failed = [
        path.stem.removesuffix(".exit-code")
        for path in sorted((args.run_dir / "status/runs").glob("*.exit-code"))
        if path.read_text(encoding="utf-8").strip() != "0"
    ]
    unexpected_failed = sorted(set(failed) - set(args.allowed_failure))
    missing_allowed_failures = sorted(set(args.allowed_failure) - set(failed))
    summary = {
        "expected_runs": args.expected_runs,
        "completed_runs": len(results),
        "failed_runs": failed,
        "allowed_failed_runs": sorted(args.allowed_failure),
        "unexpected_failed_runs": unexpected_failed,
        "missing_allowed_failures": missing_allowed_failures,
        "checkpoint_screen_rows": len(rows),
        "grid": str(grid_path),
        "training_summary": str(training_summary),
        "checkpoint_screen": str(checkpoint_screen),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    if unexpected_failed or missing_allowed_failures or len(results) != args.expected_runs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
