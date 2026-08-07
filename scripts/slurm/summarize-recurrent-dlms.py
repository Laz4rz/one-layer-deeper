#!/usr/bin/env python3
"""Aggregate recurrent-DLM training and inner/outer sampling results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--expected-runs", required=True, type=int)
    return parser.parse_args()


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    results = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((args.run_dir / "results").glob("*.json"))
    ]
    training_rows = []
    evaluation_rows = []
    for result in results:
        config = result["config"]
        variant = "loopholing" if config["loopholing"] else "standard"
        final_trace = result["training_trace"][-1]
        diagnostic = result["denoising"]
        training_rows.append(
            {
                "run_id": config["run_id"],
                "endpoint": config["endpoint"],
                "variant": variant,
                "width": config["width"],
                "physical_blocks": config["physical_blocks"],
                "train_inner_recurrence": config["inner_recurrence"],
                "train_inner_block_evaluations": config["inner_block_evaluations"],
                "learning_rate": config["learning_rate"],
                "parameters": config["parameters"],
                "final_loss": result["final_loss"],
                "final_supervised_token_accuracy": final_trace[
                    "supervised_token_accuracy"
                ],
                "first_pass_all_token_accuracy": diagnostic["first_pass"]["all"],
                "self_conditioned_all_token_accuracy": diagnostic[
                    "self_conditioned"
                ]["all"],
                "training_seconds": result["training_seconds"],
            }
        )
        for row in result["sampling"]:
            evaluation_rows.append(
                {
                    "run_id": config["run_id"],
                    "endpoint": config["endpoint"],
                    "variant": variant,
                    "width": config["width"],
                    "physical_blocks": config["physical_blocks"],
                    "train_inner_recurrence": config["inner_recurrence"],
                    "learning_rate": config["learning_rate"],
                    "parameters": config["parameters"],
                    **row,
                }
            )

    training_fields = [
        "run_id", "endpoint", "variant", "width", "physical_blocks",
        "train_inner_recurrence", "train_inner_block_evaluations",
        "learning_rate", "parameters", "final_loss",
        "final_supervised_token_accuracy", "first_pass_all_token_accuracy",
        "self_conditioned_all_token_accuracy", "training_seconds",
    ]
    evaluation_fields = [
        "run_id", "endpoint", "variant", "width", "physical_blocks",
        "train_inner_recurrence", "learning_rate", "parameters", "sampler",
        "inner_recurrence", "outer_steps", "denoiser_calls",
        "physical_block_evaluations", "split", "correct", "total",
        "strict_accuracy", "seconds", "milliseconds_per_example",
        "peak_memory_bytes",
    ]
    write_tsv(args.run_dir / "training-summary.tsv", training_rows, training_fields)
    write_tsv(
        args.run_dir / "evaluation-summary.tsv", evaluation_rows, evaluation_fields
    )

    failed = []
    for path in sorted((args.run_dir / "status" / "runs").glob("*.exit-code")):
        if path.read_text(encoding="utf-8").strip() != "0":
            failed.append(path.stem.removesuffix(".exit-code"))
    summary = {
        "completed_runs": len(results),
        "expected_runs": args.expected_runs,
        "failed_runs": failed,
        "training_summary": str(args.run_dir / "training-summary.tsv"),
        "evaluation_summary": str(args.run_dir / "evaluation-summary.tsv"),
    }
    (args.run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    if failed or len(results) != args.expected_runs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
