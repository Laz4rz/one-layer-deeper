#!/usr/bin/env python3
"""Create exact-value tables from completed DLMS sweep cells."""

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
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    results = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((args.run_dir / "results").glob("*.json"))
    ]
    run_rows = []
    trace_rows = []
    accuracy_rows = []
    for result in results:
        config = result["config"]
        common = {
            "run_id": config["run_id"],
            "task": config.get("task", "easy1"),
            "endpoint": config["endpoint"],
            "implementation": config["implementation"],
            "configured_learning_rate": config["learning_rate"],
            "width": config["width"],
            "depth": config["depth"],
            "heads": config["heads"],
            "pad_loss_weight": config["pad_loss_weight"],
            "parameters": config["parameters"],
            "seed": config["seed"],
            "canvas_length": config.get("canvas_length", 5),
            "sampling_budget": config["sampling_budget"],
        }
        run_rows.append(
            {
                **common,
                "completed_training_steps": result["completed_training_steps"],
                "training_examples_processed": result[
                    "training_examples_processed"
                ],
                "training_seconds": result["training_seconds"],
                "final_train_loss": result["final_train_loss"],
                "status": result["status"],
            }
        )
        trace_rows.extend({**common, **row} for row in result["training_trace"])
        accuracy_rows.extend({**common, **row} for row in result["evaluations"])

    run_fields = [
        "run_id",
        "task",
        "endpoint",
        "implementation",
        "configured_learning_rate",
        "width",
        "depth",
        "heads",
        "pad_loss_weight",
        "parameters",
        "seed",
        "canvas_length",
        "sampling_budget",
        "completed_training_steps",
        "training_examples_processed",
        "training_seconds",
        "final_train_loss",
        "status",
    ]
    trace_fields = [
        "run_id",
        "task",
        "endpoint",
        "implementation",
        "configured_learning_rate",
        "width",
        "depth",
        "heads",
        "pad_loss_weight",
        "parameters",
        "seed",
        "canvas_length",
        "sampling_budget",
        "step",
        "elapsed_seconds",
        "examples_processed",
        "loss",
        "pad_loss_unweighted",
        "pad_loss_weighted",
        "nonpad_loss",
        "digit_loss",
        "eos_loss",
        "supervised_token_accuracy",
        "pad_token_accuracy",
        "nonpad_token_accuracy",
        "pad_token_fraction",
        "grad_norm",
        "learning_rate",
        "loophole_self_conditioned",
        "loophole_input_rms",
        "loophole_output_rms",
    ]
    accuracy_fields = [
        "run_id",
        "task",
        "endpoint",
        "implementation",
        "configured_learning_rate",
        "width",
        "depth",
        "heads",
        "pad_loss_weight",
        "parameters",
        "seed",
        "canvas_length",
        "sampling_budget",
        "sampler",
        "split",
        "correct",
        "total",
        "strict_exact_accuracy",
        "denoiser_calls",
        "seconds",
    ]
    for row in trace_rows:
        for field in trace_fields:
            row.setdefault(field, None)
    write_tsv(args.run_dir / "run-summary.tsv", run_rows, run_fields)
    write_tsv(args.run_dir / "training-trace.tsv", trace_rows, trace_fields)
    write_tsv(args.run_dir / "accuracy-summary.tsv", accuracy_rows, accuracy_fields)

    completed = len(results)
    summary = {
        "status": "complete" if completed == args.expected_runs else "partial",
        "completed_runs": completed,
        "expected_runs": args.expected_runs,
        "missing_runs": args.expected_runs - completed,
        "run_summary": str(args.run_dir / "run-summary.tsv"),
        "training_trace": str(args.run_dir / "training-trace.tsv"),
        "accuracy_summary": str(args.run_dir / "accuracy-summary.tsv"),
    }
    (args.run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
