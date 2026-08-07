#!/usr/bin/env python3
"""Aggregate the E1 baseline-versus-Loopholing architecture matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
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
    training_rows = []
    sampling_rows = []
    for result in results:
        config = result["config"]
        denoising = result["denoising"]
        training_rows.append(
            {
                "run_id": config["run_id"],
                "endpoint": config["endpoint"],
                "loopholing": config["loopholing"],
                "width": config["width"],
                "depth": config["depth"],
                "parameters": config["parameters"],
                "final_loss": result["final_loss"],
                "training_seconds": result["training_seconds"],
                "first_digit_accuracy": denoising["first_pass"]["digit"],
                "first_eos_accuracy": denoising["first_pass"]["eos"],
                "first_pad_accuracy": denoising["first_pass"]["pad"],
                "conditioned_digit_accuracy": denoising["self_conditioned"]["digit"],
                "conditioned_eos_accuracy": denoising["self_conditioned"]["eos"],
                "conditioned_pad_accuracy": denoising["self_conditioned"]["pad"],
            }
        )
        for evaluation in result["sampling"]:
            sampling_rows.append(
                {
                    "run_id": config["run_id"],
                    "endpoint": config["endpoint"],
                    "loopholing": config["loopholing"],
                    "width": config["width"],
                    "depth": config["depth"],
                    "parameters": config["parameters"],
                    **evaluation,
                }
            )

    write_tsv(
        args.run_dir / "training-summary.tsv",
        training_rows,
        [
            "run_id",
            "endpoint",
            "loopholing",
            "width",
            "depth",
            "parameters",
            "final_loss",
            "training_seconds",
            "first_digit_accuracy",
            "first_eos_accuracy",
            "first_pad_accuracy",
            "conditioned_digit_accuracy",
            "conditioned_eos_accuracy",
            "conditioned_pad_accuracy",
        ],
    )
    write_tsv(
        args.run_dir / "sampling-summary.tsv",
        sampling_rows,
        [
            "run_id",
            "endpoint",
            "loopholing",
            "width",
            "depth",
            "parameters",
            "sampler",
            "budget",
            "split",
            "correct",
            "total",
            "strict_accuracy",
            "seconds",
        ],
    )
    summary = {
        "completed_runs": len(results),
        "expected_runs": 36,
        "training_summary": str(args.run_dir / "training-summary.tsv"),
        "sampling_summary": str(args.run_dir / "sampling-summary.tsv"),
    }
    (args.run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
