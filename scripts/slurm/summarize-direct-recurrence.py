#!/usr/bin/env python3
"""Aggregate direct-recurrence and DLM/LDDM comparison results."""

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
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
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
        if config.get("model_kind") == "direct":
            family = config["family"]
            training_rows.append(
                {
                    "run_id": config["run_id"],
                    "model_kind": "direct",
                    "family": family,
                    "variant": config.get("variant", ""),
                    "width": config["width"],
                    "blocks": config["physical_blocks"],
                    "train_recurrence": config["train_recurrence"],
                    "learning_rate": config["learning_rate"],
                    "parameters": config["parameters"],
                    "final_loss": result["final_loss"],
                    "training_seconds": result["training_seconds"],
                }
            )
            for row in result["evaluation"]:
                auxiliary = row.get("auxiliary", {})
                evaluation_rows.append(
                    {
                        "run_id": config["run_id"],
                        "model_kind": "direct",
                        "family": family,
                        "variant": config.get("variant", ""),
                        "width": config["width"],
                        "blocks": config["physical_blocks"],
                        "train_recurrence": config["train_recurrence"],
                        "learning_rate": config["learning_rate"],
                        "parameters": config["parameters"],
                        "method": "forward",
                        **row,
                        "dense_block_evaluations": auxiliary.get("dense_block_evaluations"),
                        "logical_block_evaluations": auxiliary.get("logical_block_evaluations"),
                        "mean_token_updates": auxiliary.get("mean_token_updates"),
                        "forward_nfe": auxiliary.get("forward_nfe"),
                        "forward_residual": auxiliary.get("forward_residual"),
                    }
                )
        else:
            family = f"{'lddm' if config['loopholing'] else 'dlm'}_{config['endpoint']}"
            training_rows.append(
                {
                    "run_id": config["run_id"],
                    "model_kind": "diffusion",
                    "family": family,
                    "variant": "loopholing" if config["loopholing"] else "standard",
                    "width": config["width"],
                    "blocks": config["depth"],
                    "train_recurrence": "",
                    "learning_rate": config["learning_rate"],
                    "parameters": config["parameters"],
                    "final_loss": result["final_loss"],
                    "training_seconds": result["training_seconds"],
                }
            )
            for row in result["sampling"]:
                evaluation_rows.append(
                    {
                        "run_id": config["run_id"],
                        "model_kind": "diffusion",
                        "family": family,
                        "variant": "loopholing" if config["loopholing"] else "standard",
                        "width": config["width"],
                        "blocks": config["depth"],
                        "train_recurrence": "",
                        "learning_rate": config["learning_rate"],
                        "parameters": config["parameters"],
                        "method": row["sampler"],
                        "budget": row["budget"],
                        "split": row["split"],
                        "loss": "",
                        "correct": row["correct"],
                        "total": row["total"],
                        "strict_accuracy": row["strict_accuracy"],
                        "seconds": row["seconds"],
                    }
                )

    training_fields = [
        "run_id", "model_kind", "family", "variant", "width", "blocks",
        "train_recurrence", "learning_rate", "parameters", "final_loss",
        "training_seconds",
    ]
    evaluation_fields = [
        "run_id", "model_kind", "family", "variant", "width", "blocks",
        "train_recurrence", "learning_rate", "parameters", "method", "budget",
        "split", "loss", "correct", "total", "strict_accuracy", "seconds",
        "milliseconds_per_example", "peak_memory_bytes", "dense_block_evaluations",
        "logical_block_evaluations", "mean_token_updates", "forward_nfe",
        "forward_residual",
    ]
    write_tsv(args.run_dir / "training-summary.tsv", training_rows, training_fields)
    write_tsv(args.run_dir / "evaluation-summary.tsv", evaluation_rows, evaluation_fields)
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
