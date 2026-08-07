#!/usr/bin/env python3
"""Validate and summarize a completed 360-cell proper-eval replay."""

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


def _metric(result: dict, split: str, metric: str) -> float:
    return result["splits"][split]["diffusion_validation"]["metrics"][metric][
        "mean"
    ]


def main() -> None:
    args = _parse_args()
    run_ids = [
        line.strip()
        for line in (args.run_dir / "configs/run-list.txt").read_text().splitlines()
        if line.strip()
    ]
    if len(run_ids) != args.expected:
        raise ValueError(f"expected {args.expected} run IDs, found {len(run_ids)}")

    rows = []
    wandb_failures = []
    for run_id in run_ids:
        result_status = int(
            (args.run_dir / "status/runs" / f"{run_id}.exit-code")
            .read_text()
            .strip()
        )
        if result_status != 0:
            raise RuntimeError(f"proper eval failed for {run_id}: {result_status}")
        wandb_status = int(
            (args.run_dir / "status/runs" / f"{run_id}.wandb-exit-code")
            .read_text()
            .strip()
        )
        if wandb_status != 0:
            wandb_failures.append(run_id)
        result = _load_json(args.run_dir / "results" / f"{run_id}.json")
        config = result["run_config"]
        original = result["original_training"]
        train_sample = result["splits"]["train"]["sample"]
        test_sample = result["splits"]["test"]["sample"]
        ood_sample = result["splits"]["ood"]["sample"]
        rows.append(
            {
                "run_id": run_id,
                "depth": int(config["NUM_BLOCKS"]),
                "width": int(config["D_MODEL"]),
                "effective_batch": int(config["EFFECTIVE_BATCH_SIZE"]),
                "lr_index": int(config["LEARNING_RATE_INDEX"]),
                "learning_rate": float(config["LEARNING_RATE"]),
                "parameters": result["model_state_elements"],
                "optimizer_steps": original["completed_training_steps"],
                "final_training_loss": original["final_train_loss"],
                "train_official_correct": train_sample["official_correct"],
                "train_strict_correct": train_sample["strict_correct"],
                "test_official_correct": test_sample["official_correct"],
                "test_strict_correct": test_sample["strict_correct"],
                "ood_official_correct": ood_sample["official_correct"],
                "ood_strict_correct": ood_sample["strict_correct"],
                "official_mean_exact_accuracy": result["score"][
                    "official_mean_exact_accuracy"
                ],
                "strict_mean_exact_accuracy": result["score"][
                    "strict_mean_exact_accuracy"
                ],
                "train_unique_raw_outputs": train_sample["unique_raw_outputs"],
                "test_unique_raw_outputs": test_sample["unique_raw_outputs"],
                "ood_unique_raw_outputs": ood_sample["unique_raw_outputs"],
                "train_gidd_loss": _metric(result, "train", "gidd_loss"),
                "test_gidd_loss": _metric(result, "test", "gidd_loss"),
                "ood_gidd_loss": _metric(result, "ood", "gidd_loss"),
                "train_masked_ce": _metric(
                    result, "train", "denoise_masked_cross_entropy"
                ),
                "test_masked_ce": _metric(
                    result, "test", "denoise_masked_cross_entropy"
                ),
                "ood_masked_ce": _metric(
                    result, "ood", "denoise_masked_cross_entropy"
                ),
                "train_masked_accuracy": _metric(
                    result, "train", "denoise_masked_token_accuracy"
                ),
                "test_masked_accuracy": _metric(
                    result, "test", "denoise_masked_token_accuracy"
                ),
                "ood_masked_accuracy": _metric(
                    result, "ood", "denoise_masked_token_accuracy"
                ),
                "wandb_url": result.get("wandb_url", ""),
            }
        )

    output = args.run_dir / "results/summary.tsv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "completed",
        "run_count": len(rows),
        "single_training_seed": True,
        "validation_draws_per_example": 8,
        "wandb_failure_count": len(wandb_failures),
        "wandb_failures": wandb_failures,
        "summary_tsv": str(output),
    }
    with (args.run_dir / "results/summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
