#!/usr/bin/env python3
"""Aggregate p1 weights-only extension trajectories and paired deltas."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


SAMPLE_METRICS = (
    "strict_exact_accuracy",
    "official_exact_accuracy",
    "length_exact_accuracy",
    "normalized_edit_accuracy",
)
DIFFUSION_METRICS = (
    "gidd_loss",
    "denoise_all_cross_entropy",
    "denoise_all_token_accuracy",
    "denoise_answer_eos_cross_entropy",
    "denoise_answer_eos_token_accuracy",
    "denoise_pad_cross_entropy",
    "denoise_pad_token_accuracy",
    "denoise_corrupted_answer_eos_cross_entropy",
    "denoise_corrupted_answer_eos_token_accuracy",
    "denoise_corrupted_pad_cross_entropy",
    "denoise_corrupted_pad_token_accuracy",
)
PRIMARY_METRICS = (
    "train_strict_exact_accuracy",
    "test_strict_exact_accuracy",
    "ood_strict_exact_accuracy",
    "heldout_strict_exact_accuracy",
    "train_gidd_loss",
    "test_gidd_loss",
    "ood_gidd_loss",
    "heldout_gidd_loss",
    "train_denoise_answer_eos_cross_entropy",
    "heldout_denoise_answer_eos_cross_entropy",
    "train_denoise_answer_eos_token_accuracy",
    "heldout_denoise_answer_eos_token_accuracy",
    "train_denoise_pad_cross_entropy",
    "heldout_denoise_pad_cross_entropy",
    "train_denoise_pad_token_accuracy",
    "heldout_denoise_pad_token_accuracy",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", required=True, type=Path)
    parser.add_argument("--eval-dir", required=True, type=Path)
    parser.add_argument("--source-eval-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected JSON object: {path}")
    return payload


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value
    return values


def mean(left: float, right: float) -> float:
    return statistics.fmean((left, right))


def evaluation_metrics(result: dict[str, Any]) -> dict[str, float]:
    row: dict[str, float] = {}
    for split in ("train", "test", "ood"):
        split_result = result["splits"][split]
        for metric in SAMPLE_METRICS:
            row[f"{split}_{metric}"] = float(
                split_result["sampling_validation"]["metrics"][metric]["mean"]
            )
        for metric in DIFFUSION_METRICS:
            row[f"{split}_{metric}"] = float(
                split_result["diffusion_validation"]["metrics"][metric]["mean"]
            )
    for metric in (*SAMPLE_METRICS, *DIFFUSION_METRICS):
        row[f"heldout_{metric}"] = mean(
            row[f"test_{metric}"], row[f"ood_{metric}"]
        )
    return row


def lr_multiplier(
    schedule: str,
    step: int,
    horizon: int,
    min_factor: float,
    warmup: float,
    stable: float,
) -> float:
    progress = min(max(step / horizon, 0.0), 1.0)
    if schedule == "source" or schedule == "constant":
        return 1.0
    if schedule == "cosine":
        return min_factor + (1 - min_factor) * 0.5 * (
            1 + math.cos(math.pi * progress)
        )
    if schedule == "wsd":
        if progress < warmup:
            return min_factor + (1 - min_factor) * progress / warmup
        stable_end = warmup + stable
        if progress < stable_end:
            return 1.0
        decay = (progress - stable_end) / (1 - stable_end)
        return min_factor + (1 - min_factor) * 0.5 * (
            1 + math.cos(math.pi * decay)
        )
    raise ValueError(schedule)


def extension_state(
    training_result: dict[str, Any], elapsed: int
) -> dict[str, int | float | None]:
    seed_result = training_result["seeds"][0]
    if elapsed == 420:
        return {
            "actual_extension_seconds": float(seed_result["training_seconds"]),
            "extension_optimizer_steps": int(
                seed_result["completed_training_steps"]
            ),
            "extension_examples_processed": int(
                seed_result["training_examples_processed"]
            ),
            "last_batch_training_loss": seed_result["final_train_loss"],
            "last_batch_training_accuracy": seed_result["final_train_accuracy"],
        }
    records = {
        int(record["requested_seconds"]): record
        for record in seed_result["periodic_checkpoint_records"]
    }
    record = records[elapsed]
    return {
        "actual_extension_seconds": float(record["actual_seconds"]),
        "extension_optimizer_steps": int(record["completed_training_steps"]),
        "extension_examples_processed": int(record["training_examples_processed"]),
        "last_batch_training_loss": record["training_loss"],
        "last_batch_training_accuracy": record["training_accuracy"],
    }


def source_row(
    *, config: dict[str, str], source_result: dict[str, Any]
) -> dict[str, Any]:
    base_lr = float(config["LEARNING_RATE"])
    return {
        "task": config["TASK_ID"],
        "schedule": "source",
        "seed": int(config["TRAINING_SEED"]),
        "extension_seconds": 0,
        "nominal_total_training_seconds": 60,
        "run_id": config["SOURCE_RUN_ID"],
        "source_run_id": config["SOURCE_RUN_ID"],
        "warm_start": "original-60-second-checkpoint",
        "source_optimizer_steps": int(config["SOURCE_OPTIMIZER_STEPS"]),
        "extension_optimizer_steps": 0,
        "total_optimizer_steps": int(config["SOURCE_OPTIMIZER_STEPS"]),
        "source_examples_processed": int(config["SOURCE_EXAMPLES_PROCESSED"]),
        "extension_examples_processed": 0,
        "total_examples_processed": int(config["SOURCE_EXAMPLES_PROCESSED"]),
        "actual_extension_seconds": 0.0,
        "last_batch_training_loss": float(config["SOURCE_FINAL_TRAIN_LOSS"]),
        "last_batch_training_accuracy": None,
        "base_learning_rate": base_lr,
        "lr_multiplier": 1.0,
        "effective_learning_rate": base_lr,
        **evaluation_metrics(source_result),
    }


def extension_row(
    *,
    config: dict[str, str],
    evaluation: dict[str, Any],
    training_result: dict[str, Any],
) -> dict[str, Any]:
    elapsed = int(config["EXTENSION_TIMEPOINT_SECONDS"])
    state = extension_state(training_result, elapsed)
    extension_steps = int(state["extension_optimizer_steps"])
    source_steps = int(config["SOURCE_OPTIMIZER_STEPS"])
    source_examples = int(config["SOURCE_EXAMPLES_PROCESSED"])
    schedule = config["LR_SCHEDULE"]
    base_lr = float(config["LEARNING_RATE"])
    multiplier = lr_multiplier(
        schedule,
        extension_steps,
        int(config["SCHEDULE_HORIZON_STEPS"]),
        float(config["SCHEDULE_MIN_FACTOR"]),
        float(config["WSD_WARMUP_FRACTION"]),
        float(config["WSD_STABLE_FRACTION"]),
    )
    return {
        "task": config["TASK_ID"],
        "schedule": schedule,
        "seed": int(config["TRAINING_SEED"]),
        "extension_seconds": elapsed,
        "nominal_total_training_seconds": int(
            config["NOMINAL_TOTAL_TRAINING_SECONDS"]
        ),
        "run_id": config["EVAL_RUN_ID"],
        "source_run_id": config["SOURCE_RUN_ID"],
        "warm_start": config["WARM_START"],
        "source_optimizer_steps": source_steps,
        **state,
        "total_optimizer_steps": source_steps + extension_steps,
        "source_examples_processed": source_examples,
        "total_examples_processed": (
            source_examples + int(state["extension_examples_processed"])
        ),
        "base_learning_rate": base_lr,
        "lr_multiplier": multiplier,
        "effective_learning_rate": base_lr * multiplier,
        **evaluation_metrics(evaluation),
    }


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    has_control = "control" in rows[0]
    groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["task"]),
            str(row["schedule"]),
            str(row["control"]) if has_control else "",
            int(row["extension_seconds"]),
        )
        groups.setdefault(key, []).append(row)

    identity = {
        "task",
        "schedule",
        "seed",
        "extension_seconds",
        "nominal_total_training_seconds",
        "run_id",
        "source_run_id",
        "warm_start",
        "control",
    }
    numeric = [
        key
        for key, value in rows[0].items()
        if key not in identity and (value is None or isinstance(value, (int, float)))
    ]
    output: list[dict[str, Any]] = []
    for (task, schedule, control, elapsed), group in sorted(groups.items()):
        aggregate: dict[str, Any] = {
            "task": task,
            "schedule": schedule,
            "extension_seconds": elapsed,
            "nominal_total_training_seconds": group[0][
                "nominal_total_training_seconds"
            ],
            "seed_count": len(group),
        }
        if has_control:
            aggregate["control"] = control
        for metric in numeric:
            values = [float(row[metric]) for row in group if row[metric] is not None]
            aggregate[f"{metric}_mean"] = (
                statistics.fmean(values) if values else None
            )
            aggregate[f"{metric}_std"] = (
                statistics.stdev(values) if len(values) > 1 else 0.0 if values else None
            )
            aggregate[f"{metric}_sem"] = (
                statistics.stdev(values) / math.sqrt(len(values))
                if len(values) > 1
                else 0.0 if values else None
            )
        output.append(aggregate)
    return output


def paired_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {
        (
            row["task"],
            row["schedule"],
            int(row["seed"]),
            int(row["extension_seconds"]),
        ): row
        for row in rows
    }
    output: list[dict[str, Any]] = []
    for row in rows:
        schedule = str(row["schedule"])
        elapsed = int(row["extension_seconds"])
        if schedule == "source":
            continue
        source = index[(row["task"], "source", int(row["seed"]), 0)]
        controls = [("source", source)]
        if schedule != "constant":
            controls.append(
                (
                    "constant",
                    index[
                        (
                            row["task"],
                            "constant",
                            int(row["seed"]),
                            elapsed,
                        )
                    ],
                )
            )
        for control_name, control in controls:
            delta = {
                "task": row["task"],
                "schedule": schedule,
                "control": control_name,
                "seed": row["seed"],
                "extension_seconds": elapsed,
                "nominal_total_training_seconds": row[
                    "nominal_total_training_seconds"
                ],
            }
            for metric in PRIMARY_METRICS:
                delta[f"delta_{metric}"] = float(row[metric]) - float(
                    control[metric]
                )
            output.append(delta)
    return output


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    eval_ids = [
        line.strip()
        for line in (args.eval_dir / "configs/run-list.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    rows: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    training_cache: dict[str, dict[str, Any]] = {}
    for eval_id in eval_ids:
        status = (args.eval_dir / "status/runs" / f"{eval_id}.exit-code")
        if not status.is_file() or status.read_text(encoding="utf-8").strip() != "0":
            raise RuntimeError(f"evaluation is not complete: {eval_id}")
        config = load_env(args.eval_dir / "configs/runs" / f"{eval_id}.env")
        source_run = config["SOURCE_RUN_ID"]
        if source_run not in seen_sources:
            rows.append(
                source_row(
                    config=config,
                    source_result=load_json(
                        args.source_eval_root / "results" / f"{source_run}.json"
                    ),
                )
            )
            seen_sources.add(source_run)
        training_run = config["SOURCE_TRAINING_RUN_ID"]
        if training_run not in training_cache:
            training_cache[training_run] = load_json(
                args.training_dir / "results" / f"{training_run}.json"
            )
        rows.append(
            extension_row(
                config=config,
                evaluation=load_json(args.eval_dir / "results" / f"{eval_id}.json"),
                training_result=training_cache[training_run],
            )
        )

    rows.sort(
        key=lambda row: (
            row["task"],
            int(row["seed"]),
            int(row["extension_seconds"]),
            row["schedule"],
        )
    )
    aggregate = aggregate_rows(rows)
    paired = paired_rows(rows)
    paired_aggregate = aggregate_rows(paired)
    write_tsv(args.output_dir / "runs.tsv", rows)
    write_tsv(args.output_dir / "aggregate.tsv", aggregate)
    write_tsv(args.output_dir / "paired_deltas.tsv", paired)
    write_tsv(args.output_dir / "paired_delta_aggregate.tsv", paired_aggregate)

    final_rows = [
        row
        for row in aggregate
        if int(row["extension_seconds"]) == 420
    ]
    winners = {}
    for task in ("e1", "e3"):
        candidates = [row for row in final_rows if row["task"] == task]
        best = max(
            candidates,
            key=lambda row: row["heldout_strict_exact_accuracy_mean"],
        )
        winners[task] = {
            "schedule": best["schedule"],
            "heldout_strict_exact_accuracy_mean": best[
                "heldout_strict_exact_accuracy_mean"
            ],
            "heldout_strict_exact_accuracy_sem": best[
                "heldout_strict_exact_accuracy_sem"
            ],
            "train_strict_exact_accuracy_mean": best[
                "train_strict_exact_accuracy_mean"
            ],
            "train_gidd_loss_mean": best["train_gidd_loss_mean"],
            "heldout_gidd_loss_mean": best["heldout_gidd_loss_mean"],
        }
    summary = {
        "status": "completed",
        "raw_rows": len(rows),
        "source_rows": len(seen_sources),
        "extension_rows": len(rows) - len(seen_sources),
        "training_dir": str(args.training_dir),
        "eval_dir": str(args.eval_dir),
        "final_accuracy_winners": winners,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
