#!/usr/bin/env python3
"""Summarize the current-contract E1/E3 p0/p1 scaling grid."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


DIGIT_IDS = frozenset(range(7, 17))
INTERNAL_EOS = 17
INTERNAL_PAD = 18
METRICS = (
    "model_state_elements",
    "optimizer_steps",
    "training_examples_processed",
    "training_seconds",
    "final_train_loss",
    "train_strict",
    "test_strict",
    "ood_strict",
    "heldout_strict",
    "fit_gap",
    "heldout_length_exact",
    "heldout_edit_accuracy",
    "heldout_syntactically_valid",
    "heldout_public_control",
    "heldout_pad_before_eos",
    "heldout_missing_eos",
    "heldout_empty",
    "heldout_mean_prediction_length",
    "heldout_mean_target_length",
    "heldout_mean_top_mode_share",
    "heldout_mean_unique_ratio",
    "train_gidd_loss",
    "heldout_gidd_loss",
    "train_answer_eos_ce",
    "heldout_answer_eos_ce",
    "train_answer_eos_accuracy",
    "heldout_answer_eos_accuracy",
    "train_pad_ce",
    "heldout_pad_ce",
    "train_pad_accuracy",
    "heldout_pad_accuracy",
    "train_corrupted_answer_eos_ce",
    "heldout_corrupted_answer_eos_ce",
    "train_corrupted_answer_eos_accuracy",
    "heldout_corrupted_answer_eos_accuracy",
    "train_corrupted_pad_ce",
    "heldout_corrupted_pad_ce",
    "train_corrupted_pad_accuracy",
    "heldout_corrupted_pad_accuracy",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", required=True, type=Path)
    parser.add_argument("--evaluation-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def _load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            key, value = line.split("=", 1)
            values[key] = value
    return values


def _status(path: Path) -> int | None:
    if not path.exists():
        return None
    return int(path.read_text(encoding="utf-8").strip())


def _sample_metric(result: dict[str, Any], split: str, metric: str) -> float:
    return float(
        result["splits"][split]["sampling_validation"]["metrics"][metric][
            "mean"
        ]
    )


def _diffusion_metric(
    result: dict[str, Any], split: str, metric: str
) -> float:
    return float(
        result["splits"][split]["diffusion_validation"]["metrics"][metric][
            "mean"
        ]
    )


def _heldout_diffusion(result: dict[str, Any], metric: str) -> float:
    return statistics.fmean(
        _diffusion_metric(result, split, metric) for split in ("test", "ood")
    )


def _health(result: dict[str, Any]) -> dict[str, float | int]:
    counts: Counter[str] = Counter()
    prediction_tokens = 0
    target_tokens = 0
    top_mode_shares: list[float] = []
    unique_ratios: list[float] = []
    for split in ("test", "ood"):
        draws = result["splits"][split]["sampling_validation"]["draws"]
        for draw in draws:
            example_count = int(draw["example_count"])
            frequencies = draw["raw_output_frequencies"]
            top_mode_shares.append(
                int(frequencies[0]["count"]) / example_count
            )
            unique_ratios.append(int(draw["unique_raw_outputs"]) / example_count)
            for record in draw["records"]:
                prediction = [int(token) for token in record["prediction_tokens"]]
                target = [int(token) for token in record["target_tokens"]]
                canvas = [int(token) for token in record["sampled_canvas"]]
                prefix = (
                    canvas[: canvas.index(INTERNAL_EOS)]
                    if INTERNAL_EOS in canvas
                    else canvas
                )
                counts["examples"] += 1
                counts["syntactically_valid"] += int(
                    bool(prediction)
                    and all(token in DIGIT_IDS for token in prediction)
                )
                counts["public_control"] += int(
                    any(0 <= token <= 6 for token in prediction)
                )
                counts["pad_before_eos"] += int(INTERNAL_PAD in prefix)
                counts["missing_eos"] += int(INTERNAL_EOS not in canvas)
                counts["empty"] += int(not prediction)
                prediction_tokens += len(prediction)
                target_tokens += len(target)
    denominator = counts["examples"]
    if denominator == 0:
        raise ValueError("held-out health has no example-draw records")
    return {
        "heldout_example_draw_count": denominator,
        "heldout_syntactically_valid": counts["syntactically_valid"]
        / denominator,
        "heldout_public_control": counts["public_control"] / denominator,
        "heldout_pad_before_eos": counts["pad_before_eos"] / denominator,
        "heldout_missing_eos": counts["missing_eos"] / denominator,
        "heldout_empty": counts["empty"] / denominator,
        "heldout_mean_prediction_length": prediction_tokens / denominator,
        "heldout_mean_target_length": target_tokens / denominator,
        "heldout_mean_top_mode_share": statistics.fmean(top_mode_shares),
        "heldout_mean_unique_ratio": statistics.fmean(unique_ratios),
    }


def _completed_row(
    config: dict[str, str],
    training: dict[str, Any],
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    seed_result = training["seeds"][0]
    train_strict = _sample_metric(evaluation, "train", "strict_exact_accuracy")
    test_strict = _sample_metric(evaluation, "test", "strict_exact_accuracy")
    ood_strict = _sample_metric(evaluation, "ood", "strict_exact_accuracy")
    heldout_strict = statistics.fmean((test_strict, ood_strict))
    diffusion_names = {
        "gidd_loss": "gidd_loss",
        "answer_eos_ce": "denoise_answer_eos_cross_entropy",
        "answer_eos_accuracy": "denoise_answer_eos_token_accuracy",
        "pad_ce": "denoise_pad_cross_entropy",
        "pad_accuracy": "denoise_pad_token_accuracy",
        "corrupted_answer_eos_ce": (
            "denoise_corrupted_answer_eos_cross_entropy"
        ),
        "corrupted_answer_eos_accuracy": (
            "denoise_corrupted_answer_eos_token_accuracy"
        ),
        "corrupted_pad_ce": "denoise_corrupted_pad_cross_entropy",
        "corrupted_pad_accuracy": "denoise_corrupted_pad_token_accuracy",
    }
    row: dict[str, Any] = {
        "model_state_elements": int(seed_result["model_state_elements"]),
        "optimizer_steps": int(seed_result["completed_training_steps"]),
        "training_examples_processed": int(
            seed_result["training_examples_processed"]
        ),
        "training_seconds": float(seed_result["training_seconds"]),
        "final_train_loss": float(seed_result["final_train_loss"]),
        "train_strict": train_strict,
        "test_strict": test_strict,
        "ood_strict": ood_strict,
        "heldout_strict": heldout_strict,
        "fit_gap": train_strict - heldout_strict,
        "heldout_length_exact": statistics.fmean(
            _sample_metric(evaluation, split, "length_exact_accuracy")
            for split in ("test", "ood")
        ),
        "heldout_edit_accuracy": statistics.fmean(
            _sample_metric(evaluation, split, "normalized_edit_accuracy")
            for split in ("test", "ood")
        ),
        **_health(evaluation),
    }
    for output_name, source_name in diffusion_names.items():
        row[f"train_{output_name}"] = _diffusion_metric(
            evaluation, "train", source_name
        )
        row[f"heldout_{output_name}"] = _heldout_diffusion(
            evaluation, source_name
        )
    return row


def _mean_sem(values: list[float]) -> dict[str, float | int | None]:
    mean = statistics.fmean(values)
    if len(values) < 2:
        return {"n": len(values), "mean": mean, "seed_std": None, "seed_sem": None}
    std = statistics.stdev(values)
    return {
        "n": len(values),
        "mean": mean,
        "seed_std": std,
        "seed_sem": std / math.sqrt(len(values)),
    }


def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _parse_args()
    rows: list[dict[str, Any]] = []
    for config_path in sorted((args.training_root / "configs/runs").glob("*.env")):
        run_id = config_path.stem
        config = _load_env(config_path)
        train_status = _status(
            args.training_root / "status/runs" / f"{run_id}.exit-code"
        )
        eval_status = _status(
            args.evaluation_root / "status/runs" / f"{run_id}.exit-code"
        )
        row: dict[str, Any] = {
            "run_id": run_id,
            "status": "pending",
            "training_status": train_status,
            "evaluation_status": eval_status,
            "task": config["TASK_ID"],
            "endpoint": config["DIFFUSION_ENDPOINT"],
            "seed": int(config["TRAINING_SEED"]),
            "depth": int(config["NUM_BLOCKS"]),
            "width": int(config["D_MODEL"]),
            "heads": int(config["NUM_HEADS"]),
            "learning_rate": float(config["LEARNING_RATE"]),
            "learning_rate_index": int(config["LEARNING_RATE_INDEX"]),
            "batch_size": int(config["EFFECTIVE_BATCH_SIZE"]),
        }
        training_path = args.training_root / "results" / f"{run_id}.json"
        evaluation_path = args.evaluation_root / "results" / f"{run_id}.json"
        if train_status not in (None, 0):
            row["status"] = "training_failed"
        elif eval_status == 125:
            row["status"] = "evaluation_skipped"
        elif eval_status not in (None, 0):
            row["status"] = "evaluation_failed"
        elif evaluation_path.exists() and training_path.exists():
            row["status"] = "completed"
            row.update(
                _completed_row(
                    config,
                    _load_json(training_path),
                    _load_json(evaluation_path),
                )
            )
        elif train_status == 0:
            row["status"] = "evaluation_pending"
        rows.append(row)

    complete = [row for row in rows if row["status"] == "completed"]
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in complete:
        key = (
            row["task"],
            row["endpoint"],
            row["depth"],
            row["width"],
            row["learning_rate"],
            row["learning_rate_index"],
        )
        groups[key].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    aggregate_payload: dict[str, Any] = {}
    for key, group_rows in sorted(groups.items()):
        task, endpoint, depth, width, learning_rate, lr_index = key
        aggregate: dict[str, Any] = {
            "task": task,
            "endpoint": endpoint,
            "depth": depth,
            "width": width,
            "learning_rate": learning_rate,
            "learning_rate_index": lr_index,
            "seed_count": len(group_rows),
            "seeds": sorted(int(row["seed"]) for row in group_rows),
        }
        payload_metrics: dict[str, Any] = {}
        for metric in METRICS:
            values = [float(row[metric]) for row in group_rows]
            summary = _mean_sem(values)
            payload_metrics[metric] = summary
            aggregate[f"{metric}_mean"] = summary["mean"]
            aggregate[f"{metric}_seed_std"] = summary["seed_std"]
            aggregate[f"{metric}_seed_sem"] = summary["seed_sem"]
        aggregate_rows.append(aggregate)
        aggregate_payload[
            f"{task}/{endpoint}/d{depth}-w{width}/lr{lr_index:02d}"
        ] = {
            "seeds": aggregate["seeds"],
            "metrics": payload_metrics,
        }

    best_by_architecture: list[dict[str, Any]] = []
    architecture_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(
        list
    )
    for row in aggregate_rows:
        architecture_groups[
            (row["task"], row["endpoint"], row["depth"], row["width"])
        ].append(row)
    for key, candidates in sorted(architecture_groups.items()):
        best = max(
            candidates,
            key=lambda row: (
                int(row["seed_count"] == 3),
                float(row["heldout_strict_mean"]),
                -float(row["learning_rate"]),
            ),
        )
        best_by_architecture.append(dict(best))

    best_overall: list[dict[str, Any]] = []
    endpoint_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in aggregate_rows:
        endpoint_groups[(str(row["task"]), str(row["endpoint"]))].append(row)
    for _, candidates in sorted(endpoint_groups.items()):
        best_overall.append(
            dict(
                max(
                    candidates,
                    key=lambda row: (
                        int(row["seed_count"] == 3),
                        float(row["heldout_strict_mean"]),
                        -float(row["learning_rate"]),
                    ),
                )
            )
        )

    status_counts = Counter(str(row["status"]) for row in rows)
    payload = {
        "status": "completed" if len(complete) == len(rows) else "partial",
        "training_root": str(args.training_root.resolve()),
        "evaluation_root": str(args.evaluation_root.resolve()),
        "expected_runs": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
        "evidence_contract": {
            "tasks": ["e1", "e3"],
            "endpoints": ["masked-p0", "uniform-p1"],
            "seeds": [17, 31, 53],
            "primary_metric": "equal-weight test/OOD strict exact accuracy",
            "seed_interval": "standard error across three training seeds",
            "p0_sampling_draws": 1,
            "p1_sampling_draws": 8,
            "corruption_draws": 8,
        },
        "groups": aggregate_payload,
        "best_by_architecture": best_by_architecture,
        "best_overall": best_overall,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    _write_tsv(args.output_dir / "runs.tsv", rows)
    if aggregate_rows:
        _write_tsv(args.output_dir / "aggregate.tsv", aggregate_rows)
        _write_tsv(
            args.output_dir / "best-by-architecture.tsv", best_by_architecture
        )
        _write_tsv(args.output_dir / "best-overall.tsv", best_overall)


if __name__ == "__main__":
    main()
