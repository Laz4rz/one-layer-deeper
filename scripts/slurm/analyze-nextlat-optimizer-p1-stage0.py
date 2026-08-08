#!/usr/bin/env python3
"""Fail-closed train-only analysis for the minimal NextLat optimizer screen."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

CONFIG_IDS = ("A0", "A1", "M0", "M1", "L0", "L1", "R0", "R1")
SEEDS = (601, 607)
FAMILIES = ("fused_adamw", "muon", "lion", "radam")
EXPECTED_STATE = {
    "fused_adamw": 31_000_159,
    "muon": 15_550_020,
    "lion": 15_500_052,
    "radam": 31_000_159,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def read_tasks(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def validate_runtime_data(root: Path) -> dict[str, Any]:
    data = (
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    files = sorted(path.name for path in data.iterdir() if path.is_file())
    sealed = files == ["dataset_config.json", "train.jsonl", "train_probe.jsonl"]
    if sealed:
        train_lines = (data / "train.jsonl").read_bytes().splitlines(keepends=True)
        if (data / "train_probe.jsonl").read_bytes() != b"".join(train_lines[:32]):
            raise ValueError("train probe is not the first 32 physical train records")
        return {
            "status": "sealed-train-only",
            "runtime_files": files,
            "selection_inputs": ["structured train trajectory", "final train loss"],
            "evaluation_outcomes_used": False,
            "id_present": False,
            "ood_present": False,
        }
    # The sole historical root predates sealing. Its official payloads may be
    # reanalyzed, but this analyzer deliberately never projects evaluation or
    # score fields. New roots are required to be physically train-only.
    setup = root / "env/setup.txt"
    if (
        setup.is_file()
        and "slurm_job_id=20227" in (root / "env/runtime.txt").read_text()
    ):
        return {
            "status": "historical-unsealed-reanalysis-only",
            "runtime_files": files,
            "selection_inputs": ["structured train trajectory", "final train loss"],
            "evaluation_outcomes_used": False,
            "id_present": "test.jsonl" in files,
            "ood_present": "ood.jsonl" in files,
        }
    raise ValueError(f"minimal Stage 0 runtime data is not train-only: {files}")


def load_run(root: Path, task: dict[str, str], *, historical: bool) -> dict[str, Any]:
    run_id = task["run_id"]
    status = root / "status/runs" / f"{run_id}.exit-code"
    if not status.is_file() or status.read_text().strip() != "0":
        raise ValueError(f"{run_id}: worker lifecycle failed")
    result_path = root / "results/runs" / f"{run_id}.official.json"
    result = json.loads(result_path.read_text())
    if len(result.get("seeds", [])) != 1:
        raise ValueError(f"{run_id}: official seed coverage changed")
    seed = result["seeds"][0]
    if int(seed["seed"]) != int(task["seed"]):
        raise ValueError(f"{run_id}: official seed identity changed")
    if (
        int(seed["optimizer_state_elements_after_first_step"])
        != EXPECTED_STATE[task["optimizer_kind"]]
    ):
        raise ValueError(f"{run_id}: optimizer state count changed")
    seconds = float(seed["training_seconds"])
    final_loss = float(seed["final_train_loss"])
    if not 59.5 <= seconds <= 61.5 or not math.isfinite(final_loss):
        raise ValueError(f"{run_id}: timed fit contract changed")
    evaluation_splits = set(seed.get("evaluation", {}))
    if historical:
        if evaluation_splits != {"test", "ood"}:
            raise ValueError(f"{run_id}: historical split coverage changed")
    elif evaluation_splits != {"train_probe"}:
        raise ValueError(f"{run_id}: non-train evaluation appeared")
    training = [
        item
        for item in result.get("structured_metrics", [])
        if item.get("type") == "train"
    ]
    if not training or int(training[0]["step"]) != 1:
        raise ValueError(f"{run_id}: structured train trajectory is incomplete")
    trajectory = {
        int(item["step"]): float(item["loss"])
        for item in training
        if math.isfinite(float(item["loss"]))
    }
    if len(trajectory) != len(training) or final_loss >= trajectory[1]:
        raise ValueError(f"{run_id}: train fit is not finite and decreasing")
    return {
        "run_id": run_id,
        "seed": int(task["seed"]),
        "completed_training_steps": int(seed["completed_training_steps"]),
        "training_seconds": seconds,
        "final_train_loss": final_loss,
        "train_loss_checkpoints": {
            str(step): trajectory[step] for step in sorted(trajectory)
        },
        "result_sha256": sha256(result_path),
    }


def analyze(root: Path) -> dict[str, Any]:
    task_path = root / "configs/stage0-tasks.tsv"
    tasks = read_tasks(task_path)
    expected = Counter((config_id, seed) for config_id in CONFIG_IDS for seed in SEEDS)
    if (
        len(tasks) != 16
        or len({task["run_id"] for task in tasks}) != 16
        or Counter((task["config_id"], int(task["seed"])) for task in tasks) != expected
    ):
        raise ValueError("minimal Stage 0 requires exactly 16 configured runs")
    data_policy = validate_runtime_data(root)
    historical = data_policy["status"] == "historical-unsealed-reanalysis-only"
    cuda_records: dict[str, dict[str, Any]] = {}
    for config_id in CONFIG_IDS:
        path = root / "status/cuda-preflight" / f"{config_id}.json"
        value = json.loads(path.read_text())
        if not (
            value.get("status") == "passed"
            and value.get("device") == "cuda"
            and value.get("all_state_on_device") is True
            and value.get("all_state_finite") is True
            and value.get("state_roundtrip") == "passed"
        ):
            raise ValueError(f"{config_id}: CUDA preflight failed")
        cuda_records[config_id] = value
    rows = []
    for config_id in CONFIG_IDS:
        selected_tasks = [task for task in tasks if task["config_id"] == config_id]
        runs = sorted(
            (load_run(root, task, historical=historical) for task in selected_tasks),
            key=lambda item: item["seed"],
        )
        task = selected_tasks[0]
        rows.append(
            {
                "config_id": config_id,
                "family": task["family"],
                "optimizer_kind": task["optimizer_kind"],
                "learning_rate": float(task["learning_rate"]),
                "runs": runs,
                "mean_final_train_loss": statistics.fmean(
                    run["final_train_loss"] for run in runs
                ),
                "mean_completed_training_steps": statistics.fmean(
                    run["completed_training_steps"] for run in runs
                ),
                "cuda_preflight_sha256": sha256(
                    root / "status/cuda-preflight" / f"{config_id}.json"
                ),
                "source_sha256": cuda_records[config_id]["source_sha256"],
                "advanced": False,
            }
        )
    representatives = []
    for family in FAMILIES:
        family_rows = [row for row in rows if row["family"] == family]
        if len(family_rows) != 2:
            raise ValueError(f"{family}: expected exactly two LR configurations")
        chosen = min(
            family_rows,
            key=lambda row: (
                row["mean_final_train_loss"],
                -row["mean_completed_training_steps"],
                row["config_id"],
            ),
        )
        chosen["advanced"] = True
        representatives.append(
            {
                "config_id": chosen["config_id"],
                "family": family,
                "learning_rate": chosen["learning_rate"],
                "train_only_rank_key": [
                    chosen["mean_final_train_loss"],
                    -chosen["mean_completed_training_steps"],
                    chosen["config_id"],
                ],
            }
        )
    return {
        "schema_version": 2,
        "stage": "minimal-optimizer-stage0",
        "status": "completed",
        "task_coverage": "16/16",
        "configuration_coverage": "8/8",
        "data_policy": data_policy,
        "representative_rule": "Within each optimizer family, minimize two-seed mean final unweighted train loss; break ties by more completed steps then configuration ID.",
        "safe_representatives": representatives,
        "configurations": rows,
        "task_file_sha256": sha256(task_path),
        "stage1_launched_or_materialized": False,
        "hosted_submission_created": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.run_root.resolve()
    result = analyze(root)
    output = args.output or root / "analysis/stage0-operational-summary.json"
    atomic_json(output, result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
