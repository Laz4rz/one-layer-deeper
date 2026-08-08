#!/usr/bin/env python3
"""Fail-closed train-only operational analysis for optimizer wave 2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

CONFIG_IDS = (
    "B0",
    "E0",
    "E1",
    "E2",
    "S0",
    "S1",
    "S2",
    "P0",
    "P1",
    "F0",
    "F1",
    "N0",
    "N1",
    "U0",
    "U1",
    "U2",
)
SEEDS = (733, 739)
FAMILIES = (
    "ademamix",
    "schedule_free_adamw",
    "bounded_soap",
    "device_safe_adafactor",
    "capturable_nadam",
    "native_muon",
)
FIXED_STEPS = (100, 200, 300)
ERROR = re.compile(
    r"Traceback|SyntaxError|FloatingPointError|non-finite|CUDA out of memory|out of memory",
    re.IGNORECASE,
)
EXPECTED_DIRECT_STATE = {
    "fused_adamw": 31_000_159,
    "ademamix": 46_500_156,
    "schedule_free_adamw": 31_000_104,
    "bounded_soap": 31_000_104,
    "device_safe_adafactor": 82_108,
    "capturable_nadam": 31_000_214,
    "native_muon": 15_550_020,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def read_tasks(path: Path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def finite(value) -> bool:
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def validate_runtime_data(root: Path) -> dict:
    data = (
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    files = sorted(path.name for path in data.iterdir() if path.is_file())
    if files != ["dataset_config.json", "train.jsonl", "train_probe.jsonl"]:
        raise ValueError(f"train-only runtime file coverage changed: {files}")
    train_lines = (data / "train.jsonl").read_bytes().splitlines(keepends=True)
    probe = (data / "train_probe.jsonl").read_bytes()
    if len(train_lines) < 32 or probe != b"".join(train_lines[:32]):
        raise ValueError("train probe is not the first 32 physical train records")
    return {
        "loaded_splits": ["train", "train_probe"],
        "id_present": False,
        "ood_present": False,
        "file_sha256": {name: sha256(data / name) for name in files},
    }


def load_monitor(root: Path, run_id: str) -> dict:
    csv_path = root / f"telemetry/gpu/{run_id}.csv"
    status_path = root / f"telemetry/gpu/{run_id}.status.json"
    status = json.loads(status_path.read_text())
    if not (
        status.get("run_id") == run_id
        and status.get("validation_status") == "passed"
        and status.get("classification") == "gating"
        and status.get("csv_sha256") == sha256(csv_path)
        and int(status.get("sample_rows", 0)) > 0
        and int(status.get("process_memory_sample_rows", 0)) > 0
    ):
        raise ValueError(f"{run_id}: GPU monitor gate failed")
    peak = float(status["peak_process_memory_mib"])
    if not math.isfinite(peak) or not 0 < peak < 81_920:
        raise ValueError(f"{run_id}: invalid H100 process-memory peak")
    return {
        "peak_process_memory_mib": peak,
        "sample_rows": status["sample_rows"],
        "csv_sha256": status["csv_sha256"],
    }


def load_success(root: Path, task: dict, preflight: dict) -> dict:
    run_id = task["run_id"]
    result_path = root / f"results/runs/{run_id}.official.json"
    log_path = root / f"logs/runs/{run_id}.log"
    result = json.loads(result_path.read_text())
    if not finite(result):
        raise FloatingPointError(f"{run_id}: non-finite official result")
    signatures = sorted(set(ERROR.findall(log_path.read_text(errors="replace"))))
    if signatures:
        raise RuntimeError(f"{run_id}: error signatures: {signatures}")
    if len(result.get("seeds", [])) != 1:
        raise ValueError(f"{run_id}: seed result coverage changed")
    seed = result["seeds"][0]
    if int(seed["seed"]) != int(task["seed"]):
        raise ValueError(f"{run_id}: seed identity changed")
    if set(seed.get("evaluation", {})) != {"train_probe"}:
        raise ValueError(f"{run_id}: non-train evaluation split appeared")
    if (
        int(seed["optimizer_state_elements_after_first_step"])
        != EXPECTED_DIRECT_STATE[task["optimizer_kind"]]
    ):
        raise ValueError(f"{run_id}: direct optimizer state changed")
    metrics = result.get("structured_metrics", [])
    if any(
        item.get("type") == "evaluation" and item.get("split") != "train_probe"
        for item in metrics
    ):
        raise ValueError(f"{run_id}: ID/OOD structured metric appeared")
    training = [item for item in metrics if item.get("type") == "train"]
    trajectory = {int(item["step"]): float(item["loss"]) for item in training}
    missing = [step for step in FIXED_STEPS if step not in trajectory]
    completed = int(seed["completed_training_steps"])
    final_loss = float(seed["final_train_loss"])
    first_loss = trajectory.get(1)
    fixed_values = [trajectory[step] for step in FIXED_STEPS] if not missing else []
    if fixed_values:
        mean_step = statistics.fmean(FIXED_STEPS)
        mean_loss = statistics.fmean(fixed_values)
        slope = sum(
            (step - mean_step) * (loss - mean_loss)
            for step, loss in zip(FIXED_STEPS, fixed_values, strict=True)
        ) / sum((step - mean_step) ** 2 for step in FIXED_STEPS)
    else:
        slope = None
    decreasing = (
        first_loss is not None
        and final_loss < first_loss
        and slope is not None
        and slope < 0
    )
    monitor = load_monitor(root, run_id)
    return {
        "run_id": run_id,
        "seed": int(task["seed"]),
        "completed_training_steps": completed,
        "training_seconds": float(seed["training_seconds"]),
        "steps_per_second": completed / float(seed["training_seconds"]),
        "first_train_loss": first_loss,
        "fixed_step_train_loss": {
            str(step): trajectory[step] for step in FIXED_STEPS if step in trajectory
        },
        "fixed_trajectory_slope": slope,
        "fixed_trajectory_mean_loss": statistics.fmean(fixed_values)
        if fixed_values
        else None,
        "final_train_loss": final_loss,
        "finite_decreasing_train_loss": decreasing,
        "fixed_trajectory_missing_steps": missing,
        "peak_process_memory_mib": monitor["peak_process_memory_mib"],
        "result_sha256": sha256(result_path),
        "gpu_monitor_sha256": monitor["csv_sha256"],
        "recursive_optimizer_state_elements": int(
            preflight["post_step_recursive_state_elements"]
        ),
        "recursive_optimizer_state_bytes": int(
            preflight["post_step_recursive_state_bytes"]
        ),
    }


def analyze(root: Path) -> dict:
    tasks = read_tasks(root / "configs/stage0-wave2-tasks.tsv")
    if len(tasks) != 32 or len({task["run_id"] for task in tasks}) != 32:
        raise ValueError("analysis requires exactly 32 unique tasks")
    if Counter(task["config_id"] for task in tasks) != Counter(
        {config: 2 for config in CONFIG_IDS}
    ):
        raise ValueError("configuration task coverage changed")
    if Counter(int(task["seed"]) for task in tasks) != Counter({733: 16, 739: 16}):
        raise ValueError("seed task coverage changed")
    data_policy = validate_runtime_data(root)
    cuda_records = json.loads((root / "status/cuda-preflight-summary.json").read_text())
    if not (
        cuda_records.get("status") == "passed"
        and cuda_records.get("passed_configuration_count") == 16
        and cuda_records.get("failed_configuration_count") == 0
    ):
        raise ValueError("CUDA preflight summary did not pass all sources")
    preflight = {record["config_id"]: record for record in cuda_records["records"]}
    if tuple(preflight) != CONFIG_IDS:
        raise ValueError("CUDA preflight record coverage/order changed")
    by_config = {config: [] for config in CONFIG_IDS}
    attempted_failures = []
    for task in tasks:
        status_path = root / f"status/runs/{task['run_id']}.exit-code"
        if not status_path.is_file():
            raise FileNotFoundError(f"missing worker status: {task['run_id']}")
        exit_code = int(status_path.read_text().strip())
        if exit_code:
            log_path = root / f"logs/runs/{task['run_id']}.log"
            attempted_failures.append(
                {
                    "run_id": task["run_id"],
                    "config_id": task["config_id"],
                    "seed": int(task["seed"]),
                    "exit_code": exit_code,
                    "log_sha256": sha256(log_path) if log_path.is_file() else None,
                }
            )
            continue
        by_config[task["config_id"]].append(
            load_success(root, task, preflight[task["config_id"]])
        )
    baseline_runs = by_config["B0"]
    if (
        len(baseline_runs) != 2
        or {run["seed"] for run in baseline_runs} != set(SEEDS)
        or not all(run["finite_decreasing_train_loss"] for run in baseline_runs)
    ):
        raise ValueError(
            "matched fused-AdamW baseline did not produce two valid decreasing traces"
        )
    baseline_steps = {
        run["seed"]: run["completed_training_steps"] for run in baseline_runs
    }
    config_payloads = []
    for config_id in CONFIG_IDS:
        task = next(task for task in tasks if task["config_id"] == config_id)
        runs = sorted(by_config[config_id], key=lambda item: item["seed"])
        ratios = [
            run["completed_training_steps"] / baseline_steps[run["seed"]]
            for run in runs
        ]
        operational = (
            len(runs) == 2
            and {run["seed"] for run in runs} == set(SEEDS)
            and all(run["finite_decreasing_train_loss"] for run in runs)
            and all(not run["fixed_trajectory_missing_steps"] for run in runs)
            and all(ratio >= 0.60 for ratio in ratios)
        )
        reasons = []
        if len(runs) != 2:
            reasons.append("one-or-more-training-runs-failed")
        if runs and not all(run["finite_decreasing_train_loss"] for run in runs):
            reasons.append("train-loss-not-finite-decreasing")
        if runs and any(run["fixed_trajectory_missing_steps"] for run in runs):
            reasons.append("fixed-step-trajectory-incomplete")
        if ratios and any(ratio < 0.60 for ratio in ratios):
            reasons.append("below-60-percent-baseline-updates")
        config_payloads.append(
            {
                "config_id": config_id,
                "family": task["family"],
                "optimizer_kind": task["optimizer_kind"],
                "learning_rate": float(task["learning_rate"]),
                "betas": [float(task["beta1"]), float(task["beta2"])],
                "weight_decay": float(task["weight_decay"]),
                "ns_steps": int(task["ns_steps"]),
                "operationally_eligible": operational,
                "exclusion_reasons": reasons,
                "minimum_update_ratio_vs_matched_baseline": min(ratios)
                if len(ratios) == 2
                else None,
                "two_seed_fixed_trajectory_mean_loss": statistics.fmean(
                    run["fixed_trajectory_mean_loss"] for run in runs
                )
                if len(runs) == 2
                else None,
                "two_seed_mean_final_train_loss": statistics.fmean(
                    run["final_train_loss"] for run in runs
                )
                if len(runs) == 2
                else None,
                "two_seed_mean_steps_per_second": statistics.fmean(
                    run["steps_per_second"] for run in runs
                )
                if len(runs) == 2
                else None,
                "maximum_process_memory_mib": max(
                    (run["peak_process_memory_mib"] for run in runs), default=None
                ),
                "recursive_optimizer_state_elements": int(
                    preflight[config_id]["post_step_recursive_state_elements"]
                ),
                "recursive_optimizer_state_bytes": int(
                    preflight[config_id]["post_step_recursive_state_bytes"]
                ),
                "state_roundtrip": preflight[config_id]["state_roundtrip"],
                "all_state_on_cuda": preflight[config_id]["all_state_on_device"],
                "all_state_finite": preflight[config_id]["all_state_finite"],
                "runs": runs,
            }
        )
    representatives = []
    exclusions = []
    for family in FAMILIES:
        cells = [item for item in config_payloads if item["family"] == family]
        eligible = [item for item in cells if item["operationally_eligible"]]
        if eligible:
            selected = min(
                eligible,
                key=lambda item: (
                    item["two_seed_fixed_trajectory_mean_loss"],
                    item["two_seed_mean_final_train_loss"],
                    -item["two_seed_mean_steps_per_second"],
                    item["config_id"],
                ),
            )
            representatives.append(
                {
                    "family": family,
                    "config_id": selected["config_id"],
                    "selection_rule": "lowest two-seed mean fixed-step train loss at steps 100/200/300; ties by final train loss, throughput, then ID",
                    "fixed_trajectory_mean_loss": selected[
                        "two_seed_fixed_trajectory_mean_loss"
                    ],
                    "minimum_update_ratio_vs_baseline": selected[
                        "minimum_update_ratio_vs_matched_baseline"
                    ],
                }
            )
        else:
            exclusions.append(
                {
                    "family": family,
                    "reason": "no cell passed finite/decreasing, state, memory, and 60%-baseline operational gates",
                    "configuration_ids": [item["config_id"] for item in cells],
                }
            )
    if len({item["family"] for item in representatives}) != len(representatives):
        raise ValueError("more than one representative selected per family")
    return {
        "schema_version": 1,
        "status": "completed:operational-screen-only",
        "run_root": str(root),
        "analysis_scope": "train-only optimizer operation; no ID/OOD/hosted efficacy consulted",
        "selection_data_policy": {
            "used": [
                "finite/decreasing train loss",
                "fixed train losses at steps 100/200/300",
                "completed updates",
                "recursive optimizer state bytes",
                "GPU process memory",
            ],
            "explicitly_not_loaded": ["ID split", "OOD split", "depth profiles"],
            "official_train_probe_metrics_used_for_selection": False,
            "official_score_used_for_selection": False,
            "hosted_used": False,
        },
        "runtime_data_attestation": data_policy,
        "operational_gates": {
            "minimum_update_ratio_each_seed": 0.60,
            "fixed_steps": list(FIXED_STEPS),
            "maximum_one_representative_per_family": True,
        },
        "configurations": config_payloads,
        "representatives": representatives,
        "excluded_families": exclusions,
        "attempted_training_failures": attempted_failures,
        "paired_efficacy_materialized_or_launched": False,
        "hosted_submission": False,
        "verification": {
            "task_count": len(tasks),
            "successful_training_run_count": sum(
                len(runs) for runs in by_config.values()
            ),
            "failed_training_run_count": len(attempted_failures),
            "cuda_preflight_passed_count": 16,
            "baseline_valid_run_count": len(baseline_runs),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = analyze(Path(args.run_root).resolve())
    output = Path(args.output).resolve()
    atomic_json(output, payload)
    digest = sha256(output)
    (output.parent / f"{output.name}.sha256").write_text(f"{digest}  {output.name}\n")
    print(json.dumps(payload, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
