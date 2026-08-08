#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed Stage 0A analysis and per-method/batch horizon freeze."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from dlms_p1_campaign import (
    BATCHES,
    DRAW_PREFIX_CALLS,
    METHODS,
    SOURCE_SHA256,
    STAGE0A_SEEDS,
    atomic_json,
    read_tsv,
    rounded_metric_matches,
    sha256,
    validate_train_only_root,
)

ERROR = re.compile(
    r"Traceback|SyntaxError|FloatingPointError|non-finite|CUDA out of memory|out of memory",
    re.IGNORECASE,
)


def finite(value) -> bool:
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def finite_number(value, key: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise FloatingPointError(f"non-finite {key}")
    return result


def read_jsonl(path: Path) -> list[dict]:
    values = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    if not values or not finite(values):
        raise FloatingPointError(f"empty or non-finite JSONL: {path}")
    return values


def load_run(root: Path, task: dict[str, str]) -> dict:
    run_id = task["run_id"]
    paths = {
        "status": root / f"status/runs/{run_id}.exit-code",
        "log": root / f"logs/runs/{run_id}.log",
        "official": root / f"results/runs/{run_id}.official.json",
        "telemetry": root / f"telemetry/runs/{run_id}.json",
        "components": root / f"telemetry/components/{run_id}.jsonl",
        "optimizer": root / f"telemetry/optimizer/{run_id}.jsonl",
        "monitor": root / f"telemetry/gpu/{run_id}.status.json",
        "monitor_csv": root / f"telemetry/gpu/{run_id}.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{run_id}: missing artifacts: {missing}")
    if paths["status"].read_text().strip() != "0":
        raise ValueError(f"worker lifecycle failed: {run_id}")
    signatures = sorted(set(ERROR.findall(paths["log"].read_text(errors="replace"))))
    if signatures:
        raise RuntimeError(f"{run_id}: error signatures in log: {signatures}")
    official = json.loads(paths["official"].read_text())
    telemetry = json.loads(paths["telemetry"].read_text())
    monitor = json.loads(paths["monitor"].read_text())
    components = read_jsonl(paths["components"])
    optimizer = read_jsonl(paths["optimizer"])
    if not all(finite(value) for value in (official, telemetry, monitor)):
        raise FloatingPointError(f"{run_id}: non-finite JSON artifact")
    bindings = {
        "source_sha256": sha256(root / task["source"]),
        "manifest_sha256": sha256(root / task["manifest"]),
        "official_result_sha256": sha256(paths["official"]),
        "component_trace_sha256": sha256(paths["components"]),
        "optimizer_trace_sha256": sha256(paths["optimizer"]),
    }
    if any(telemetry.get(key) != value for key, value in bindings.items()):
        raise ValueError(f"telemetry hash binding differs: {run_id}")
    if not (
        telemetry.get("run_id") == run_id
        and telemetry.get("method") == task["method"]
        and int(telemetry.get("seed")) == int(task["seed"])
        and task["source_sha256"] == bindings["source_sha256"]
    ):
        raise ValueError(f"telemetry identity differs: {run_id}")
    if telemetry.get("data_policy") != validate_train_only_root(
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    ):
        raise ValueError(f"train-only data policy differs: {run_id}")
    if not (
        monitor.get("status") == "passed"
        and monitor.get("run_id") == run_id
        and int(monitor.get("valid_samples", 0)) >= 2
        and monitor.get("csv_sha256") == sha256(paths["monitor_csv"])
    ):
        raise ValueError(f"GPU process monitor failed: {run_id}")
    seeds = official.get("seeds", [])
    if len(seeds) != 1 or int(seeds[0]["seed"]) != int(task["seed"]):
        raise ValueError(f"official seed identity differs: {run_id}")
    seed = seeds[0]
    steps = int(seed["completed_training_steps"])
    seconds = finite_number(seed["training_seconds"], "training seconds")
    loss = finite_number(seed["final_train_loss"], "final train loss")
    if steps < 300:
        raise ValueError(f"fewer than 300 completed updates: {run_id} ({steps})")
    if not 59.5 <= seconds <= 61.5:
        raise ValueError(f"official wall-clock budget differs: {run_id} ({seconds})")
    if int(seed["training_batch_size"]) != int(task["batch_size"]):
        raise ValueError(f"official batch size differs: {run_id}")
    if set(seed.get("evaluation", {})) != {"train_probe"}:
        raise ValueError(f"non-train evaluation split appeared: {run_id}")
    trajectory = [
        item
        for item in official.get("structured_metrics", [])
        if item.get("type") == "train"
    ]
    trajectory_steps = [int(item["step"]) for item in trajectory]
    trajectory_losses = [
        finite_number(item["loss"], "trajectory loss") for item in trajectory
    ]
    if (
        not trajectory
        or trajectory_steps[0] != 1
        or trajectory_steps[-1] != steps
        or trajectory_steps != sorted(set(trajectory_steps))
        or not rounded_metric_matches(loss, trajectory_losses[-1])
    ):
        raise ValueError(f"structured train trajectory coverage differs: {run_id}")
    if loss >= trajectory_losses[0]:
        raise ValueError(f"fixed-step train trajectory did not decrease: {run_id}")
    cycle = telemetry["dataloader_cycle_accounting"]
    expected_batches = {64: 9, 128: 4, 256: 2}[int(task["batch_size"])]
    expected_cycle_examples = {64: 576, 128: 512, 256: 512}[int(task["batch_size"])]
    if not (
        cycle.get("capture_point")
        == "official-training-loader-after-source-batch-resolution"
        and int(cycle["batches_per_cycle"]) == expected_batches
        and int(cycle["examples_per_complete_cycle"]) == expected_cycle_examples
        and int(cycle["completed_steps"]) == steps
        and cycle.get("cycled_more_than_once") is True
    ):
        raise ValueError(f"loader cycling attestation differs: {run_id}")
    if telemetry.get("resize_called") is not True:
        raise ValueError(f"official post-resolution loader was not retained: {run_id}")
    draw_prefix = telemetry.get("common_draw_prefix", [])
    if len(draw_prefix) != DRAW_PREFIX_CALLS or [
        int(x["objective_call"]) for x in draw_prefix
    ] != list(range(1, DRAW_PREFIX_CALLS + 1)):
        raise ValueError(f"common-draw prefix coverage differs: {run_id}")
    state = telemetry["optimizer_state"]
    if not (state.get("all_on_device") is True and state.get("all_finite") is True):
        raise ValueError(f"optimizer state failed: {run_id}")
    if telemetry["optimizer_state_roundtrip"].get("status") != "passed":
        raise ValueError(f"optimizer roundtrip failed: {run_id}")
    allocated = int(telemetry["torch_peak_memory_allocated_bytes_during_official_run"])
    reserved = int(telemetry["torch_peak_memory_reserved_bytes_during_official_run"])
    if not 0 < allocated <= reserved:
        raise ValueError(f"Torch peak memory telemetry differs: {run_id}")
    pass_info = telemetry["loopholing_pass_telemetry"]
    if int(pass_info["objective_calls"]) != steps:
        raise ValueError(f"objective/pass count differs: {run_id}")
    if task["method"] == "plain":
        if (
            int(pass_info["plain_unused_alignment_draws"]) != steps
            or int(pass_info["extra_no_grad_denoise_passes"]) != 0
        ):
            raise ValueError(f"plain RNG/pass telemetry differs: {run_id}")
        if telemetry["loopholing_carry"].get("supported") is not False:
            raise ValueError(f"plain carry telemetry differs: {run_id}")
    else:
        rate = finite_number(
            pass_info["empirical_self_condition_rate"], "self condition rate"
        )
        if abs(rate - 0.9) > 0.03:
            raise ValueError(f"Loopholing self-condition rate differs: {run_id}")
        carry = telemetry["loopholing_carry"]
        if not (carry.get("supported") is True and int(carry["nonzero_elements"]) > 0):
            raise ValueError(f"Loopholing carry did not learn: {run_id}")
    component_calls = [int(point["objective_call"]) for point in components]
    optimizer_steps = [int(point["step"]) for point in optimizer]
    if (
        component_calls[0] != 1
        or optimizer_steps[0] != 1
        or component_calls != sorted(set(component_calls))
        or optimizer_steps != sorted(set(optimizer_steps))
    ):
        raise ValueError(f"detailed trace ordering differs: {run_id}")
    examples = steps * int(task["batch_size"])
    return {
        "run_id": run_id,
        "config_id": task["config_id"],
        "pair_id": task["pair_id"],
        "method": task["method"],
        "role": task["role"],
        "seed": int(task["seed"]),
        "batch_size": int(task["batch_size"]),
        "completed_training_steps": steps,
        "processed_examples": examples,
        "training_seconds": seconds,
        "steps_per_second": steps / seconds,
        "examples_per_second": examples / seconds,
        "final_train_loss": loss,
        "first_train_loss": trajectory_losses[0],
        "trajectory_points": len(trajectory),
        "model_state_elements": int(seed["model_state_elements"]),
        "optimizer_state_elements": int(
            seed["optimizer_state_elements_after_first_step"]
        ),
        "torch_peak_memory_allocated_bytes": allocated,
        "torch_peak_memory_reserved_bytes": reserved,
        "gpu_monitor_peak_process_memory_mib": finite_number(
            monitor["peak_process_memory_mib"], "monitor memory"
        ),
        "self_condition_rate": finite_number(
            pass_info["empirical_self_condition_rate"], "self condition rate"
        ),
        "extra_no_grad_denoise_passes": int(pass_info["extra_no_grad_denoise_passes"]),
        "shared_initialization_sha256": telemetry["shared_initialization"]["sha256"],
        "draw_prefix_sha256": [item["sha256"] for item in draw_prefix],
        "official_result_sha256": bindings["official_result_sha256"],
        "telemetry_sha256": sha256(paths["telemetry"]),
        "component_trace_sha256": bindings["component_trace_sha256"],
        "optimizer_trace_sha256": bindings["optimizer_trace_sha256"],
    }


def analyze(root: Path) -> tuple[dict, dict]:
    task_path = root / "configs/stage0a-tasks.tsv"
    tasks = read_tsv(task_path)
    if len(tasks) != 16 or len({task["run_id"] for task in tasks}) != 16:
        raise ValueError("Stage 0A requires exactly 16 unique tasks")
    if Counter(task["method"] for task in tasks) != Counter(
        {"plain": 8, "loopholing": 8}
    ):
        raise ValueError("Stage 0A method coverage changed")
    graph = json.loads((root / "configs/stage0a-graph.json").read_text())
    source_tasks = {task["config_id"]: task for task in tasks}
    if not (
        len(source_tasks) == 8
        and graph.get("task_file_sha256") == sha256(task_path)
        and graph.get("source_sha256")
        == {config: task["source_sha256"] for config, task in source_tasks.items()}
    ):
        raise ValueError("Stage 0A source graph binding changed")
    for config, task in source_tasks.items():
        source_sha256 = sha256(root / task["source"])
        attestation = json.loads(
            (root / f"configs/source-attestations/stage0a-{config}.json").read_text()
        )
        if not (
            source_sha256 == task["source_sha256"]
            and attestation.get("generated_sha256") == source_sha256
        ):
            raise ValueError(f"Stage 0A source attestation changed: {config}")
    expected_calibration = Counter(
        (method, batch, seed)
        for method in METHODS
        for batch in BATCHES
        for seed in STAGE0A_SEEDS
    )
    observed_calibration = Counter(
        (task["method"], int(task["batch_size"]), int(task["seed"]))
        for task in tasks
        if task["role"] == "horizon-loader-calibration"
    )
    if observed_calibration != expected_calibration:
        raise ValueError("Stage 0A calibration coverage changed")
    anchors = [
        task for task in tasks if task["role"] == "byte-exact-current-default-anchor"
    ]
    if Counter((task["method"], int(task["seed"])) for task in anchors) != Counter(
        (method, seed) for method in METHODS for seed in STAGE0A_SEEDS
    ):
        raise ValueError("Stage 0A anchor coverage changed")
    for task in anchors:
        if task["source_sha256"] != SOURCE_SHA256[task["method"]]:
            raise ValueError("byte-exact anchor hash differs")
    data_policy = validate_train_only_root(
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    cpu = json.loads((root / "status/stage0a-cpu-contracts.json").read_text())
    if not (
        cpu.get("status") == "passed"
        and cpu.get("launch_eligible") is True
        and cpu.get("device") == "cpu"
        and int(cpu.get("configuration_count", 0)) == 8
        and int(cpu.get("passed_configuration_count", 0)) == 8
        and int(cpu.get("failed_configuration_count", -1)) == 0
        and cpu.get("task_file_sha256") == sha256(task_path)
    ):
        raise ValueError("Stage 0A CPU source contracts did not pass")
    cpu_results = {value["config_id"]: value for value in cpu.get("results", [])}
    if set(cpu_results) != set(source_tasks):
        raise ValueError("Stage 0A CPU source contract coverage changed")
    for config, value in cpu_results.items():
        if not (
            value.get("status") == "passed"
            and value.get("device") == "cpu"
            and value.get("source_sha256") == source_tasks[config]["source_sha256"]
            and value.get("model_state", {}).get("all_finite") is True
            and value.get("optimizer_state", {}).get("all_on_device") is True
            and value.get("optimizer_state", {}).get("all_finite") is True
            and value.get("optimizer_state_roundtrip", {}).get("status") == "passed"
        ):
            raise ValueError(f"Stage 0A CPU contract failed: {config}")
    cuda_paths = sorted((root / "status/cuda-preflight").glob("*.json"))
    if len(cuda_paths) != 8:
        raise ValueError("Stage 0A CUDA preflight coverage changed")
    cuda_values = [json.loads(path.read_text()) for path in cuda_paths]
    if {value.get("config_id") for value in cuda_values} != set(source_tasks):
        raise ValueError("Stage 0A CUDA preflight configuration coverage changed")
    for value in cuda_values:
        config = value["config_id"]
        if not (
            value.get("status") == "passed"
            and value.get("device") == "cuda"
            and value.get("source_sha256") == source_tasks[config]["source_sha256"]
            and value.get("model_state", {}).get("all_finite") is True
            and value["optimizer_state"].get("all_on_device") is True
            and value["optimizer_state"].get("all_finite") is True
            and value["optimizer_state_roundtrip"].get("status") == "passed"
        ):
            raise ValueError(f"CUDA contract failed: {config}")
    runs = [load_run(root, task) for task in tasks]
    by_pair = defaultdict(dict)
    for run in runs:
        if run["method"] in by_pair[run["pair_id"]]:
            raise ValueError("duplicate method in pair")
        by_pair[run["pair_id"]][run["method"]] = run
    if len(by_pair) != 8 or any(set(pair) != set(METHODS) for pair in by_pair.values()):
        raise ValueError("paired run coverage changed")
    pairs = []
    for pair_id in sorted(by_pair):
        plain = by_pair[pair_id]["plain"]
        loopholing = by_pair[pair_id]["loopholing"]
        if (
            plain["shared_initialization_sha256"]
            != loopholing["shared_initialization_sha256"]
        ):
            raise ValueError(f"shared initialization differs: {pair_id}")
        if plain["draw_prefix_sha256"] != loopholing["draw_prefix_sha256"]:
            mismatch = next(
                index
                for index, (left, right) in enumerate(
                    zip(
                        plain["draw_prefix_sha256"],
                        loopholing["draw_prefix_sha256"],
                        strict=True,
                    ),
                    start=1,
                )
                if left != right
            )
            raise ValueError(
                f"common draws differ in {pair_id} at objective call {mismatch}"
            )
        pairs.append(
            {
                "pair_id": pair_id,
                "seed": plain["seed"],
                "batch_size": plain["batch_size"],
                "role": plain["role"],
                "common_draw_completed_prefix_calls": DRAW_PREFIX_CALLS,
                "shared_initialization_sha256": plain["shared_initialization_sha256"],
                "loopholing_to_plain_step_ratio": loopholing["completed_training_steps"]
                / plain["completed_training_steps"],
                "loopholing_to_plain_example_ratio": loopholing["processed_examples"]
                / plain["processed_examples"],
                "loopholing_to_plain_examples_per_second_ratio": loopholing[
                    "examples_per_second"
                ]
                / plain["examples_per_second"],
                "loopholing_minus_plain_peak_memory_bytes": loopholing[
                    "torch_peak_memory_allocated_bytes"
                ]
                - plain["torch_peak_memory_allocated_bytes"],
            }
        )
    calibration = [run for run in runs if run["role"] == "horizon-loader-calibration"]
    horizons = {}
    horizon_evidence = {}
    for method in METHODS:
        for batch in BATCHES:
            selected = sorted(
                (
                    run
                    for run in calibration
                    if run["method"] == method and run["batch_size"] == batch
                ),
                key=lambda item: item["seed"],
            )
            if len(selected) != 2:
                raise ValueError("horizon evidence coverage changed")
            observed_steps = [item["completed_training_steps"] for item in selected]
            horizon = int(statistics.fmean(observed_steps) + 0.5)
            if horizon < 300:
                raise ValueError("frozen horizon violates minimum update gate")
            key = f"{method}:b{batch}"
            horizons[key] = horizon
            horizon_evidence[key] = {
                "completed_steps_by_seed": {
                    str(item["seed"]): item["completed_training_steps"]
                    for item in selected
                },
                "arithmetic_mean": statistics.fmean(observed_steps),
                "frozen_horizon": horizon,
            }
    summary = {
        "schema_version": 1,
        "stage": "stage0a",
        "status": "passed",
        "launch_eligible_stage0b": True,
        "task_coverage": "16/16",
        "source_configuration_coverage": "8/8",
        "official_wall_clock_budget_seconds": 60,
        "data_policy": data_policy,
        "operational_gates": {
            "official_lint_model_optimizer_cpu": "passed-8/8",
            "official_model_optimizer_cuda": "passed-8/8",
            "minimum_updates_each_run": 300,
            "finite_decreasing_trajectory_each_run": True,
            "loader_cycling_each_run": True,
            "common_draw_prefix_calls_each_pair": DRAW_PREFIX_CALLS,
            "shared_initialization_each_pair": True,
            "optimizer_state_finite_on_device_roundtrip": True,
            "wall_clock_range_seconds": [59.5, 61.5],
            "loopholing_rate_tolerance": 0.03,
            "loopholing_carry_finite_nonzero": True,
        },
        "horizon_freeze_rule": "nearest integer to the arithmetic mean of the two completed-update counts, separately by method and batch; x.5 rounds upward",
        "frozen_horizons": horizons,
        "horizon_evidence": horizon_evidence,
        "runs": sorted(runs, key=lambda item: item["run_id"]),
        "pairs": pairs,
        "task_file_sha256": sha256(task_path),
        "stage0b_policy": "materialize and CPU-validate only; do not submit",
    }
    horizons_payload = {
        "schema_version": 1,
        "status": "frozen-after-stage0a-operational-pass",
        "rule": summary["horizon_freeze_rule"],
        "horizons": horizons,
        "evidence": horizon_evidence,
    }
    return summary, horizons_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--horizons-output", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_root.resolve()
    summary, horizons = analyze(root)
    atomic_json(args.output, summary)
    horizons["stage0a_summary_sha256"] = sha256(args.output)
    atomic_json(args.horizons_output, horizons)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
