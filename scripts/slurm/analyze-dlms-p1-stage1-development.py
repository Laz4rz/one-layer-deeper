#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed Stage-1 DLMS development analysis, surfaces, gates, and capped selection."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from dlms_p1_campaign import (
    DRAW_PREFIX_CALLS,
    EXPECTED_CYCLING,
    atomic_json,
    read_tsv,
    rounded_metric_matches,
    sha256,
)

EXPECTED_DATA_SHA256 = {
    "dataset_config.json": "1f70c2309ce1f89a1f7b98863fd94392edc853b7355da27108f2f38dc11d4c08",
    "test.jsonl": "3cc1b5e56a9faeea0fe1b73c18083a1e86103b9e89df8b4788d922504a504dfd",
    "train.jsonl": "d64fae6d2077b40db4dd962624dfa9575a072e8fa4950470aeeff081b0cd3146",
}
SEEDS = (1031, 1033)
METHODS = ("plain", "loopholing")
DIAGNOSTIC_MODES = (
    "native-call-ancestral-carry-on",
    "native-call-ancestral-carry-off",
    "ten-call-ancestral-carry-on",
    "ten-call-ancestral-carry-off",
    "ten-call-adaptive-carry-on",
    "ten-call-adaptive-carry-off",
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


def finite_number(value, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise FloatingPointError(f"non-finite {label}")
    return result


def count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def system_id(task: dict[str, str]) -> str:
    marker = f"-d{task['depth']}w{task['width']}h{task['heads']}-"
    parts = task["config_id"].split(marker, 1)
    if len(parts) != 2:
        raise ValueError(f"cannot recover system from {task['config_id']}")
    return parts[1]


def architecture_id(task: dict[str, str]) -> str:
    return f"d{int(task['depth'])}w{int(task['width'])}h{int(task['heads'])}"


def cell_id(task: dict[str, str]) -> str:
    return f"{architecture_id(task)}-{system_id(task)}"


def validate_data_root(root: Path) -> dict:
    files = sorted(path.name for path in root.iterdir() if path.is_file())
    if files != sorted(EXPECTED_DATA_SHA256):
        raise ValueError(f"runtime development root exposes forbidden files: {files}")
    observed = {name: sha256(root / name) for name in files}
    if observed != EXPECTED_DATA_SHA256:
        raise ValueError("runtime development data hashes changed")
    if (
        count_lines(root / "train.jsonl") != 600
        or count_lines(root / "test.jsonl") != 100
    ):
        raise ValueError("runtime train/development counts changed")
    return {
        "physical_files": files,
        "file_sha256": observed,
        "train_examples": 600,
        "development_examples": 100,
        "confirmation_present": False,
        "ood_present": False,
    }


def validate_static(root: Path, tasks: list[dict[str, str]], policy_path: Path) -> dict:
    original_tasks = root / "configs/stage1-tasks.tsv"
    original_graph = root / "configs/stage1-graph.json"
    launch_tasks = root / "configs/stage1-development-tasks.tsv"
    launch_graph_path = root / "configs/stage1-development-launch-graph.json"
    materialized_task_sha256 = sha256(original_tasks)
    materialized_graph_sha256 = sha256(original_graph)
    materialized_graph = json.loads(original_graph.read_text())
    if not (
        materialized_graph.get("status") == "materialized-not-submitted"
        and materialized_graph.get("automatic_submission") is False
        and materialized_graph.get("training_runs") == 96
        and materialized_graph.get("unique_sources") == 48
        and materialized_graph.get("task_file_sha256") == materialized_task_sha256
        and materialized_graph.get("development_present") is False
        and materialized_graph.get("confirmation_present") is False
        and materialized_graph.get("ood_present") is False
    ):
        raise ValueError("materialized Stage-1 predecessor changed")
    policy = json.loads(policy_path.read_text())
    graph = json.loads(launch_graph_path.read_text())
    if not (
        policy.get("stage") == "stage1-development"
        and policy.get("task_count") == 96
        and policy.get("pair_count") == 48
        and policy.get("cell_count") == 24
        and policy.get("unique_source_count") == 48
        and policy.get("materialized_graph_sha256") == materialized_graph_sha256
        and policy.get("materialized_task_file_sha256") == materialized_task_sha256
        and policy.get("balanced_selection", {}).get("maximum_advanced_cells") == 1
        and policy.get("balanced_selection", {}).get("confirmation_metrics_used")
        is False
        and policy.get("balanced_selection", {}).get("ood_metrics_used") is False
        and policy.get("balanced_selection", {}).get("posthoc_diagnostic_metrics_used")
        is False
    ):
        raise ValueError("Stage-1 development policy changed")
    if not (
        graph.get("status") == "prepared-not-submitted"
        and graph.get("derived_from_immutable_materialized_graph") is True
        and graph.get("materialized_graph_sha256") == materialized_graph_sha256
        and graph.get("materialized_task_file_sha256") == materialized_task_sha256
        and graph.get("launch_task_file_sha256") == sha256(launch_tasks)
        and graph.get("policy_sha256") == sha256(policy_path)
        and graph.get("training_runs") == 96
        and graph.get("unique_sources") == 48
        and graph.get("automatic_confirmation") is False
        and graph.get("automatic_ood") is False
        and graph.get("automatic_hosted") is False
        and graph.get("automatic_successor") is False
    ):
        raise ValueError("Stage-1 launch graph changed")
    gates = policy["pair_gates"]
    expected_gates = {
        "required_seeds": 2,
        "shared_initialization": "exact per seed",
        "common_training_draw_prefix_calls": 32,
        "official_seconds_range": [59.5, 61.5],
        "finite_trajectory_and_state": True,
        "minimum_loopholing_to_plain_steps_per_second_each_seed": 0.8,
        "maximum_loopholing_to_plain_final_train_loss_ratio_each_seed": 1.10,
        "maximum_mean_loopholing_to_plain_final_train_loss_ratio": 1.05,
        "minimum_native_ancestral_exact_correct_delta_each_seed": 1,
        "minimum_native_ancestral_aggregate_correct_delta": 2,
    }
    if gates != expected_gates:
        raise ValueError("prespecified strict pair gates changed")

    coverage = Counter(
        (
            task["method"],
            int(task["seed"]),
            int(task["depth"]),
            int(task["width"]),
            system_id(task),
        )
        for task in tasks
    )
    if (
        len(tasks) != 96
        or len({task["run_id"] for task in tasks}) != 96
        or len({task["config_id"] for task in tasks}) != 48
        or len({task["pair_id"] for task in tasks}) != 48
        or {task["method"] for task in tasks} != set(METHODS)
        or {int(task["seed"]) for task in tasks} != set(SEEDS)
        or any(value != 1 for value in coverage.values())
        or len(coverage) != 96
    ):
        raise ValueError("exact Stage-1 development factorial coverage changed")
    if any(
        task["stage"] != "stage1"
        or task["role"] != "broad-development-architecture-system-comparison"
        or int(task["heads"]) != 4
        or float(task["pad_loss_weight"]) != 1.0
        or float(task["loophole_rate"])
        != (0.9 if task["method"] == "loopholing" else 0.0)
        for task in tasks
    ):
        raise ValueError("Stage-1 constants or role changed")
    source_map = {}
    for task in tasks:
        source_map.setdefault(task["config_id"], task)
    if set(source_map) != set(materialized_graph.get("source_sha256", {})):
        raise ValueError("materialized Stage-1 source configuration coverage changed")
    for config, task in source_map.items():
        source = root / task["source"]
        if not (
            sha256(source)
            == task["source_sha256"]
            == materialized_graph["source_sha256"][config]
        ):
            raise ValueError(f"source/task hash differs: {config}")
        predecessor = json.loads(
            (root / f"configs/source-attestations/stage1-{config}.json").read_text()
        )
        if predecessor.get("generated_sha256") != task["source_sha256"]:
            raise ValueError(f"source predecessor attestation differs: {config}")
    data_policy = validate_data_root(root / "data/stage1-development-id")
    for seed in SEEDS:
        manifest = root / f"manifests/stage1-development-seed{seed}.json"
        payload = json.loads(manifest.read_text())
        if not (
            payload["runtime"]["seeds"] == [seed]
            and float(payload["runtime"]["total_training_time_seconds"]) == 60.0
            and Path(payload["data"]["data_root"]).resolve()
            == (root / "data/stage1-development-id").resolve()
            and graph["manifest_sha256"][str(seed)] == sha256(manifest)
        ):
            raise ValueError(f"Stage-1 development manifest changed: seed {seed}")

    cpu = json.loads(
        (root / "status/stage1-development-cpu-contracts.json").read_text()
    )
    if not (
        cpu.get("status") == "passed"
        and cpu.get("launch_eligible") is True
        and cpu.get("device") == "cpu"
        and cpu.get("configuration_count") == 48
        and cpu.get("passed_configuration_count") == 48
        and cpu.get("failed_configuration_count") == 0
        and cpu.get("task_file_sha256") == sha256(launch_tasks)
    ):
        raise ValueError("Stage-1 CPU source/optimizer contracts did not pass")
    cpu_results = {result["config_id"]: result for result in cpu.get("results", [])}
    if set(cpu_results) != set(source_map):
        raise ValueError("Stage-1 CPU source/optimizer contract coverage changed")
    for config, result in cpu_results.items():
        if not (
            result.get("status") == "passed"
            and result.get("device") == "cpu"
            and result.get("source_sha256") == source_map[config]["source_sha256"]
            and result.get("model_state", {}).get("all_finite") is True
            and result.get("optimizer_state", {}).get("all_on_device") is True
            and result.get("optimizer_state", {}).get("all_finite") is True
            and result.get("optimizer_state_roundtrip", {}).get("status") == "passed"
        ):
            raise ValueError(f"Stage-1 CPU contract failed: {config}")
    cuda_paths = sorted(
        (root / "status/stage1-development-cuda-preflight").glob("*.json")
    )
    if len(cuda_paths) != 48:
        raise ValueError("Stage-1 CUDA source/optimizer contract coverage changed")
    cuda_results = [json.loads(path.read_text()) for path in cuda_paths]
    if {result.get("config_id") for result in cuda_results} != set(source_map):
        raise ValueError("Stage-1 CUDA source/optimizer configuration coverage changed")
    for result in cuda_results:
        config = result["config_id"]
        if not (
            result.get("status") == "passed"
            and result.get("device") == "cuda"
            and result.get("source_sha256") == source_map[config]["source_sha256"]
            and result.get("optimizer_state", {}).get("all_on_device") is True
            and result.get("optimizer_state", {}).get("all_finite") is True
            and result.get("optimizer_state_roundtrip", {}).get("status") == "passed"
            and result.get("model_state", {}).get("all_finite") is True
        ):
            raise ValueError(f"Stage-1 CUDA contract failed: {config}")
    return {
        "policy": policy,
        "data_policy": data_policy,
        "launch_graph": graph,
        "materialized_task_file_sha256": materialized_task_sha256,
        "materialized_graph_sha256": materialized_graph_sha256,
    }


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
        raise RuntimeError(f"{run_id}: worker lifecycle failed")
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
        raise ValueError(f"{run_id}: telemetry hash binding differs")
    if not (
        telemetry.get("schema_version") == 2
        and telemetry.get("run_id") == run_id
        and telemetry.get("method") == task["method"]
        and int(telemetry.get("seed")) == int(task["seed"])
        and task["source_sha256"] == bindings["source_sha256"]
    ):
        raise ValueError(f"{run_id}: telemetry identity differs")
    data = telemetry.get("data_policy", {})
    if not (
        data.get("status") == "sealed-train-plus-frozen-development-id"
        and data.get("physical_files") == sorted(EXPECTED_DATA_SHA256)
        and data.get("file_sha256") == EXPECTED_DATA_SHA256
        and data.get("train_examples") == 600
        and data.get("development_examples") == 100
        and data.get("confirmation_present") is False
        and data.get("ood_present") is False
        and data.get("hosted_access") is False
    ):
        raise ValueError(f"{run_id}: development-only data policy differs")
    if not (
        monitor.get("status") == "passed"
        and monitor.get("run_id") == run_id
        and int(monitor.get("valid_samples", 0)) >= 2
        and monitor.get("csv_sha256") == sha256(paths["monitor_csv"])
    ):
        raise ValueError(f"{run_id}: GPU monitor failed")

    seeds = official.get("seeds", [])
    if len(seeds) != 1 or int(seeds[0]["seed"]) != int(task["seed"]):
        raise ValueError(f"{run_id}: official seed differs")
    result = seeds[0]
    steps = int(result["completed_training_steps"])
    seconds = finite_number(result["training_seconds"], "training seconds")
    final_loss = finite_number(result["final_train_loss"], "final train loss")
    if not 59.5 <= seconds <= 61.5 or steps < 50:
        raise ValueError(f"{run_id}: official time/update operational gate failed")
    if int(result["training_batch_size"]) != int(task["batch_size"]):
        raise ValueError(f"{run_id}: official batch differs")
    if set(result.get("evaluation", {})) != {"test"}:
        raise ValueError(f"{run_id}: official evaluation exposed a forbidden split")
    native = result["evaluation"]["test"]
    if int(native["example_count"]) != 100:
        raise ValueError(f"{run_id}: official development coverage differs")
    native_accuracy = finite_number(native["exact_accuracy"], "native exact accuracy")
    native_loss = finite_number(native["loss"], "native evaluation loss")
    native_correct = int(native["correct_examples"])
    if native_correct != round(native_accuracy * 100):
        raise ValueError(f"{run_id}: native exact count/accuracy differs")
    recorded_native = telemetry.get("official_native_ancestral", {})
    if not (
        recorded_native.get("sampler") == "ancestral"
        and int(recorded_native.get("denoiser_calls", 0)) > 0
        and recorded_native.get("development_id") == native
    ):
        raise ValueError(f"{run_id}: official native telemetry differs")

    trajectory = [
        point
        for point in official.get("structured_metrics", [])
        if point.get("type") == "train"
    ]
    trajectory_steps = [int(point["step"]) for point in trajectory]
    trajectory_losses = [
        finite_number(point["loss"], "trajectory loss") for point in trajectory
    ]
    if (
        not trajectory
        or trajectory_steps[0] != 1
        or trajectory_steps[-1] != steps
        or trajectory_steps != sorted(set(trajectory_steps))
        or not rounded_metric_matches(final_loss, trajectory_losses[-1])
    ):
        raise ValueError(f"{run_id}: finite training trajectory coverage differs")

    cycle = telemetry.get("dataloader_cycle_accounting", {})
    expected_batches, expected_examples = EXPECTED_CYCLING[int(task["batch_size"])]
    if not (
        cycle.get("capture_point")
        == "official-training-loader-after-source-batch-resolution"
        and int(cycle.get("physical_train_examples", 0)) == 600
        and int(cycle.get("batches_per_cycle", 0)) == expected_batches
        and int(cycle.get("examples_per_complete_cycle", 0)) == expected_examples
        and int(cycle.get("completed_steps", 0)) == steps
        and cycle.get("cycled_more_than_once") is True
        and telemetry.get("resize_called") is True
    ):
        raise ValueError(f"{run_id}: loader cycling differs")
    draw_prefix = telemetry.get("common_draw_prefix", [])
    if len(draw_prefix) != DRAW_PREFIX_CALLS or [
        int(item["objective_call"]) for item in draw_prefix
    ] != list(range(1, 33)):
        raise ValueError(f"{run_id}: common training draw coverage differs")
    state = telemetry.get("optimizer_state", {})
    groups = telemetry.get("optimizer_parameter_groups", [])
    names = [name for group in groups for name in group.get("parameter_names", [])]
    if not (
        state.get("all_on_device") is True
        and state.get("all_finite") is True
        and telemetry.get("optimizer_state_roundtrip", {}).get("status") == "passed"
        and groups
        and names
        and len(names) == len(set(names))
    ):
        raise ValueError(f"{run_id}: optimizer state/group contract differs")
    pass_info = telemetry.get("loopholing_pass_telemetry", {})
    if int(pass_info.get("objective_calls", 0)) != steps:
        raise ValueError(f"{run_id}: objective/pass count differs")
    method = task["method"]
    if method == "plain":
        if not (
            int(pass_info.get("plain_unused_alignment_draws", -1)) == steps
            and int(pass_info.get("extra_no_grad_denoise_passes", -1)) == 0
            and telemetry.get("loopholing_carry", {}).get("supported") is False
        ):
            raise ValueError(f"{run_id}: plain alignment/pass contract differs")
    else:
        rate = finite_number(
            pass_info.get("empirical_self_condition_rate"), "Loopholing rate"
        )
        carry = telemetry.get("loopholing_carry", {})
        if not (
            abs(rate - 0.9) <= 0.03
            and carry.get("supported") is True
            and int(carry.get("nonzero_elements", 0)) > 0
            and finite_number(carry.get("weight_rms"), "carry weight RMS") >= 0
            and finite_number(carry.get("bias_rms"), "carry bias RMS") >= 0
        ):
            raise ValueError(f"{run_id}: Loopholing rate/carry contract differs")
    if [int(point["objective_call"]) for point in components] != sorted(
        {int(point["objective_call"]) for point in components}
    ):
        raise ValueError(f"{run_id}: component trace ordering differs")
    if [int(point["step"]) for point in optimizer] != sorted(
        {int(point["step"]) for point in optimizer}
    ):
        raise ValueError(f"{run_id}: optimizer trace ordering differs")

    diagnostic_rows = telemetry.get("posthoc_inference_diagnostics", [])
    diagnostics = {item.get("mode"): item for item in diagnostic_rows}
    if len(diagnostic_rows) != 6 or set(diagnostics) != set(DIAGNOSTIC_MODES):
        raise ValueError(f"{run_id}: post-hoc diagnostic coverage differs")
    native_calls = int(recorded_native["denoiser_calls"])
    for mode, item in diagnostics.items():
        expected_calls = native_calls if mode.startswith("native-call") else 10
        if not (
            item.get("posthoc_no_retraining") is True
            and int(item.get("example_count", 0)) == 100
            and int(item.get("denoiser_calls", 0)) == expected_calls
            and 0 <= int(item.get("correct_examples", -1)) <= 100
            and finite_number(item.get("strict_exact_accuracy"), "diagnostic accuracy")
            == int(item["correct_examples"]) / 100
            and int(item.get("support_invalid_count", -1)) == 0
            and item.get("common_random_fingerprints")
        ):
            raise ValueError(f"{run_id}: diagnostic contract failed: {mode}")
    if method == "plain":
        for prefix in (
            "native-call-ancestral",
            "ten-call-ancestral",
            "ten-call-adaptive",
        ):
            on, off = (
                diagnostics[f"{prefix}-carry-on"],
                diagnostics[f"{prefix}-carry-off"],
            )
            for key in (
                "correct_examples",
                "syntax_invalid_count",
                "length_mismatch_count",
                "common_random_fingerprints",
            ):
                if on[key] != off[key]:
                    raise ValueError(
                        f"{run_id}: plain carry no-op differs: {prefix}/{key}"
                    )

    return {
        "run_id": run_id,
        "pair_id": task["pair_id"],
        "cell_id": cell_id(task),
        "architecture_id": architecture_id(task),
        "system_id": system_id(task),
        "optimizer_kind": task["optimizer_kind"],
        "method": method,
        "seed": int(task["seed"]),
        "depth": int(task["depth"]),
        "width": int(task["width"]),
        "heads": int(task["heads"]),
        "batch_size": int(task["batch_size"]),
        "completed_training_steps": steps,
        "training_seconds": seconds,
        "steps_per_second": steps / seconds,
        "examples_per_second": steps * int(task["batch_size"]) / seconds,
        "step1_train_loss": trajectory_losses[0],
        "final_train_loss": final_loss,
        "trajectory_points": len(trajectory),
        "native_ancestral_calls": native_calls,
        "native_development_loss": native_loss,
        "native_development_correct": native_correct,
        "native_development_accuracy": native_accuracy,
        "diagnostics": {
            mode: {
                "correct_examples": int(item["correct_examples"]),
                "strict_exact_accuracy": float(item["strict_exact_accuracy"]),
                "syntax_valid_rate": float(item["syntax_valid_rate"]),
                "length_match_rate": float(item["length_match_rate"]),
                "seconds": float(item["seconds"]),
                "common_random_fingerprints": item["common_random_fingerprints"],
            }
            for mode, item in diagnostics.items()
        },
        "self_condition_rate": float(
            pass_info.get("empirical_self_condition_rate", 0.0)
        ),
        "shared_initialization_sha256": telemetry["shared_initialization"]["sha256"],
        "draw_prefix_sha256": [point["sha256"] for point in draw_prefix],
        "peak_process_memory_mib": float(monitor["peak_process_memory_mib"]),
        "torch_peak_memory_allocated_bytes": int(
            telemetry["torch_peak_memory_allocated_bytes_including_posthoc"]
        ),
        "source_sha256": bindings["source_sha256"],
        "official_result_sha256": bindings["official_result_sha256"],
        "telemetry_sha256": sha256(paths["telemetry"]),
    }


def fingerprint_projection(records: list[dict]) -> list[dict]:
    return [
        {
            "batch_index": item["batch_index"],
            "diagnostic_seed": item["diagnostic_seed"],
            "batch_examples": item["batch_examples"],
            "prior_sha256": item["prior_sha256"],
            "rng_before_calls_sha256": item["rng_before_calls_sha256"],
            "rng_after_calls_sha256": item["rng_after_calls_sha256"],
        }
        for item in records
    ]


def analyze(root: Path, policy_path: Path) -> dict:
    task_path = root / "configs/stage1-development-tasks.tsv"
    tasks = read_tsv(task_path)
    static = validate_static(root, tasks, policy_path)
    runs = [load_run(root, task) for task in tasks]

    by_pair = defaultdict(dict)
    for run in runs:
        if run["method"] in by_pair[run["pair_id"]]:
            raise ValueError(f"duplicate method in pair: {run['pair_id']}")
        by_pair[run["pair_id"]][run["method"]] = run
    if len(by_pair) != 48 or any(
        set(pair) != set(METHODS) for pair in by_pair.values()
    ):
        raise ValueError("Stage-1 paired coverage changed")
    pairs = []
    for pair_id in sorted(by_pair):
        plain, loop = by_pair[pair_id]["plain"], by_pair[pair_id]["loopholing"]
        if plain["cell_id"] != loop["cell_id"] or plain["seed"] != loop["seed"]:
            raise ValueError(f"pair identity differs: {pair_id}")
        if (
            plain["shared_initialization_sha256"]
            != loop["shared_initialization_sha256"]
        ):
            raise ValueError(f"shared initialization differs: {pair_id}")
        if plain["draw_prefix_sha256"] != loop["draw_prefix_sha256"]:
            mismatch = next(
                index
                for index, (left, right) in enumerate(
                    zip(
                        plain["draw_prefix_sha256"],
                        loop["draw_prefix_sha256"],
                        strict=True,
                    ),
                    1,
                )
                if left != right
            )
            raise ValueError(
                f"common training draw differs: {pair_id} at call {mismatch}"
            )
        if plain["native_ancestral_calls"] != loop["native_ancestral_calls"]:
            raise ValueError(f"native denoiser call count differs: {pair_id}")
        for mode in DIAGNOSTIC_MODES:
            left = fingerprint_projection(
                plain["diagnostics"][mode]["common_random_fingerprints"]
            )
            right = fingerprint_projection(
                loop["diagnostics"][mode]["common_random_fingerprints"]
            )
            if left != right:
                raise ValueError(
                    f"post-hoc common random stream differs: {pair_id}/{mode}"
                )
        for prefix in (
            "native-call-ancestral",
            "ten-call-ancestral",
            "ten-call-adaptive",
        ):
            on = fingerprint_projection(
                loop["diagnostics"][f"{prefix}-carry-on"]["common_random_fingerprints"]
            )
            off = fingerprint_projection(
                loop["diagnostics"][f"{prefix}-carry-off"]["common_random_fingerprints"]
            )
            if on != off:
                raise ValueError(
                    f"Loopholing carry ablation random stream differs: {pair_id}/{prefix}"
                )
        throughput_ratio = loop["steps_per_second"] / plain["steps_per_second"]
        fit_ratio = loop["final_train_loss"] / plain["final_train_loss"]
        native_delta = (
            loop["native_development_correct"] - plain["native_development_correct"]
        )
        pairs.append(
            {
                "pair_id": pair_id,
                "cell_id": plain["cell_id"],
                "architecture_id": plain["architecture_id"],
                "system_id": plain["system_id"],
                "seed": plain["seed"],
                "loopholing_to_plain_steps_per_second_ratio": throughput_ratio,
                "loopholing_to_plain_final_train_loss_ratio": fit_ratio,
                "native_ancestral_exact_correct_delta": native_delta,
                "native_ancestral_accuracy_delta": native_delta / 100,
                "diagnostic_exact_correct_deltas": {
                    mode: loop["diagnostics"][mode]["correct_examples"]
                    - plain["diagnostics"][mode]["correct_examples"]
                    for mode in DIAGNOSTIC_MODES
                },
                "loopholing_carry_on_minus_off_correct": {
                    prefix: loop["diagnostics"][f"{prefix}-carry-on"][
                        "correct_examples"
                    ]
                    - loop["diagnostics"][f"{prefix}-carry-off"]["correct_examples"]
                    for prefix in (
                        "native-call-ancestral",
                        "ten-call-ancestral",
                        "ten-call-adaptive",
                    )
                },
                "common_training_draw_prefix_calls": DRAW_PREFIX_CALLS,
                "posthoc_common_random_modes": len(DIAGNOSTIC_MODES),
            }
        )

    by_cell_runs = defaultdict(list)
    by_cell_pairs = defaultdict(list)
    for run in runs:
        by_cell_runs[run["cell_id"]].append(run)
    for pair in pairs:
        by_cell_pairs[pair["cell_id"]].append(pair)
    if len(by_cell_runs) != 24 or any(
        len(values) != 4 for values in by_cell_runs.values()
    ):
        raise ValueError("Stage-1 cell/run coverage changed")
    if set(by_cell_runs) != set(by_cell_pairs) or any(
        len(values) != 2 for values in by_cell_pairs.values()
    ):
        raise ValueError("Stage-1 cell/pair coverage changed")

    gates = static["policy"]["pair_gates"]
    cells = []
    accuracy_surface = []
    fit_surface = []
    throughput_surface = []
    diagnostic_surface = []
    for cid in sorted(by_cell_runs):
        cell_runs = by_cell_runs[cid]
        cell_pairs = sorted(by_cell_pairs[cid], key=lambda item: item["seed"])
        if [item["seed"] for item in cell_pairs] != list(SEEDS):
            raise ValueError(f"two-seed pair coverage differs: {cid}")
        methods = {
            method: sorted(
                (run for run in cell_runs if run["method"] == method),
                key=lambda item: item["seed"],
            )
            for method in METHODS
        }
        sample = cell_runs[0]
        for method, values in methods.items():
            accuracy_surface.append(
                {
                    "cell_id": cid,
                    "architecture_id": sample["architecture_id"],
                    "system_id": sample["system_id"],
                    "method": method,
                    "seed_correct": {
                        str(item["seed"]): item["native_development_correct"]
                        for item in values
                    },
                    "aggregate_correct_of_200": sum(
                        item["native_development_correct"] for item in values
                    ),
                    "mean_native_ancestral_accuracy": statistics.fmean(
                        item["native_development_accuracy"] for item in values
                    ),
                    "mean_native_development_loss": statistics.fmean(
                        item["native_development_loss"] for item in values
                    ),
                }
            )
            fit_surface.append(
                {
                    "cell_id": cid,
                    "architecture_id": sample["architecture_id"],
                    "system_id": sample["system_id"],
                    "method": method,
                    "seed_final_train_loss": {
                        str(item["seed"]): item["final_train_loss"] for item in values
                    },
                    "mean_final_train_loss": statistics.fmean(
                        item["final_train_loss"] for item in values
                    ),
                    "mean_step1_train_loss": statistics.fmean(
                        item["step1_train_loss"] for item in values
                    ),
                }
            )
            throughput_surface.append(
                {
                    "cell_id": cid,
                    "architecture_id": sample["architecture_id"],
                    "system_id": sample["system_id"],
                    "method": method,
                    "seed_steps_per_second": {
                        str(item["seed"]): item["steps_per_second"] for item in values
                    },
                    "mean_steps_per_second": statistics.fmean(
                        item["steps_per_second"] for item in values
                    ),
                    "mean_examples_per_second": statistics.fmean(
                        item["examples_per_second"] for item in values
                    ),
                    "mean_peak_process_memory_mib": statistics.fmean(
                        item["peak_process_memory_mib"] for item in values
                    ),
                }
            )
            for mode in DIAGNOSTIC_MODES:
                diagnostic_surface.append(
                    {
                        "cell_id": cid,
                        "architecture_id": sample["architecture_id"],
                        "system_id": sample["system_id"],
                        "method": method,
                        "mode": mode,
                        "seed_correct": {
                            str(item["seed"]): item["diagnostics"][mode][
                                "correct_examples"
                            ]
                            for item in values
                        },
                        "aggregate_correct_of_200": sum(
                            item["diagnostics"][mode]["correct_examples"]
                            for item in values
                        ),
                        "mean_strict_exact_accuracy": statistics.fmean(
                            item["diagnostics"][mode]["strict_exact_accuracy"]
                            for item in values
                        ),
                        "mean_syntax_valid_rate": statistics.fmean(
                            item["diagnostics"][mode]["syntax_valid_rate"]
                            for item in values
                        ),
                        "mean_length_match_rate": statistics.fmean(
                            item["diagnostics"][mode]["length_match_rate"]
                            for item in values
                        ),
                    }
                )

        throughput_ratios = [
            item["loopholing_to_plain_steps_per_second_ratio"] for item in cell_pairs
        ]
        fit_ratios = [
            item["loopholing_to_plain_final_train_loss_ratio"] for item in cell_pairs
        ]
        native_deltas = [
            item["native_ancestral_exact_correct_delta"] for item in cell_pairs
        ]
        aggregate_delta = sum(native_deltas)
        mean_fit_ratio = statistics.fmean(fit_ratios)
        gate_results = {
            "two_seed_coverage": len(cell_pairs) == 2,
            "throughput_each_seed": min(throughput_ratios)
            >= float(gates["minimum_loopholing_to_plain_steps_per_second_each_seed"]),
            "fit_each_seed": max(fit_ratios)
            <= float(
                gates["maximum_loopholing_to_plain_final_train_loss_ratio_each_seed"]
            ),
            "fit_mean": mean_fit_ratio
            <= float(gates["maximum_mean_loopholing_to_plain_final_train_loss_ratio"]),
            "native_accuracy_each_seed": min(native_deltas)
            >= int(gates["minimum_native_ancestral_exact_correct_delta_each_seed"]),
            "native_accuracy_aggregate": aggregate_delta
            >= int(gates["minimum_native_ancestral_aggregate_correct_delta"]),
        }
        eligible = all(gate_results.values())
        normalized_margins = {
            "native_accuracy": min(native_deltas)
            / float(gates["minimum_native_ancestral_exact_correct_delta_each_seed"]),
            "throughput": (min(throughput_ratios) - 0.8) / 0.2,
            "fit_each_seed": (1.10 - max(fit_ratios)) / 0.10,
            "fit_mean": (1.05 - mean_fit_ratio) / 0.05,
        }
        balanced_score = min(normalized_margins.values())
        cells.append(
            {
                "cell_id": cid,
                "architecture_id": sample["architecture_id"],
                "system_id": sample["system_id"],
                "optimizer_kind": sample["optimizer_kind"],
                "depth": sample["depth"],
                "width": sample["width"],
                "heads": sample["heads"],
                "batch_size": sample["batch_size"],
                "seed_native_correct_deltas": {
                    str(item["seed"]): item["native_ancestral_exact_correct_delta"]
                    for item in cell_pairs
                },
                "aggregate_native_correct_delta_of_200": aggregate_delta,
                "seed_throughput_ratios": {
                    str(item["seed"]): item[
                        "loopholing_to_plain_steps_per_second_ratio"
                    ]
                    for item in cell_pairs
                },
                "minimum_throughput_ratio": min(throughput_ratios),
                "seed_final_train_loss_ratios": {
                    str(item["seed"]): item[
                        "loopholing_to_plain_final_train_loss_ratio"
                    ]
                    for item in cell_pairs
                },
                "mean_final_train_loss_ratio": mean_fit_ratio,
                "maximum_final_train_loss_ratio": max(fit_ratios),
                "gate_results": gate_results,
                "eligible": eligible,
                "normalized_balanced_gate_margins": normalized_margins,
                "balanced_maximin_score": balanced_score,
                "diagnostic_aggregate_exact_correct_deltas": {
                    mode: sum(
                        item["diagnostic_exact_correct_deltas"][mode]
                        for item in cell_pairs
                    )
                    for mode in DIAGNOSTIC_MODES
                },
                "loopholing_carry_on_minus_off_aggregate_correct": {
                    prefix: sum(
                        item["loopholing_carry_on_minus_off_correct"][prefix]
                        for item in cell_pairs
                    )
                    for prefix in (
                        "native-call-ancestral",
                        "ten-call-ancestral",
                        "ten-call-adaptive",
                    )
                },
            }
        )

    eligible = [item for item in cells if item["eligible"]]
    ranked = sorted(
        eligible,
        key=lambda item: (
            -item["balanced_maximin_score"],
            -item["aggregate_native_correct_delta_of_200"],
            item["maximum_final_train_loss_ratio"],
            -item["minimum_throughput_ratio"],
            item["cell_id"],
        ),
    )
    selected = ranked[:1]
    if len(selected) > 1:
        raise ValueError("Stage-1 selection cap was exceeded")
    followup_warranted = bool(selected)
    followup = {
        "warranted": followup_warranted,
        "reason": (
            "One strict-gate cell advanced; PAD=1/rate=0.9 was the only Stage-1 setting, so an ID-development PAD/rate subgrid is required before confirmation."
            if followup_warranted
            else "No cell passed strict two-seed plain-vs-Loopholing gates; PAD/rate tuning is not warranted and confirmation remains blocked."
        ),
        "proposed_if_warranted": {
            "pad_loss_weights": [0.0, 0.3, 1.0],
            "loopholing_rates": [0.5, 0.9],
            "data": "same frozen 100-example development ID only",
            "status": "recommendation-only-not-materialized-not-launched",
        }
        if followup_warranted
        else None,
    }

    return {
        "schema_version": 1,
        "status": "passed",
        "stage": "stage1-development",
        "run_root": str(root),
        "operational_summary": {
            "runs_passed": len(runs),
            "runs_expected": 96,
            "pairs_passed": len(pairs),
            "pairs_expected": 48,
            "cells_analyzed": len(cells),
            "cells_expected": 24,
            "cpu_source_optimizer_contracts_passed": 48,
            "cuda_source_optimizer_contracts_passed": 48,
            "common_training_draw_pairs_passed": 48,
            "posthoc_common_random_mode_pairs_passed": 48 * len(DIAGNOSTIC_MODES),
            "finite_trajectories_and_state": 96,
            "training_seconds_range": [
                min(run["training_seconds"] for run in runs),
                max(run["training_seconds"] for run in runs),
            ],
            "completed_steps_range": [
                min(run["completed_training_steps"] for run in runs),
                max(run["completed_training_steps"] for run in runs),
            ],
            "loopholing_empirical_rate_range": [
                min(
                    run["self_condition_rate"]
                    for run in runs
                    if run["method"] == "loopholing"
                ),
                max(
                    run["self_condition_rate"]
                    for run in runs
                    if run["method"] == "loopholing"
                ),
            ],
            "physical_data": static["data_policy"],
            "confirmation_accessed": False,
            "ood_accessed": False,
            "hosted_accessed": False,
        },
        "accuracy_surface": accuracy_surface,
        "fit_surface": fit_surface,
        "throughput_surface": throughput_surface,
        "posthoc_diagnostic_surface": diagnostic_surface,
        "paired_seed_comparisons": pairs,
        "cell_gate_results": cells,
        "selection": {
            "policy_sha256": sha256(policy_path),
            "maximum_advanced_cells": 1,
            "eligible_cell_count": len(eligible),
            "advanced_cell_count": len(selected),
            "advanced_cells": selected,
            "posthoc_diagnostics_used_for_selection": False,
            "confirmation_metrics_used": False,
            "ood_metrics_used": False,
        },
        "pad_rate_followup": followup,
        "lifecycle": {
            "confirmation": "not-materialized:not-launched",
            "ood": "not-materialized:not-launched",
            "hosted": "not-submitted",
            "automatic_successor": False,
        },
        "task_file_sha256": sha256(task_path),
        "materialized_task_file_sha256": static["materialized_task_file_sha256"],
        "materialized_graph_sha256": static["materialized_graph_sha256"],
        "launch_graph_sha256": sha256(
            root / "configs/stage1-development-launch-graph.json"
        ),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args.run_root.resolve(), args.policy.resolve())
    atomic_json(args.output.resolve(), result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "runs_passed": result["operational_summary"]["runs_passed"],
                "eligible_cells": result["selection"]["eligible_cell_count"],
                "advanced_cells": [
                    item["cell_id"] for item in result["selection"]["advanced_cells"]
                ],
                "pad_rate_followup_warranted": result["pad_rate_followup"]["warranted"],
            },
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
