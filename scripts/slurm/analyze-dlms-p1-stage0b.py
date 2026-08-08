#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed train-only Stage 0B system-screen analysis and capped selection."""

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
    EXPECTED_CYCLING,
    METHODS,
    SOURCE_SHA256,
    STAGE0B_SEEDS,
    atomic_json,
    read_tsv,
    rounded_metric_matches,
    sha256,
    validate_train_only_root,
)

RECIPES = {
    "A-legacy": ("adamw", 3e-4, "cosine", "legacy"),
    "A-constant": ("adamw", 3e-3, "constant", "frozen"),
    "A-budget-cosine": ("adamw", 3e-3, "cosine", "frozen"),
    "A-budget-wsd": ("adamw", 3e-3, "wsd", "frozen"),
    "N-0006": ("capturable_nadam", 6e-4, "constant", "frozen"),
    "N-0010": ("capturable_nadam", 1e-3, "constant", "frozen"),
    "M-0006": ("native_muon", 6e-4, "constant", "frozen"),
    "M-0010": ("native_muon", 1e-3, "constant", "frozen"),
}
FAMILY_CAPS = {"adamw": 2, "capturable_nadam": 1, "native_muon": 1}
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


def recipe_id(task: dict[str, str]) -> str:
    suffix = task["config_id"].split(f"-b{task['batch_size']}-", 1)
    if len(suffix) != 2:
        raise ValueError(f"cannot recover recipe from {task['config_id']}")
    by_lower = {key.lower(): key for key in RECIPES}
    try:
        return by_lower[suffix[1]]
    except KeyError as error:
        raise ValueError(f"unknown recipe suffix: {suffix[1]}") from error


def system_id(task: dict[str, str]) -> str:
    return f"b{int(task['batch_size'])}-{recipe_id(task).lower()}"


def fixed_step(horizon: int) -> int:
    result = int(math.floor((0.8 * horizon) / 100.0) * 100)
    if result <= 0:
        raise ValueError("fixed analysis step is not positive")
    return result


def read_jsonl(path: Path) -> list[dict]:
    values = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    if not values or not finite(values):
        raise FloatingPointError(f"empty or non-finite JSONL: {path}")
    return values


def validate_static_inputs(
    root: Path, tasks: list[dict[str, str]], policy: dict
) -> dict[str, int]:
    if (
        policy.get("stage") != "stage0b"
        or policy.get("selection", {}).get("family_caps") != FAMILY_CAPS
    ):
        raise ValueError("Stage 0B selection policy changed")
    if policy.get("data_policy") != {
        "physical_files": ["dataset_config.json", "train.jsonl", "train_probe.jsonl"],
        "development_loaded": False,
        "confirmation_loaded": False,
        "ood_loaded": False,
    }:
        raise ValueError("train-only selection policy changed")
    expected = Counter(
        (method, batch, rid, seed)
        for method in METHODS
        for batch in BATCHES
        for rid in RECIPES
        for seed in STAGE0B_SEEDS
    )
    observed = Counter(
        (task["method"], int(task["batch_size"]), recipe_id(task), int(task["seed"]))
        for task in tasks
    )
    if (
        len(tasks) != 96
        or len({task["run_id"] for task in tasks}) != 96
        or observed != expected
    ):
        raise ValueError("exact Stage 0B task coverage changed")
    if any(
        task["stage"] != "stage0b"
        or task["role"] != "train-only-system-screen"
        or int(task["depth"]) != 2
        or int(task["width"]) != 128
        or int(task["heads"]) != 4
        or float(task["pad_loss_weight"]) != 1.0
        or float(task["loophole_rate"])
        != (0.9 if task["method"] == "loopholing" else 0.0)
        for task in tasks
    ):
        raise ValueError("Stage 0B task constants changed")

    horizon_path = root / "configs/stage0a-frozen-horizons.json"
    horizons_payload = json.loads(horizon_path.read_text())
    horizons = {key: int(value) for key, value in horizons_payload["horizons"].items()}
    expected_horizon_keys = {
        f"{method}:b{batch}" for method in METHODS for batch in BATCHES
    }
    if set(horizons) != expected_horizon_keys:
        raise ValueError("frozen horizon coverage changed")
    summary_path = root / "analysis/stage0a-operational-summary.json"
    if horizons_payload.get("stage0a_summary_sha256") != sha256(summary_path):
        raise ValueError("horizons are not bound to Stage 0A analysis")

    task_path = root / "configs/stage0b-tasks.tsv"
    graph = json.loads((root / "configs/stage0b-graph.json").read_text())
    if not (
        graph.get("status") == "materialized-not-submitted"
        and int(graph.get("training_runs", 0)) == 96
        and int(graph.get("unique_sources", 0)) == 48
        and graph.get("task_file_sha256") == sha256(task_path)
        and graph.get("frozen_horizons_sha256") == sha256(horizon_path)
        and graph.get("stage0a_summary_sha256") == sha256(summary_path)
        and graph.get("automatic_submission") is False
    ):
        raise ValueError("Stage 0B graph binding changed")
    source_map = graph.get("source_sha256", {})
    if len(source_map) != 48:
        raise ValueError("Stage 0B graph source coverage changed")
    unique_tasks = {}
    for task in tasks:
        unique_tasks.setdefault(task["config_id"], task)
    if set(unique_tasks) != set(source_map):
        raise ValueError("task/graph source configuration coverage differs")
    for config_id, task in unique_tasks.items():
        source = root / task["source"]
        attestation_path = (
            root / f"configs/source-attestations/stage0b-{config_id}.json"
        )
        attestation = json.loads(attestation_path.read_text())
        digest = sha256(source)
        if digest != task["source_sha256"] or digest != source_map[config_id]:
            raise ValueError(f"source hash binding differs: {config_id}")
        if (
            attestation.get("generated_sha256") != digest
            or attestation.get("method") != task["method"]
        ):
            raise ValueError(f"source attestation differs: {config_id}")
        rid = recipe_id(task)
        kind, lr, schedule, mode = RECIPES[rid]
        expected_horizon = (
            100_000
            if mode == "legacy"
            else horizons[f"{task['method']}:b{task['batch_size']}"]
        )
        if not (
            task["optimizer_kind"] == kind
            and float(task["learning_rate"]) == lr
            and task["schedule"] == schedule
            and int(task["schedule_horizon"]) == expected_horizon
        ):
            raise ValueError(f"recipe/horizon configuration differs: {config_id}")

    for method, expected_hash in SOURCE_SHA256.items():
        if sha256(root / f"inputs/{method}-current.py") != expected_hash:
            raise ValueError(f"snapshotted {method} source changed")
    validate_train_only_root(
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    cpu = json.loads((root / "status/stage0b-cpu-contracts.json").read_text())
    if not (
        cpu.get("status") == "passed"
        and cpu.get("launch_eligible") is True
        and cpu.get("device") == "cpu"
        and int(cpu.get("configuration_count", 0)) == 48
        and int(cpu.get("passed_configuration_count", 0)) == 48
        and int(cpu.get("failed_configuration_count", -1)) == 0
        and cpu.get("task_file_sha256") == sha256(task_path)
    ):
        raise ValueError("Stage 0B CPU contracts changed or did not pass")
    cpu_results = {result["config_id"]: result for result in cpu.get("results", [])}
    if set(cpu_results) != set(unique_tasks):
        raise ValueError("Stage 0B CPU contract configuration coverage changed")
    for config_id, result in cpu_results.items():
        if not (
            result.get("status") == "passed"
            and result.get("device") == "cpu"
            and result.get("source_sha256") == source_map[config_id]
            and result.get("model_state", {}).get("all_finite") is True
            and result.get("optimizer_state", {}).get("all_on_device") is True
            and result.get("optimizer_state", {}).get("all_finite") is True
            and result.get("optimizer_state_roundtrip", {}).get("status") == "passed"
        ):
            raise ValueError(f"Stage 0B CPU contract failed: {config_id}")
    cuda_paths = sorted((root / "status/stage0b-cuda-preflight").glob("*.json"))
    if len(cuda_paths) != 48:
        raise ValueError("Stage 0B CUDA contract coverage changed")
    cuda_results = [json.loads(path.read_text()) for path in cuda_paths]
    if {result.get("config_id") for result in cuda_results} != set(unique_tasks):
        raise ValueError("Stage 0B CUDA contract configuration coverage changed")
    for result in cuda_results:
        config_id = result["config_id"]
        if not (
            result.get("status") == "passed"
            and result.get("device") == "cuda"
            and result.get("source_sha256") == source_map[config_id]
            and result.get("optimizer_state", {}).get("all_on_device") is True
            and result.get("optimizer_state", {}).get("all_finite") is True
            and result.get("optimizer_state_roundtrip", {}).get("status") == "passed"
            and result.get("model_state", {}).get("all_finite") is True
        ):
            raise ValueError(f"Stage 0B CUDA contract failed: {config_id}")
    return horizons


def load_run(root: Path, task: dict[str, str], horizons: dict[str, int]) -> dict:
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
    if not all(finite(item) for item in (official, telemetry, monitor)):
        raise FloatingPointError(f"{run_id}: non-finite JSON artifact")
    source = root / task["source"]
    manifest = root / task["manifest"]
    bindings = {
        "source_sha256": sha256(source),
        "manifest_sha256": sha256(manifest),
        "official_result_sha256": sha256(paths["official"]),
        "component_trace_sha256": sha256(paths["components"]),
        "optimizer_trace_sha256": sha256(paths["optimizer"]),
    }
    if any(telemetry.get(key) != value for key, value in bindings.items()):
        raise ValueError(f"{run_id}: telemetry hash binding differs")
    if not (
        telemetry.get("run_id") == run_id
        and telemetry.get("method") == task["method"]
        and int(telemetry.get("seed")) == int(task["seed"])
        and task["source_sha256"] == bindings["source_sha256"]
    ):
        raise ValueError(f"{run_id}: telemetry identity differs")
    if telemetry.get("data_policy") != validate_train_only_root(
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    ):
        raise ValueError(f"{run_id}: train-only policy differs")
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
    batch = int(task["batch_size"])
    method = task["method"]
    horizon = horizons[f"{method}:b{batch}"]
    throughput_ratio = (steps / seconds) / (horizon / 60.0)
    if not 59.5 <= seconds <= 61.5:
        raise ValueError(f"{run_id}: official wall-clock gate failed ({seconds})")
    if int(result["training_batch_size"]) != batch or set(
        result.get("evaluation", {})
    ) != {"train_probe"}:
        raise ValueError(f"{run_id}: batch or train-only evaluation differs")
    trajectory = [
        point
        for point in official.get("structured_metrics", [])
        if point.get("type") == "train"
    ]
    trajectory_steps = [int(point["step"]) for point in trajectory]
    trajectory_losses = [
        finite_number(point["loss"], "trajectory loss") for point in trajectory
    ]
    target_step = fixed_step(horizon)
    target_present = target_step in trajectory_steps
    if (
        not trajectory
        or trajectory_steps[0] != 1
        or trajectory_steps[-1] != steps
        or len(set(trajectory_steps)) != len(trajectory_steps)
        or trajectory_steps != sorted(trajectory_steps)
        or not rounded_metric_matches(final_loss, trajectory_losses[-1])
    ):
        raise ValueError(f"{run_id}: finite train trajectory coverage differs")
    target_loss = (
        trajectory_losses[trajectory_steps.index(target_step)]
        if target_present
        else None
    )
    fixed_step_eligible = (
        throughput_ratio >= 0.8
        and target_present
        and target_loss is not None
        and target_loss < trajectory_losses[0]
    )

    expected_batches, expected_examples = EXPECTED_CYCLING[batch]
    cycle = telemetry.get("dataloader_cycle_accounting", {})
    if not (
        cycle.get("capture_point")
        == "official-training-loader-after-source-batch-resolution"
        and int(cycle.get("batches_per_cycle", 0)) == expected_batches
        and int(cycle.get("examples_per_complete_cycle", 0)) == expected_examples
        and int(cycle.get("completed_steps", 0)) == steps
        and cycle.get("cycled_more_than_once") is True
        and telemetry.get("resize_called") is True
    ):
        raise ValueError(f"{run_id}: loader cycling differs")
    draw_prefix = telemetry.get("common_draw_prefix", [])
    if len(draw_prefix) != DRAW_PREFIX_CALLS or [
        int(point["objective_call"]) for point in draw_prefix
    ] != list(range(1, DRAW_PREFIX_CALLS + 1)):
        raise ValueError(f"{run_id}: common draw coverage differs")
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
    component_calls = [int(point["objective_call"]) for point in components]
    optimizer_steps = [int(point["step"]) for point in optimizer]
    if (
        component_calls[0] != 1
        or optimizer_steps[0] != 1
        or component_calls != sorted(set(component_calls))
        or optimizer_steps != sorted(set(optimizer_steps))
    ):
        raise ValueError(f"{run_id}: detailed trace ordering differs")

    return {
        "run_id": run_id,
        "pair_id": task["pair_id"],
        "system_id": system_id(task),
        "recipe_id": recipe_id(task),
        "optimizer_kind": task["optimizer_kind"],
        "method": method,
        "batch_size": batch,
        "seed": int(task["seed"]),
        "completed_training_steps": steps,
        "training_seconds": seconds,
        "same_method_batch_throughput_ratio": throughput_ratio,
        "frozen_horizon": horizon,
        "fixed_analysis_step": target_step,
        "fixed_step_train_loss": target_loss,
        "fixed_step_selection_eligible": fixed_step_eligible,
        "step1_train_loss": trajectory_losses[0],
        "final_train_loss": final_loss,
        "trajectory_points": len(trajectory),
        "self_condition_rate": finite_number(
            pass_info.get("empirical_self_condition_rate"), "rate"
        ),
        "shared_initialization_sha256": telemetry["shared_initialization"]["sha256"],
        "draw_prefix_sha256": [point["sha256"] for point in draw_prefix],
        "source_sha256": bindings["source_sha256"],
        "official_result_sha256": bindings["official_result_sha256"],
        "telemetry_sha256": sha256(paths["telemetry"]),
    }


def analyze(root: Path, policy_path: Path) -> tuple[dict, dict]:
    task_path = root / "configs/stage0b-tasks.tsv"
    tasks = read_tsv(task_path)
    policy = json.loads(policy_path.read_text())
    horizons = validate_static_inputs(root, tasks, policy)
    runs = [load_run(root, task, horizons) for task in tasks]

    by_pair = defaultdict(dict)
    for run in runs:
        if run["method"] in by_pair[run["pair_id"]]:
            raise ValueError(f"duplicate method in pair: {run['pair_id']}")
        by_pair[run["pair_id"]][run["method"]] = run
    if len(by_pair) != 48 or any(
        set(pair) != set(METHODS) for pair in by_pair.values()
    ):
        raise ValueError("Stage 0B paired coverage changed")
    pairs = []
    for pair_id in sorted(by_pair):
        plain, loopholing = by_pair[pair_id]["plain"], by_pair[pair_id]["loopholing"]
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
            raise ValueError(f"common draw differs: {pair_id} at call {mismatch}")
        pairs.append(
            {
                "pair_id": pair_id,
                "system_id": plain["system_id"],
                "seed": plain["seed"],
                "common_draw_prefix_calls": DRAW_PREFIX_CALLS,
                "shared_initialization_sha256": plain["shared_initialization_sha256"],
                "loopholing_to_plain_throughput_ratio": (
                    loopholing["completed_training_steps"]
                    / loopholing["training_seconds"]
                )
                / (plain["completed_training_steps"] / plain["training_seconds"]),
            }
        )

    by_system = defaultdict(list)
    for run in runs:
        by_system[run["system_id"]].append(run)
    if len(by_system) != 24:
        raise ValueError("Stage 0B system coverage changed")
    systems = []
    for sid, selected_runs in sorted(by_system.items()):
        coverage = Counter((run["method"], run["seed"]) for run in selected_runs)
        expected = Counter(
            (method, seed) for method in METHODS for seed in STAGE0B_SEEDS
        )
        if len(selected_runs) != 4 or coverage != expected:
            raise ValueError(f"system evidence coverage differs: {sid}")
        kinds = {run["optimizer_kind"] for run in selected_runs}
        recipes = {run["recipe_id"] for run in selected_runs}
        batches = {run["batch_size"] for run in selected_runs}
        if len(kinds) != 1 or len(recipes) != 1 or len(batches) != 1:
            raise ValueError(f"system identity varies across evidence: {sid}")
        safe = all(run["fixed_step_selection_eligible"] for run in selected_runs)
        losses = [
            run["fixed_step_train_loss"]
            for run in selected_runs
            if run["fixed_step_train_loss"] is not None
        ]
        systems.append(
            {
                "system_id": sid,
                "recipe_id": next(iter(recipes)),
                "optimizer_kind": next(iter(kinds)),
                "batch_size": next(iter(batches)),
                "status": "safe" if safe else "excluded",
                "exclusion_reasons": []
                if safe
                else [
                    "one or more runs failed the 80% throughput plus finite decreasing fixed-step eligibility gate"
                ],
                "evidence_runs": sorted(run["run_id"] for run in selected_runs),
                "mean_fixed_step_train_loss": statistics.fmean(losses)
                if safe
                else None,
                "maximum_fixed_step_train_loss": max(losses) if safe else None,
                "minimum_same_method_batch_throughput_ratio": min(
                    run["same_method_batch_throughput_ratio"] for run in selected_runs
                ),
            }
        )

    selected_systems = []
    family_rankings = {}
    for kind, cap in FAMILY_CAPS.items():
        ranked = sorted(
            (
                system
                for system in systems
                if system["optimizer_kind"] == kind and system["status"] == "safe"
            ),
            key=lambda item: (
                item["mean_fixed_step_train_loss"],
                item["maximum_fixed_step_train_loss"],
                item["system_id"],
            ),
        )
        family_rankings[kind] = [item["system_id"] for item in ranked]
        selected_systems.extend(ranked[:cap])
    selected_counts = Counter(item["optimizer_kind"] for item in selected_systems)
    if not selected_systems or any(
        selected_counts[kind] > cap for kind, cap in FAMILY_CAPS.items()
    ):
        raise ValueError("no safe system was selected or a family cap was exceeded")
    selected_systems = sorted(selected_systems, key=lambda item: item["system_id"])

    summary = {
        "schema_version": 1,
        "stage": "stage0b",
        "status": "passed",
        "stage1_materialization_eligible": True,
        "task_coverage": "96/96",
        "source_configuration_coverage": "48/48",
        "cuda_contract_coverage": "48/48",
        "system_coverage": "24/24",
        "data_access": {
            "train": True,
            "train_probe": True,
            "development": False,
            "confirmation": False,
            "ood": False,
        },
        "operational_gates": policy["operational_gates"],
        "selection_policy": policy["selection"],
        "selected_systems": selected_systems,
        "family_rankings": family_rankings,
        "systems": systems,
        "runs": sorted(runs, key=lambda item: item["run_id"]),
        "pairs": pairs,
        "task_file_sha256": sha256(task_path),
        "graph_sha256": sha256(root / "configs/stage0b-graph.json"),
        "frozen_horizons_sha256": sha256(root / "configs/stage0a-frozen-horizons.json"),
        "selection_policy_sha256": sha256(policy_path),
    }
    selection = {
        "schema_version": 1,
        "status": "selected-from-passed-train-only-stage0b",
        "family_caps": FAMILY_CAPS,
        "selected_system_count": len(selected_systems),
        "selected_systems": selected_systems,
        "development_metrics_used": False,
        "confirmation_metrics_used": False,
        "ood_metrics_used": False,
        "stage0b_task_file_sha256": sha256(task_path),
        "stage0b_graph_sha256": sha256(root / "configs/stage0b-graph.json"),
        "frozen_horizons_sha256": sha256(root / "configs/stage0a-frozen-horizons.json"),
        "selection_policy_sha256": sha256(policy_path),
    }
    return summary, selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--selection-output", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_root.resolve()
    summary, selection = analyze(root, args.policy.resolve())
    atomic_json(args.output, summary)
    selection["stage0b_summary_sha256"] = sha256(args.output)
    atomic_json(args.selection_output, selection)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
