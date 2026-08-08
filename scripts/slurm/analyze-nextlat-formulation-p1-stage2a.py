#!/usr/bin/env python3
"""Fail-closed development-only analyzer for NextLat formulation Stage 2A."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
import struct
from collections import Counter
from pathlib import Path

SEEDS = (827, 829)
VARIANTS = {"nextlat-full", "nextlat-zero"}
IDS = ("F20", "F13", "F09", "F11", "F24", "F14")
ERROR = re.compile(
    r"Traceback|SyntaxError|FloatingPointError|non-finite|TimeoutError|CUDA out of memory|out of memory",
    re.IGNORECASE,
)
GPU_COLUMNS = (
    "poll_epoch",
    "pid",
    "gpu_uuid",
    "process_memory_mib",
    "gpu_index",
    "gpu_memory_used_mib",
    "gpu_util_percent",
    "power_watts",
)
HEAD_CONTRACTS = {
    "H0": (53, 15_041_300, 15_041_332),
    "H1": (55, 17_138_452, 17_138_484),
    "H2": (60, 15_435_028, 15_435_060),
    "LEGACY": (55, 15_500_052, 15_500_084),
}
BASE_CONFIG_KEYS = {
    "ENDPOINT",
    "D_MODEL",
    "NUM_BLOCKS",
    "NUM_HEADS",
    "TRAIN_BATCH_SIZE",
    "LEARNING_RATE",
    "BETAS",
    "LATENT_LOSS_WEIGHT",
    "DECODER_KL_WEIGHT",
    "AUXILIARY_REMEDY",
    "AUXILIARY_SCHEDULE",
    "AUXILIARY_GRADIENT_SCALE",
    "OPTIMIZER_VARIANT",
    "LR_SCHEDULE",
    "SCHEDULER_TOTAL_STEPS",
    "OBJECTIVE_ROUTING_METHOD",
    "TARGET_ACTION_GRADIENT_SCALE",
}
FORMULATION_CONFIG_KEYS = {
    "FORMULATION_ID",
    "TRANSITION_HEAD",
    "LATENT_TARGET_LOSS",
    "AUXILIARY_MASK",
    "TIME_PAIRING",
    "DISTILLATION_TEMPERATURE",
}
REQUIRED_COMPONENTS = {
    "step",
    "objective_loss",
    "diffusion_loss",
    "latent_loss",
    "decoder_kl_loss",
    "total_loss",
    "weighted_auxiliary_loss",
    "objective_call",
    "effective_auxiliary_multiplier",
    "effective_latent_weight",
    "effective_kl_weight",
    "auxiliary_gradient_scale",
    "component_sum_error",
    "objective_total_error",
    "normalized_latent_error_mean",
    "decoder_total_variation_mean",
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


def finite(value) -> bool:
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def ieee_float32(value: float) -> float:
    return struct.unpack("!f", struct.pack("!f", float(value)))[0]


def reconstructed_float32_component_error(point: dict) -> float:
    reconstructed = ieee_float32(
        ieee_float32(point["diffusion_loss"])
        + ieee_float32(point["weighted_auxiliary_loss"])
    )
    return abs(ieee_float32(point["total_loss"]) - reconstructed)


def read_jsonl(path: Path) -> list[dict]:
    result = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    if not result:
        raise ValueError(f"empty JSONL: {path}")
    return result


def validate_monitor(root: Path, run_id: str) -> dict:
    csv_path = root / "telemetry/gpu" / f"{run_id}.csv"
    status_path = root / "telemetry/gpu" / f"{run_id}.status.json"
    status = json.loads(status_path.read_text())
    if not (
        status.get("run_id") == run_id
        and status.get("classification") == "gating"
        and status.get("monitor_exit_code") == 0
        and status.get("validation_status") == "passed"
        and status.get("csv_sha256") == sha256(csv_path)
        and tuple(status.get("columns", [])) == GPU_COLUMNS
        and int(status.get("sample_rows", 0)) > 0
    ):
        raise ValueError(f"{run_id}: GPU monitor status failed")
    with csv_path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if (
        not rows
        or tuple(rows[0]) != GPU_COLUMNS
        or len(rows) - 1 != status["sample_rows"]
    ):
        raise ValueError(f"{run_id}: GPU monitor coverage differs")
    for row in rows[1:]:
        if (
            len(row) != len(GPU_COLUMNS)
            or float(row[0]) <= 0
            or int(row[1]) <= 0
            or not all(math.isfinite(float(value)) for value in row[3:] if value)
        ):
            raise ValueError(f"{run_id}: malformed GPU telemetry")
    return {"sample_rows": len(rows) - 1, "csv_sha256": status["csv_sha256"]}


def expected_configuration(task: dict[str, str]) -> dict:
    anchor = task["formulation_id"] == "A0"
    full = task["variant"] == "nextlat-full"
    result = {
        "ENDPOINT": "p1",
        "D_MODEL": 512,
        "NUM_BLOCKS": 4,
        "NUM_HEADS": 8,
        "TRAIN_BATCH_SIZE": 256,
        "LEARNING_RATE": 0.0006,
        "BETAS": [0.9, 0.98],
        "LATENT_LOSS_WEIGHT": 0.0 if anchor or not full else 0.1,
        "DECODER_KL_WEIGHT": float(task["decoder_weight"]) if full else 0.0,
        "AUXILIARY_REMEDY": "R2",
        "AUXILIARY_SCHEDULE": "linear_1_250",
        "AUXILIARY_GRADIENT_SCALE": 1.0,
        "OPTIMIZER_VARIANT": "A1_fused_adamw",
        "LR_SCHEDULE": "constant",
        "SCHEDULER_TOTAL_STEPS": 1_000_000,
        "OBJECTIVE_ROUTING_METHOD": "M0",
        "TARGET_ACTION_GRADIENT_SCALE": 1.0,
    }
    if not anchor:
        result.update(
            {
                "FORMULATION_ID": task["formulation_id"],
                "TRANSITION_HEAD": task["transition_head"],
                "LATENT_TARGET_LOSS": task["latent_loss"],
                "AUXILIARY_MASK": task["auxiliary_mask"],
                "TIME_PAIRING": task["time_pairing"],
                "DISTILLATION_TEMPERATURE": float(task["temperature"]),
            }
        )
    return result


def load_run(root: Path, task: dict[str, str]) -> dict:
    run_id = task["run_id"]
    paths = {
        "status": root / "status/runs" / f"{run_id}.exit-code",
        "log": root / "logs/runs" / f"{run_id}.log",
        "official": root / "results/runs" / f"{run_id}.official.json",
        "telemetry": root / "telemetry/runs" / f"{run_id}.json",
        "components": root / "telemetry/components" / f"{run_id}.jsonl",
        "optimizer": root / "telemetry/optimizer" / f"{run_id}.jsonl",
        "checkpoint": root / "checkpoints" / f"{run_id}.pt",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{run_id}: missing artifacts: {missing}")
    if paths["status"].read_text().strip() != "0":
        raise RuntimeError(f"{run_id}: worker failed")
    signatures = sorted(set(ERROR.findall(paths["log"].read_text(errors="replace"))))
    if signatures:
        raise RuntimeError(f"{run_id}: error signature(s): {signatures}")
    official = json.loads(paths["official"].read_text())
    telemetry = json.loads(paths["telemetry"].read_text())
    components = read_jsonl(paths["components"])
    optimizer = read_jsonl(paths["optimizer"])
    if not all(finite(item) for item in (official, telemetry, components, optimizer)):
        raise FloatingPointError(f"{run_id}: nonfinite artifact")
    if (
        telemetry.get("official_result") != official
        or telemetry.get("run_id") != run_id
        or telemetry.get("variant") != task["variant"]
        or int(telemetry.get("seed")) != int(task["seed"])
    ):
        raise ValueError(f"{run_id}: result identity mismatch")
    for key, path in (
        ("source_sha256", root / task["source"]),
        ("manifest_sha256", root / task["manifest"]),
        ("component_trace_sha256", paths["components"]),
        ("optimizer_trace_sha256", paths["optimizer"]),
        ("checkpoint_sha256", paths["checkpoint"]),
    ):
        if telemetry.get(key) != sha256(path):
            raise ValueError(f"{run_id}: {key} mismatch")
    if telemetry.get("data_access_policy") != {
        "phase": "formulation-stage2a",
        "loaded_splits": ["train", "development_id"],
        "evaluated_splits": ["development_id"],
        "confirmation_loaded": False,
        "ood_loaded": False,
        "confirmation_access_prohibited": True,
        "ood_access_prohibited": True,
    }:
        raise ValueError(f"{run_id}: data-access policy changed")
    if len(official.get("seeds", [])) != 1:
        raise ValueError(f"{run_id}: official seed count changed")
    seed_result = official["seeds"][0]
    if int(seed_result["seed"]) != int(task["seed"]) or set(
        seed_result.get("evaluation", {})
    ) != {"test"}:
        raise ValueError(f"{run_id}: official split/seed changed")
    strict_payload = telemetry.get("posthoc_strict_and_output_health")
    if not isinstance(strict_payload, dict) or set(strict_payload) != {"test"}:
        raise ValueError(f"{run_id}: strict evaluation exposed wrong split")
    strict = strict_payload["test"]
    development = seed_result["evaluation"]["test"]
    if int(strict["example_count"]) != 100 or int(development["example_count"]) != 100:
        raise ValueError(f"{run_id}: development coverage changed")
    steps, seconds = (
        int(seed_result["completed_training_steps"]),
        float(seed_result["training_seconds"]),
    )
    if steps < 100 or not 59.5 <= seconds <= 61.5:
        raise ValueError(f"{run_id}: timed training contract changed")
    tensors, elements, model_state = HEAD_CONTRACTS[task["transition_head"]]
    expected_optimizer_state = 2 * elements + tensors
    if (
        int(seed_result["model_state_elements"]) != model_state
        or int(seed_result["optimizer_state_elements_after_first_step"])
        != expected_optimizer_state
    ):
        raise ValueError(f"{run_id}: model/optimizer state differs")
    configuration = telemetry.get("task_configuration")
    expected_config = expected_configuration(task)
    if (
        not isinstance(configuration, dict)
        or set(configuration)
        != (
            BASE_CONFIG_KEYS
            if task["formulation_id"] == "A0"
            else BASE_CONFIG_KEYS | FORMULATION_CONFIG_KEYS
        )
        or configuration != expected_config
    ):
        raise ValueError(
            f"{run_id}: source configuration differs: {configuration} != {expected_config}"
        )
    groups = telemetry.get("optimizer_parameter_groups")
    names = (
        [name for group in groups for name in group["parameter_names"]]
        if isinstance(groups, list)
        else []
    )
    if (
        len(groups or []) != 1
        or len(names) != tensors
        or len(set(names)) != tensors
        or sum(int(group["parameter_elements"]) for group in groups) != elements
    ):
        raise ValueError(f"{run_id}: exact optimizer inclusion differs")
    component_steps = [int(point["step"]) for point in components]
    optimizer_steps = [int(point["step"]) for point in optimizer]
    if (
        component_steps[0] != 1
        or optimizer_steps[0] != 1
        or any(b <= a for a, b in itertools.pairwise(component_steps))
        or any(b <= a for a, b in itertools.pairwise(optimizer_steps))
    ):
        raise ValueError(f"{run_id}: trace steps invalid")
    configured_latent = float(configuration["LATENT_LOSS_WEIGHT"])
    configured_decoder = float(configuration["DECODER_KL_WEIGHT"])
    for point in components:
        missing_keys = REQUIRED_COMPONENTS - point.keys()
        if missing_keys:
            raise ValueError(
                f"{run_id}: component keys missing: {sorted(missing_keys)}"
            )
        if float(point["objective_total_error"]) > 1e-6:
            raise ValueError(f"{run_id}: objective/total loss identity failed")
        multiplier = min(max(float(point["objective_call"]) / 250, 0.0), 1.0)
        if (
            abs(float(point["effective_auxiliary_multiplier"]) - multiplier) > 1e-9
            or abs(
                float(point["effective_latent_weight"]) - multiplier * configured_latent
            )
            > 2e-6
            or abs(
                float(point["effective_kl_weight"]) - multiplier * configured_decoder
            )
            > 2e-6
        ):
            raise ValueError(f"{run_id}: linear ramp/treatment weighting differs")
        expected_weighted = float(point["effective_latent_weight"]) * float(
            point["latent_loss"]
        ) + float(point["effective_kl_weight"]) * float(point["decoder_kl_loss"])
        if abs(
            float(point["weighted_auxiliary_loss"]) - expected_weighted
        ) > 2e-5 * max(1.0, abs(expected_weighted)):
            raise ValueError(f"{run_id}: exact weighted auxiliary identity differs")
        if task["formulation_id"] != "A0":
            if (
                abs(
                    float(point.get("distillation_temperature", math.nan))
                    - float(task["temperature"])
                )
                > 1e-9
            ):
                raise ValueError(f"{run_id}: temperature telemetry differs")
            horizon = float(point.get("time_horizon_mean", math.nan))
            grid_index = float(point.get("inference_grid_index_mean", math.nan))
            if task["time_pairing"] in {"P0", "P2"} and abs(horizon - 1) > 1e-9:
                raise ValueError(f"{run_id}: horizon telemetry differs")
            if task["time_pairing"] == "P1" and not 1 <= horizon <= 4:
                raise ValueError(f"{run_id}: random horizon telemetry differs")
            if task["time_pairing"] in {"P0", "P1"} and abs(grid_index + 1) > 1e-9:
                raise ValueError(f"{run_id}: off-grid index telemetry differs")
    return {
        "task": task,
        "components": components,
        "completed_steps": steps,
        "training_seconds": seconds,
        "steps_per_second": steps / seconds,
        "final_train_loss": float(seed_result["final_train_loss"]),
        "development": development,
        "strict_development": strict,
        "model_state_elements": model_state,
        "optimizer_state_elements": expected_optimizer_state,
        "optimizer_parameter_names": names,
        "task_configuration": configuration,
        "gpu_monitor": validate_monitor(root, run_id),
        "maximum_reported_component_sum_error": max(
            float(point["component_sum_error"]) for point in components
        ),
        "maximum_float32_component_sum_error": max(
            reconstructed_float32_component_error(point) for point in components
        ),
        "maximum_objective_total_error": max(
            float(point["objective_total_error"]) for point in components
        ),
    }


def paired_record(root: Path, full: dict, zero: dict, tail_count: int) -> dict:
    full_task, zero_task = full["task"], zero["task"]
    pair_id = full_task["pair_id"]
    if (
        pair_id != zero_task["pair_id"]
        or full_task["formulation_id"] != zero_task["formulation_id"]
        or full_task["seed"] != zero_task["seed"]
    ):
        raise ValueError("unmatched formulation pair")
    if (
        full["model_state_elements"] != zero["model_state_elements"]
        or full["optimizer_state_elements"] != zero["optimizer_state_elements"]
        or full["optimizer_parameter_names"] != zero["optimizer_parameter_names"]
    ):
        raise ValueError(f"{pair_id}: paired state/inclusion differs")
    full_config = full["task_configuration"]
    zero_config = zero["task_configuration"]
    ignored = {"LATENT_LOSS_WEIGHT", "DECODER_KL_WEIGHT"}
    if {k: v for k, v in full_config.items() if k not in ignored} != {
        k: v for k, v in zero_config.items() if k not in ignored
    }:
        raise ValueError(
            f"{pair_id}: configuration differs beyond two treatment coefficients"
        )
    full_lines = (root / full_task["source"]).read_text().splitlines()
    zero_lines = (root / zero_task["source"]).read_text().splitlines()
    source_differences = [
        (left, right)
        for left, right in zip(zero_lines, full_lines, strict=True)
        if left != right
    ]
    expected_difference_count = 2
    if len(source_differences) != expected_difference_count or any(
        not left.startswith(("LATENT_LOSS_WEIGHT =", "DECODER_KL_WEIGHT ="))
        for left, _ in source_differences
    ):
        raise ValueError(
            f"{pair_id}: standalone sources differ beyond treatment: {source_differences}"
        )
    full_first, zero_first = full["components"][0], zero["components"][0]
    if full_first.get("stochastic_fingerprints") != zero_first.get(
        "stochastic_fingerprints"
    ):
        raise ValueError(f"{pair_id}: common stochastic draws differ")
    unweighted = (
        "diffusion_loss",
        "latent_loss",
        "decoder_kl_loss",
        "normalized_latent_error_mean",
        "decoder_total_variation_mean",
        "target_reset_count",
        "source_reset_count",
        "time_mean",
        "target_time_mean",
    )
    if any(
        key not in full_first
        or key not in zero_first
        or abs(float(full_first[key]) - float(zero_first[key])) > 1e-6
        for key in unweighted
    ):
        raise ValueError(f"{pair_id}: first-step unweighted components differ")
    full_steps = {int(point["step"]): point for point in full["components"]}
    zero_steps = {int(point["step"]): point for point in zero["components"]}
    common = sorted(set(full_steps) & set(zero_steps))
    if len(common) < tail_count:
        raise ValueError(f"{pair_id}: insufficient common tail")
    tail = common[-tail_count:]
    median_ratio = lambda key: statistics.median(
        float(full_steps[step][key]) / max(float(zero_steps[step][key]), 1e-20)
        for step in tail
    )
    full_dev, zero_dev = full["strict_development"], zero["strict_development"]
    return {
        "pair_id": pair_id,
        "formulation_id": full_task["formulation_id"],
        "formulation_slug": full_task["formulation_slug"],
        "task_stage1_rank": int(full_task["stage1_rank"]),
        "prespecified_eligible": True,
        "seed": int(full_task["seed"]),
        "transition_head": full_task["transition_head"],
        "latent_loss": full_task["latent_loss"],
        "auxiliary_mask": full_task["auxiliary_mask"],
        "time_pairing": full_task["time_pairing"],
        "temperature": int(full_task["temperature"]),
        "decoder_weight": float(full_task["decoder_weight"]),
        "tail_common_steps": tail,
        "tail_loss_specific_auxiliary_ratio": median_ratio("latent_loss"),
        "tail_decoder_total_variation_ratio": median_ratio(
            "decoder_total_variation_mean"
        ),
        "tail_diffusion_ratio": median_ratio("diffusion_loss"),
        "throughput_ratio": full["steps_per_second"] / zero["steps_per_second"],
        "completed_steps_ratio": full["completed_steps"] / zero["completed_steps"],
        "final_train_loss_ratio": full["final_train_loss"]
        / max(zero["final_train_loss"], 1e-20),
        "full_final_train_loss": full["final_train_loss"],
        "zero_final_train_loss": zero["final_train_loss"],
        "full_steps_per_second": full["steps_per_second"],
        "zero_steps_per_second": zero["steps_per_second"],
        "full_maximum_reported_component_sum_error": full[
            "maximum_reported_component_sum_error"
        ],
        "zero_maximum_reported_component_sum_error": zero[
            "maximum_reported_component_sum_error"
        ],
        "full_maximum_float32_component_sum_error": full[
            "maximum_float32_component_sum_error"
        ],
        "zero_maximum_float32_component_sum_error": zero[
            "maximum_float32_component_sum_error"
        ],
        "full_maximum_objective_total_error": full["maximum_objective_total_error"],
        "zero_maximum_objective_total_error": zero["maximum_objective_total_error"],
        "development_full_loss": float(full_dev["loss"]),
        "development_zero_loss": float(zero_dev["loss"]),
        "development_loss_delta": float(full_dev["loss"]) - float(zero_dev["loss"]),
        "development_full_correct": int(full_dev["public_correct_examples"]),
        "development_zero_correct": int(zero_dev["public_correct_examples"]),
        "development_correct_delta": int(full_dev["public_correct_examples"])
        - int(zero_dev["public_correct_examples"]),
        "syntax_valid_rate_delta": float(full_dev["syntax_valid_rate"])
        - float(zero_dev["syntax_valid_rate"]),
        "length_match_rate_delta": float(full_dev["length_match_rate"])
        - float(zero_dev["length_match_rate"]),
        "full_support_invalid_count": int(full_dev["support_invalid_count"]),
        "zero_support_invalid_count": int(zero_dev["support_invalid_count"]),
        "pair_contract_attestation": {
            "matched_standalone_sources": True,
            "common_stochastic_draws": True,
            "first_step_unweighted_components_at_1e-6": True,
            "optimizer_model_state_and_inclusion_match": True,
            "configuration_differs_only_two_auxiliary_coefficients": True,
        },
    }


def analyze(root: Path) -> dict:
    task_path = root / "configs/stage2a-tasks.tsv"
    with task_path.open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    expected = Counter(
        {
            (formulation_id, seed, variant): 1
            for formulation_id in IDS
            for seed in SEEDS
            for variant in VARIANTS
        }
    )
    if (
        len(tasks) != 24
        or len({task["run_id"] for task in tasks}) != 24
        or len({task["source"] for task in tasks}) != 12
        or Counter(
            (task["formulation_id"], int(task["seed"]), task["variant"])
            for task in tasks
        )
        != expected
    ):
        raise ValueError("exact 24-run/12-source Stage-2A coverage differs")
    partition_path = root / "configs/development-partition-attestation.json"
    partition = json.loads(partition_path.read_text())
    if not (
        partition.get("status") == "frozen-reused-stage2a"
        and partition.get("outcomes_consulted_for_partition") is False
        and partition.get("train_examples") == 600
        and partition.get("development_examples") == 100
        and partition.get("runtime_data_root_files")
        == ["dataset_config.json", "test.jsonl", "train.jsonl"]
        and partition.get("confirmation_files_present") == 0
        and partition.get("ood_files_present") == 0
    ):
        raise ValueError("development-only partition attestation differs")
    spec = json.loads((root / "configs/prespecification.json").read_text())
    graph = json.loads((root / "configs/stage2a-graph.json").read_text())
    if (
        graph.get("task_file_sha256") != sha256(task_path)
        or graph.get("development_partition_attestation_sha256")
        != sha256(partition_path)
        or graph.get("muon_sensitivity_materialized") is not False
        or graph.get("confirmation_files_materialized") != 0
        or graph.get("ood_files_materialized") != 0
    ):
        raise ValueError("frozen Stage-2A graph/isolation hashes differ")
    for formulation_id, variants in graph.get("source_attestation", {}).items():
        if formulation_id not in IDS:
            raise ValueError("source attestation includes an unselected formulation")
        for variant in VARIANTS:
            record = variants[variant]
            if record["copied_sha256"] != sha256(root / record["copied_relative_path"]):
                raise ValueError(
                    f"{formulation_id}/{variant}: copied source attestation changed"
                )
    records = {task["run_id"]: load_run(root, task) for task in tasks}
    grouped = {}
    for record in records.values():
        task = record["task"]
        grouped.setdefault((task["formulation_id"], int(task["seed"])), {})[
            task["variant"]
        ] = record
    if len(grouped) != 12 or any(set(pair) != VARIANTS for pair in grouped.values()):
        raise ValueError("exact 12 matched pairs differ")
    gates = spec["gates"]
    pairs = [
        paired_record(
            root,
            pair["nextlat-full"],
            pair["nextlat-zero"],
            int(gates["tail_trace_points"]),
        )
        for _, pair in sorted(grouped.items())
    ]
    decisions = []
    for formulation_id in IDS:
        seed_pairs = sorted(
            (pair for pair in pairs if pair["formulation_id"] == formulation_id),
            key=lambda pair: pair["seed"],
        )
        if [pair["seed"] for pair in seed_pairs] != list(SEEDS):
            raise ValueError(f"{formulation_id}: fresh two-seed coverage differs")
        aggregate_exact = sum(pair["development_correct_delta"] for pair in seed_pairs)

        def mean(key: str, records=seed_pairs) -> float:
            return statistics.mean(float(pair[key]) for pair in records)

        per_seed_gates = {}
        for pair in seed_pairs:
            per_seed_gates[str(pair["seed"])] = {
                "positive_development_exact": pair["development_correct_delta"]
                > int(gates["development_correct_delta_each_seed_min_exclusive"]),
                "loss_specific_auxiliary_improvement": pair[
                    "tail_loss_specific_auxiliary_ratio"
                ]
                <= float(gates["loss_specific_auxiliary_ratio_each_seed_max"]),
                "decoder_total_variation_improvement": pair[
                    "tail_decoder_total_variation_ratio"
                ]
                <= float(gates["decoder_total_variation_ratio_each_seed_max"]),
                "diffusion_nonworse": pair["tail_diffusion_ratio"]
                <= float(gates["diffusion_ratio_each_seed_max"]),
                "training_fit_nonworse": pair["final_train_loss_ratio"]
                <= float(gates["final_train_loss_ratio_each_seed_max"]),
                "throughput": pair["throughput_ratio"]
                >= float(gates["throughput_ratio_each_seed_min"]),
                "completed_steps": pair["completed_steps_ratio"]
                >= float(gates["completed_steps_ratio_each_seed_min"]),
                "syntax_health": pair["syntax_valid_rate_delta"]
                >= float(gates["syntax_valid_rate_delta_each_seed_min"]),
                "length_health": pair["length_match_rate_delta"]
                >= float(gates["length_match_rate_delta_each_seed_min"]),
                "finite_support": pair["full_support_invalid_count"]
                <= int(gates["support_invalid_count_max"])
                and pair["zero_support_invalid_count"]
                <= int(gates["support_invalid_count_max"]),
                "component_reconstruction": max(
                    pair["full_maximum_float32_component_sum_error"],
                    pair["zero_maximum_float32_component_sum_error"],
                )
                <= float(gates["component_sum_max_absolute_error"]),
                "exact_pair_source_draw_state_contracts": all(
                    pair["pair_contract_attestation"].values()
                ),
            }
        aggregate_gates = {
            "positive_aggregate_development_exact": aggregate_exact
            > int(gates["aggregate_development_correct_delta_min_exclusive"]),
            "positive_development_exact_on_both_seeds": all(
                pair["development_correct_delta"]
                > int(gates["development_correct_delta_each_seed_min_exclusive"])
                for pair in seed_pairs
            ),
            "nonworse_mean_development_id_loss": mean("development_loss_delta")
            <= float(gates["mean_development_loss_delta_max"]),
        }
        all_gates = all(aggregate_gates.values()) and all(
            all(values.values()) for values in per_seed_gates.values()
        )
        factors = {
            key: seed_pairs[0][key]
            for key in (
                "transition_head",
                "latent_loss",
                "auxiliary_mask",
                "time_pairing",
                "temperature",
                "decoder_weight",
            )
        }
        metrics = {
            "aggregate_development_correct_delta": aggregate_exact,
            "mean_development_loss_delta": mean("development_loss_delta"),
            "mean_loss_specific_auxiliary_ratio": mean(
                "tail_loss_specific_auxiliary_ratio"
            ),
            "mean_decoder_total_variation_ratio": mean(
                "tail_decoder_total_variation_ratio"
            ),
            "mean_diffusion_ratio": mean("tail_diffusion_ratio"),
            "mean_final_train_loss_ratio": mean("final_train_loss_ratio"),
            "mean_throughput_ratio": mean("throughput_ratio"),
            "per_seed": {str(pair["seed"]): pair for pair in seed_pairs},
        }
        decisions.append(
            {
                "formulation_id": formulation_id,
                "stage1_rank": int(seed_pairs[0]["task_stage1_rank"]),
                "factors": factors,
                "passed_all_gates": all_gates,
                "eligible": all_gates,
                "advanced": False,
                "selection_rank": None,
                "aggregate_gates": aggregate_gates,
                "per_seed_gates": per_seed_gates,
                "metrics": metrics,
            }
        )
    eligible = [item for item in decisions if item["eligible"]]
    eligible.sort(
        key=lambda item: (
            -item["metrics"]["aggregate_development_correct_delta"],
            item["metrics"]["mean_development_loss_delta"],
            item["metrics"]["mean_loss_specific_auxiliary_ratio"],
            item["metrics"]["mean_decoder_total_variation_ratio"],
            item["metrics"]["mean_diffusion_ratio"],
            -item["metrics"]["mean_throughput_ratio"],
            item["stage1_rank"],
            item["formulation_id"],
        )
    )
    advanced = []
    for item in eligible[: int(spec["selection"]["maximum_advanced_formulations"])]:
        item["advanced"] = True
        item["selection_rank"] = len(advanced) + 1
        advanced.append(
            {
                "selection_rank": item["selection_rank"],
                "formulation_id": item["formulation_id"],
                "stage1_rank": item["stage1_rank"],
                "factors": item["factors"],
                "metrics": {
                    key: value
                    for key, value in item["metrics"].items()
                    if key != "per_seed"
                },
            }
        )
    if len(advanced) > 2:
        raise ValueError("at-most-two Stage-2A selection contract failed")
    decisions.sort(key=lambda item: item["stage1_rank"])
    return {
        "schema_version": 1,
        "stage": "formulation-stage2a",
        "status": "completed",
        "selection_status": "advance" if advanced else "stop",
        "task_coverage": "24/24",
        "pair_coverage": "12/12",
        "source_coverage": "12/12",
        "fresh_seeds": list(SEEDS),
        "formulation_decisions": decisions,
        "eligible_formulation_count": len(eligible),
        "advanced": advanced,
        "advanced_count": len(advanced),
        "maximum_advanced_formulations": 2,
        "prespecified_gates": gates,
        "prespecified_selection": spec["selection"],
        "development_partition_attestation_sha256": sha256(partition_path),
        "tasks_sha256": sha256(task_path),
        "official_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
        "optimizer": "A1 fused AdamW lr=6e-4",
        "evaluation_partition": "frozen 100-example development ID only",
        "muon_sensitivity_materialization_eligible": bool(advanced),
        "muon_sensitivity_materialized": False,
        "muon_sensitivity_job_launched": False,
        "confirmation_files_materialized": 0,
        "confirmation_examples_accessed": 0,
        "confirmation_job_launched": False,
        "ood_files_materialized": 0,
        "ood_examples_accessed": 0,
        "hosted_submission_created": False,
        "hosted_job_launched": False,
        "selection_rule": "Pass every strict aggregate and per-seed gate; rank and advance at most two AdamW formulations.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    root = Path(parser.parse_args().run_root).resolve()
    result = analyze(root)
    atomic_json(root / "analysis/formulation-stage2a-selection.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
