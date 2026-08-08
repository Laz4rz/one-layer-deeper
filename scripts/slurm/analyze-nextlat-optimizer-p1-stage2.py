#!/usr/bin/env python3
"""Fail-closed confirmation-ID-only paired analysis for optimizer Stage 2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

CONFIG_IDS = ("L1",)
SEEDS = (619, 631, 641, 643)
VARIANTS = {"nextlat-full", "nextlat-zero"}
ERROR = re.compile(
    r"Traceback|SyntaxError|FloatingPointError|non-finite|TimeoutError|CUDA out of memory|out of memory",
    re.IGNORECASE,
)
EXPECTED_STATE = {
    "fused_adamw": 31_000_159,
    "muon": 15_550_020,
    "lion": 15_500_052,
    "radam": 31_000_159,
}
REQUIRED_COMPONENTS = {
    "step",
    "objective_loss",
    "diffusion_loss",
    "latent_loss",
    "decoder_kl_loss",
    "total_loss",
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
TASK_CONFIGURATION_KEYS = {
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
    "OPTIMIZER_KIND",
    "OPTIMIZER_BETAS",
    "MUON_NS_STEPS",
}
GPU_MONITOR_COLUMNS = (
    "poll_epoch",
    "pid",
    "gpu_uuid",
    "process_memory_mib",
    "gpu_index",
    "gpu_memory_used_mib",
    "gpu_util_percent",
    "power_watts",
)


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


def read_jsonl(path: Path) -> list[dict]:
    values = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    if not values:
        raise ValueError(f"empty JSONL: {path}")
    return values


def read_tasks(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def validate_gpu_monitor(root: Path, run_id: str) -> dict:
    csv_path = root / "telemetry/gpu" / f"{run_id}.csv"
    status_path = root / "telemetry/gpu" / f"{run_id}.status.json"
    status = json.loads(status_path.read_text())
    if not (
        status.get("run_id") == run_id
        and status.get("classification") == "gating"
        and status.get("monitor_exit_code") == 0
        and status.get("validation_status") == "passed"
        and status.get("csv_sha256") == sha256(csv_path)
        and status.get("columns") == list(GPU_MONITOR_COLUMNS)
        and int(status.get("sample_rows", 0)) > 0
    ):
        raise ValueError(f"{run_id}: GPU monitor gate failed")
    with csv_path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if (
        not rows
        or tuple(rows[0]) != GPU_MONITOR_COLUMNS
        or len(rows) - 1 != status["sample_rows"]
    ):
        raise ValueError(f"{run_id}: GPU monitor coverage differs")
    for row in rows[1:]:
        if len(row) != len(GPU_MONITOR_COLUMNS):
            raise ValueError(f"{run_id}: malformed GPU monitor row")
        numeric = [float(value) for value in row[3:] if value]
        if (
            float(row[0]) <= 0
            or int(row[1]) <= 0
            or not all(math.isfinite(value) for value in numeric)
        ):
            raise ValueError(f"{run_id}: invalid GPU monitor values")
    return {"sample_rows": len(rows) - 1, "csv_sha256": status["csv_sha256"]}


def expected_configuration(task: dict[str, str], variant: str) -> dict:
    return {
        "ENDPOINT": "p1",
        "D_MODEL": 512,
        "NUM_BLOCKS": 4,
        "NUM_HEADS": 8,
        "TRAIN_BATCH_SIZE": 256,
        "LEARNING_RATE": float(task["learning_rate"]),
        "BETAS": [float(task["beta1"]), float(task["beta2"])],
        "LATENT_LOSS_WEIGHT": 0.0,
        "DECODER_KL_WEIGHT": 0.1 if variant == "nextlat-full" else 0.0,
        "AUXILIARY_REMEDY": "R2",
        "AUXILIARY_SCHEDULE": "linear_1_250",
        "AUXILIARY_GRADIENT_SCALE": 1.0,
        "OPTIMIZER_VARIANT": task["config_id"],
        "LR_SCHEDULE": "constant",
        "SCHEDULER_TOTAL_STEPS": 1_000_000,
        "OPTIMIZER_KIND": task["optimizer_kind"],
        "OPTIMIZER_BETAS": [float(task["beta1"]), float(task["beta2"])],
        "MUON_NS_STEPS": int(task["ns_steps"]),
    }


def validate_optimizer_groups(
    telemetry: dict, task: dict[str, str], run_id: str
) -> dict:
    groups = telemetry.get("optimizer_parameter_groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"{run_id}: optimizer groups missing")
    names = [name for group in groups for name in group.get("parameter_names", [])]
    if len(names) != 55 or len(set(names)) != 55:
        raise ValueError(f"{run_id}: optimizer parameter tensor coverage differs")
    if sum(int(group["parameter_elements"]) for group in groups) != 15_500_052:
        raise ValueError(f"{run_id}: optimizer parameter element coverage differs")
    if task["optimizer_kind"] == "muon":
        counts = [
            (int(group["parameter_count"]), int(group["parameter_elements"]))
            for group in groups
        ]
        if counts != [(27, 15_450_112), (28, 49_940)]:
            raise ValueError(f"{run_id}: Muon/fallback grouping differs")
    elif len(groups) != 1 or int(groups[0]["parameter_count"]) != 55:
        raise ValueError(f"{run_id}: single-group optimizer coverage differs")
    if any(
        abs(float(group["initial_lr"]) - float(task["learning_rate"])) > 1e-12
        for group in groups
    ):
        raise ValueError(f"{run_id}: optimizer group LR differs")
    return {
        "groups": len(groups),
        "parameter_tensors": len(names),
        "parameter_elements": sum(int(group["parameter_elements"]) for group in groups),
        "parameter_names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
    }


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
        raise RuntimeError(f"{run_id}: error signatures in log: {signatures}")
    official = json.loads(paths["official"].read_text())
    telemetry = json.loads(paths["telemetry"].read_text())
    components = read_jsonl(paths["components"])
    optimizer = read_jsonl(paths["optimizer"])
    if telemetry.get("official_result") != official:
        raise ValueError(f"{run_id}: telemetry/official result mismatch")
    if (
        not finite(official)
        or not finite(telemetry)
        or not finite(components)
        or not finite(optimizer)
    ):
        raise FloatingPointError(f"{run_id}: non-finite output")
    if (
        telemetry.get("run_id") != run_id
        or telemetry.get("variant") != task["variant"]
        or int(telemetry.get("seed")) != int(task["seed"])
    ):
        raise ValueError(f"{run_id}: telemetry identity mismatch")
    for key, path in (
        ("source_sha256", root / task["source"]),
        ("manifest_sha256", root / task["manifest"]),
        ("component_trace_sha256", paths["components"]),
        ("optimizer_trace_sha256", paths["optimizer"]),
        ("checkpoint_sha256", paths["checkpoint"]),
    ):
        if telemetry.get(key) != sha256(path):
            raise ValueError(f"{run_id}: {key} mismatch")
    policy = telemetry.get("data_access_policy")
    if policy != {
        "phase": "paired-stage2-confirmation",
        "loaded_splits": ["train", "confirmation_id"],
        "evaluated_splits": ["train", "confirmation_id"],
        "development_loaded": False,
        "confirmation_loaded": True,
        "ood_loaded": False,
        "development_access_prohibited": True,
        "ood_access_prohibited": True,
    }:
        raise ValueError(f"{run_id}: development/OOD access policy differs")
    if len(official.get("seeds", [])) != 1:
        raise ValueError(f"{run_id}: official seed coverage differs")
    seed_result = official["seeds"][0]
    if int(seed_result["seed"]) != int(task["seed"]):
        raise ValueError(f"{run_id}: official seed differs")
    if set(seed_result.get("evaluation", {})) != {"test"}:
        raise ValueError(f"{run_id}: non-development evaluation split present")
    confirmation = seed_result["evaluation"]["test"]
    if int(confirmation["example_count"]) != 50:
        raise ValueError(f"{run_id}: confirmation partition coverage differs")
    strict_payload = telemetry.get("posthoc_strict_and_output_health")
    if not isinstance(strict_payload, dict) or set(strict_payload) != {"train", "test"}:
        raise ValueError(f"{run_id}: posthoc evaluation is not train/confirmation-only")
    strict_train = strict_payload["train"]
    strict_confirmation = strict_payload["test"]
    if int(strict_train["example_count"]) != 600:
        raise ValueError(f"{run_id}: strict train coverage differs")
    if int(strict_confirmation["example_count"]) != 50:
        raise ValueError(f"{run_id}: strict confirmation coverage differs")
    steps = int(seed_result["completed_training_steps"])
    seconds = float(seed_result["training_seconds"])
    if steps < 100 or not 59.5 <= seconds <= 61.5:
        raise ValueError(f"{run_id}: official 60-second training contract differs")
    expected_state = EXPECTED_STATE[task["optimizer_kind"]]
    if int(seed_result["optimizer_state_elements_after_first_step"]) != expected_state:
        raise ValueError(f"{run_id}: optimizer state contract differs")
    configuration = telemetry.get("task_configuration")
    if (
        not isinstance(configuration, dict)
        or set(configuration) != TASK_CONFIGURATION_KEYS
    ):
        raise ValueError(f"{run_id}: task configuration keys differ")
    if configuration != expected_configuration(task, task["variant"]):
        raise ValueError(f"{run_id}: task configuration differs")
    group_contract = validate_optimizer_groups(telemetry, task, run_id)
    component_steps = [int(point["step"]) for point in components]
    optimizer_steps = [int(point["step"]) for point in optimizer]
    if component_steps[0] != 1 or optimizer_steps[0] != 1:
        raise ValueError(f"{run_id}: traces do not begin at one")
    if any(right <= left for left, right in itertools.pairwise(component_steps)) or any(
        right <= left for left, right in itertools.pairwise(optimizer_steps)
    ):
        raise ValueError(f"{run_id}: trace steps are non-increasing")
    for point in components:
        missing_keys = REQUIRED_COMPONENTS - point.keys()
        if missing_keys:
            raise ValueError(
                f"{run_id}: component trace missing {sorted(missing_keys)}"
            )
        if point["component_sum_error"] > 1e-6 or point["objective_total_error"] > 1e-6:
            raise ValueError(f"{run_id}: component reconstruction gate failed")
        call = float(point["objective_call"])
        expected_multiplier = min(max(call / 250.0, 0.0), 1.0)
        expected_kl = (
            0.1 if task["variant"] == "nextlat-full" else 0.0
        ) * expected_multiplier
        if (
            abs(float(point["effective_auxiliary_multiplier"]) - expected_multiplier)
            > 1e-9
        ):
            raise ValueError(f"{run_id}: selected 250-step ramp differs")
        if (
            abs(float(point["effective_latent_weight"])) > 1e-12
            or abs(float(point["effective_kl_weight"]) - expected_kl) > 1e-9
        ):
            raise ValueError(f"{run_id}: exact KL-only effective weight differs")
    monitor = validate_gpu_monitor(root, run_id)
    return {
        "task": task,
        "components": components,
        "optimizer": optimizer,
        "completed_steps": steps,
        "training_seconds": seconds,
        "steps_per_second": steps / seconds,
        "confirmation": confirmation,
        "strict_confirmation": strict_confirmation,
        "strict_train": strict_train,
        "final_train_loss": float(seed_result["final_train_loss"]),
        "model_state_elements": int(seed_result["model_state_elements"]),
        "optimizer_state_elements": expected_state,
        "optimizer_contract": group_contract,
        "task_configuration": configuration,
        "gpu_monitor": monitor,
    }


def paired_record(full: dict, zero: dict, tail_count: int) -> dict:
    full_task, zero_task = full["task"], zero["task"]
    pair_id = full_task["pair_id"]
    if (
        full_task["pair_id"] != zero_task["pair_id"]
        or full_task["config_id"] != zero_task["config_id"]
        or full_task["seed"] != zero_task["seed"]
    ):
        raise ValueError("attempted to compare unmatched runs")
    if (
        full["model_state_elements"] != zero["model_state_elements"]
        or full["optimizer_state_elements"] != zero["optimizer_state_elements"]
    ):
        raise ValueError(f"{pair_id}: paired state contracts differ")
    if full["optimizer_contract"] != zero["optimizer_contract"]:
        raise ValueError(f"{pair_id}: paired optimizer groups differ")
    treatment_keys = {"DECODER_KL_WEIGHT"}
    if {
        key: value
        for key, value in full["task_configuration"].items()
        if key not in treatment_keys
    } != {
        key: value
        for key, value in zero["task_configuration"].items()
        if key not in treatment_keys
    }:
        raise ValueError(f"{pair_id}: paired source configuration differs beyond KL")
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
    if any(key not in full_first or key not in zero_first for key in unweighted):
        raise ValueError(f"{pair_id}: first-step unweighted components missing")
    if any(
        abs(float(full_first[key]) - float(zero_first[key])) > 1e-6
        for key in unweighted
    ):
        raise ValueError(f"{pair_id}: first-step unweighted components differ")
    full_by_step = {int(point["step"]): point for point in full["components"]}
    zero_by_step = {int(point["step"]): point for point in zero["components"]}
    common = sorted(set(full_by_step) & set(zero_by_step))
    if len(common) < tail_count:
        raise ValueError(f"{pair_id}: insufficient common tail component points")
    tail = common[-tail_count:]
    median = lambda values: statistics.median(float(value) for value in values)
    diffusion_ratio = median(
        full_by_step[step]["diffusion_loss"]
        / max(zero_by_step[step]["diffusion_loss"], 1e-20)
        for step in tail
    )
    full_tv = median(
        full_by_step[step]["decoder_total_variation_mean"] for step in tail
    )
    zero_tv = median(
        zero_by_step[step]["decoder_total_variation_mean"] for step in tail
    )
    full_confirmation = full["strict_confirmation"]
    zero_confirmation = zero["strict_confirmation"]
    full_train, zero_train = full["strict_train"], zero["strict_train"]
    return {
        "pair_id": pair_id,
        "config_id": full_task["config_id"],
        "family": full_task["family"],
        "optimizer_kind": full_task["optimizer_kind"],
        "seed": int(full_task["seed"]),
        "tail_common_steps": tail,
        "tail_full_decoder_total_variation": full_tv,
        "tail_zero_decoder_total_variation": zero_tv,
        "tail_kl_target_ratio": full_tv / max(zero_tv, 1e-20),
        "tail_diffusion_ratio": diffusion_ratio,
        "throughput_ratio": full["steps_per_second"] / zero["steps_per_second"],
        "completed_steps_ratio": full["completed_steps"] / zero["completed_steps"],
        "full_steps_per_second": full["steps_per_second"],
        "zero_steps_per_second": zero["steps_per_second"],
        "confirmation_full_loss": float(full_confirmation["loss"]),
        "confirmation_zero_loss": float(zero_confirmation["loss"]),
        "confirmation_loss_delta": float(full_confirmation["loss"])
        - float(zero_confirmation["loss"]),
        "confirmation_full_correct": int(full_confirmation["public_correct_examples"]),
        "confirmation_zero_correct": int(zero_confirmation["public_correct_examples"]),
        "confirmation_correct_delta": int(full_confirmation["public_correct_examples"])
        - int(zero_confirmation["public_correct_examples"]),
        "train_full_loss": float(full_train["loss"]),
        "train_zero_loss": float(zero_train["loss"]),
        "train_full_correct": int(full_train["public_correct_examples"]),
        "train_zero_correct": int(zero_train["public_correct_examples"]),
        "final_train_loss_ratio": full["final_train_loss"]
        / max(zero["final_train_loss"], 1e-20),
        "syntax_valid_rate_delta": float(full_confirmation["syntax_valid_rate"])
        - float(zero_confirmation["syntax_valid_rate"]),
        "length_match_rate_delta": float(full_confirmation["length_match_rate"])
        - float(zero_confirmation["length_match_rate"]),
        "full_support_invalid_count": int(full_confirmation["support_invalid_count"]),
        "zero_support_invalid_count": int(zero_confirmation["support_invalid_count"]),
        "state_elements": full["optimizer_state_elements"],
        "pair_contract_attestation": {
            "common_stochastic_draws": True,
            "first_step_unweighted_components_at_1e-6": True,
            "optimizer_and_model_state_match": True,
            "task_configuration_differs_only_decoder_kl_weight": True,
        },
    }


def analyze(root: Path) -> dict:
    task_path = root / "configs/stage2-tasks.tsv"
    tasks = read_tasks(task_path)
    if len(tasks) != 8 or len({task["run_id"] for task in tasks}) != 8:
        raise ValueError("Stage 2 requires exact 8/8 unique tasks")
    if Counter(task["config_id"] for task in tasks) != Counter({"L1": 8}):
        raise ValueError("Stage-2 sole L1 coverage changed")
    if Counter(int(task["seed"]) for task in tasks) != Counter(
        {seed: 2 for seed in SEEDS}
    ):
        raise ValueError("Stage-2 fresh-seed coverage changed")
    if Counter((int(task["seed"]), task["variant"]) for task in tasks) != Counter(
        {(seed, variant): 1 for seed in SEEDS for variant in VARIANTS}
    ):
        raise ValueError("Stage-2 exact paired coverage changed")

    partition_path = root / "configs/confirmation-partition-attestation.json"
    partition = json.loads(partition_path.read_text())
    if not (
        partition.get("status") == "frozen-confirmation-runtime"
        and partition.get("predecessor_partition_attestation_sha256")
        == "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7"
        and partition.get("predecessor_confirmation_jsonl_sha256")
        == "89649df26784a6573e3992707d7eab1f9f1f2ec249e6f6ece19681fe34fba609"
        and partition.get("predecessor_confirmation_ids_sha256")
        == "80f3c1509bef3e227c9a6b94126d6dd5a7b7599886170f51b4cb9f96eab81f16"
        and partition.get("confirmation_examples") == 50
        and partition.get("confirmation_per_time_steps") == {"1": 16, "2": 17, "3": 17}
        and partition.get("runtime_data_root_files")
        == ["dataset_config.json", "test.jsonl", "train.jsonl"]
        and partition.get("development_examples_present") == 0
        and partition.get("ood_examples_present") == 0
        and partition.get("development_access") == "prohibited-not-present"
        and partition.get("ood_access") == "prohibited-not-present"
    ):
        raise ValueError("frozen confirmation-only partition attestation differs")
    runtime_root = Path(partition["runtime_data_root"])
    if sorted(path.name for path in runtime_root.iterdir()) != [
        "dataset_config.json",
        "test.jsonl",
        "train.jsonl",
    ]:
        raise ValueError("runtime data root exposes development or OOD data")
    if (
        sha256(runtime_root / "test.jsonl")
        != partition["runtime_confirmation_jsonl_sha256"]
    ):
        raise ValueError("runtime confirmation hash changed")

    spec = json.loads((root / "configs/prespecification.json").read_text())
    graph_path = root / "configs/stage2-graph.json"
    graph = json.loads(graph_path.read_text())
    if graph.get("task_file_sha256") != sha256(task_path) or graph.get(
        "confirmation_partition_attestation_sha256"
    ) != sha256(partition_path):
        raise ValueError("Stage-2 graph hashes differ")
    if not (
        graph.get("configuration_id") == "L1"
        and graph.get("evaluation_partition")
        == "frozen 50-example confirmation ID only"
        and graph.get("development_reuse") is False
        and graph.get("ood_access") is False
        and graph.get("automatic_conflict_method_launch") is False
        and graph.get("hosted_submission") is False
    ):
        raise ValueError("Stage-2 isolation/successor graph contract differs")
    predecessor = json.loads((root / "inputs/stage1-paired-selection.json").read_text())
    if not (
        sha256(root / "inputs/stage1-paired-selection.json")
        == "4b6ff027dd587964c580fb111fef3db5c1903bd7ceef4e2f2b777bbc96f663df"
        and predecessor.get("advanced") == [{"config_id": "L1", "family": "lion"}]
        and predecessor.get("advanced_count") == 1
        and predecessor.get("confirmation_examples_accessed") == 0
        and predecessor.get("ood_examples_accessed") == 0
    ):
        raise ValueError("sole Stage-1 L1 advancement predecessor changed")

    gates = spec["stage2"]["confirmation_gates"]
    records = {task["run_id"]: load_run(root, task) for task in tasks}
    grouped: dict[int, dict[str, dict]] = {}
    for record in records.values():
        task = record["task"]
        grouped.setdefault(int(task["seed"]), {})[task["variant"]] = record
    if set(grouped) != set(SEEDS) or any(
        set(variants) != VARIANTS for variants in grouped.values()
    ):
        raise ValueError("Stage 2 requires exact 4/4 full/zero seed pairs")
    pairs = [
        paired_record(
            grouped[seed]["nextlat-full"],
            grouped[seed]["nextlat-zero"],
            int(gates["tail_trace_points"]),
        )
        for seed in SEEDS
    ]
    if any(pair["config_id"] != "L1" for pair in pairs):
        raise ValueError("non-L1 pair reached Stage-2 confirmation")

    mean_value = lambda key: statistics.fmean(pair[key] for pair in pairs)
    aggregate_confirmation_correct_delta = sum(
        pair["confirmation_correct_delta"] for pair in pairs
    )
    positive_confirmation_seeds = sum(
        pair["confirmation_correct_delta"] > 0 for pair in pairs
    )
    diffusion_nonworse_seeds = sum(
        pair["tail_diffusion_ratio"] <= 1.0 for pair in pairs
    )
    aggregate_train_full_correct = sum(pair["train_full_correct"] for pair in pairs)
    aggregate_train_zero_correct = sum(pair["train_zero_correct"] for pair in pairs)
    gate_results = {
        "exact_four_fresh_seed_pairs": True,
        "component_reconstruction_each_point": True,
        "common_draws_and_pair_contract_each_seed": all(
            all(pair["pair_contract_attestation"].values()) for pair in pairs
        ),
        "aggregate_confirmation_exact_improvement": (
            aggregate_confirmation_correct_delta
            > int(gates["aggregate_confirmation_public_correct_delta_min_exclusive"])
        ),
        "confirmation_exact_positive_on_at_least_three_seeds": (
            positive_confirmation_seeds
            >= int(gates["positive_confirmation_seed_count_min"])
        ),
        "mean_confirmation_token_loss_nonworse": (
            mean_value("confirmation_loss_delta")
            <= float(gates["mean_confirmation_token_loss_delta_max"])
        ),
        "mean_tail_diffusion_nonworse": (
            mean_value("tail_diffusion_ratio")
            <= float(gates["mean_tail_diffusion_ratio_max"])
        ),
        "tail_diffusion_nonworse_on_at_least_three_seeds": (
            diffusion_nonworse_seeds
            >= int(gates["tail_diffusion_nonworse_seed_count_min"])
        ),
        "mean_kl_auxiliary_target_strictly_improves": (
            mean_value("tail_kl_target_ratio")
            < float(gates["mean_kl_target_ratio_max_exclusive"])
        ),
        "aggregate_train_exact_fit_at_least_90pct": (
            aggregate_train_full_correct
            >= float(gates["aggregate_train_public_correct_relative_min"])
            * aggregate_train_zero_correct
        ),
        "mean_final_train_loss_ratio_within_constraint": (
            mean_value("final_train_loss_ratio")
            <= float(gates["mean_final_train_loss_ratio_max"])
        ),
        "throughput_each_seed_within_constraint": all(
            pair["throughput_ratio"]
            >= float(gates["throughput_each_seed_relative_min"])
            for pair in pairs
        ),
        "completed_steps_each_seed_within_constraint": all(
            pair["completed_steps_ratio"]
            >= float(gates["completed_steps_each_seed_relative_min"])
            for pair in pairs
        ),
        "mean_syntax_output_health": (
            mean_value("syntax_valid_rate_delta")
            >= float(gates["mean_syntax_valid_rate_delta_min"])
        ),
        "mean_length_output_health": (
            mean_value("length_match_rate_delta")
            >= float(gates["mean_length_match_rate_delta_min"])
        ),
        "support_output_health_each_run": all(
            pair[side] <= int(gates["support_invalid_count_max"])
            for pair in pairs
            for side in ("full_support_invalid_count", "zero_support_invalid_count")
        ),
    }
    confirmed = all(gate_results.values())
    return {
        "schema_version": 1,
        "stage": 2,
        "status": "completed",
        "confirmation_status": "pass" if confirmed else "fail",
        "branch_decision": (
            "materialize-conflict-method-stage-not-launch"
            if confirmed
            else "stop-optimizer-branch"
        ),
        "configuration_id": "L1",
        "family": "lion",
        "optimizer_kind": "lion",
        "learning_rate": 0.0001,
        "task_coverage": "8/8",
        "pair_coverage": "4/4",
        "confirmation_gates": gate_results,
        "aggregate": {
            "aggregate_confirmation_correct_delta": aggregate_confirmation_correct_delta,
            "positive_confirmation_seed_count": positive_confirmation_seeds,
            "mean_confirmation_loss_delta": mean_value("confirmation_loss_delta"),
            "mean_tail_diffusion_ratio": mean_value("tail_diffusion_ratio"),
            "tail_diffusion_nonworse_seed_count": diffusion_nonworse_seeds,
            "mean_tail_kl_target_ratio": mean_value("tail_kl_target_ratio"),
            "aggregate_train_full_correct": aggregate_train_full_correct,
            "aggregate_train_zero_correct": aggregate_train_zero_correct,
            "mean_final_train_loss_ratio": mean_value("final_train_loss_ratio"),
            "mean_throughput_ratio": mean_value("throughput_ratio"),
            "mean_syntax_valid_rate_delta": mean_value("syntax_valid_rate_delta"),
            "mean_length_match_rate_delta": mean_value("length_match_rate_delta"),
        },
        "seed_pairs": pairs,
        "prespecified_confirmation_gates": gates,
        "confirmation_partition_attestation_sha256": sha256(partition_path),
        "tasks_sha256": sha256(task_path),
        "stage2_graph_sha256": sha256(graph_path),
        "stage1_analysis_sha256": sha256(root / "inputs/stage1-paired-selection.json"),
        "official_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
        "evaluation_partition": "frozen 50-example confirmation ID only",
        "confirmation_examples_accessed_per_run": 50,
        "development_examples_accessed": 0,
        "ood_examples_accessed": 0,
        "conflict_method_stage_materialization_eligible": confirmed,
        "conflict_method_stage_launched": False,
        "hosted_submission_created": False,
        "hosted_submission_launched": False,
        "confirmation_rule": "Pass only if every prespecified exact-improvement, seed replication, token-loss, diffusion, auxiliary-target, train-fit, throughput, completed-step, common-draw, component, and output-health gate passes across seeds 619/631/641/643.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args()
    root = Path(args.run_root).resolve()
    output = analyze(root)
    output_path = root / "analysis/stage2-confirmation.json"
    atomic_json(output_path, output)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
