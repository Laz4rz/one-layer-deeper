#!/usr/bin/env python3
"""Fail-closed four-seed confirmation analysis for the sole advancing cell."""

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

BATCHES = (128,)
SEEDS = (887, 907, 911, 919)
KL_WEIGHTS = (0.1,)
CELL_SPECS = (("U-b128-lr06", "native_muon", "native_muon", 128, 0.0006),)
CONFIG_IDS = ("U-b128-lr06",)
VARIANTS = {"nextlat-full", "nextlat-zero"}
ERROR = re.compile(
    r"Traceback|SyntaxError|FloatingPointError|non-finite|TimeoutError|CUDA out of memory|out of memory",
    re.IGNORECASE,
)
EXPECTED_STATE = {
    "fused_adamw": 31_000_159,
    "ademamix": 46_500_156,
    "schedule_free_adamw": 31_000_104,
    "bounded_soap": 31_000_104,
    "device_safe_adafactor": 82_108,
    "capturable_nadam": 31_000_214,
    "native_muon": 15_550_020,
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
    "OPTIMIZER_BETA3",
    "OPTIMIZER_ALPHA",
    "OPTIMIZER_WARMUP",
    "PRECONDITION_FREQUENCY",
    "MAX_PRECONDITIONER_DIM",
    "ADAFACTOR_BETA2_DECAY",
    "NADAM_MOMENTUM_DECAY",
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
        "TRAIN_BATCH_SIZE": int(task["batch_size"]),
        "LEARNING_RATE": float(task["learning_rate"]),
        "BETAS": [float(task["beta1"]), float(task["beta2"])],
        "LATENT_LOSS_WEIGHT": 0.0,
        "DECODER_KL_WEIGHT": float(task["kl_weight"])
        if variant == "nextlat-full"
        else 0.0,
        "AUXILIARY_REMEDY": "R2",
        "AUXILIARY_SCHEDULE": "linear_1_250",
        "AUXILIARY_GRADIENT_SCALE": 1.0,
        "OPTIMIZER_VARIANT": task["config_id"],
        "LR_SCHEDULE": "constant",
        "SCHEDULER_TOTAL_STEPS": 1_000_000,
        "OPTIMIZER_KIND": task["optimizer_kind"],
        "OPTIMIZER_BETAS": [float(task["beta1"]), float(task["beta2"])],
        "MUON_NS_STEPS": int(task["ns_steps"]),
        "OPTIMIZER_BETA3": float(task["beta3"]),
        "OPTIMIZER_ALPHA": float(task["alpha"]),
        "OPTIMIZER_WARMUP": int(task["optimizer_warmup"]),
        "PRECONDITION_FREQUENCY": int(task["precondition_frequency"]),
        "MAX_PRECONDITIONER_DIM": int(task["max_preconditioner_dim"]),
        "ADAFACTOR_BETA2_DECAY": float(task["beta2_decay"]),
        "NADAM_MOMENTUM_DECAY": float(task["momentum_decay"]),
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
    if task["optimizer_kind"] == "native_muon":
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
    if not all(finite(value) for value in (official, telemetry, components, optimizer)):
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
    if telemetry.get("data_access_policy") != {
        "phase": "batch-optimizer-confirmation",
        "loaded_splits": ["train", "confirmation_id"],
        "evaluated_splits": ["confirmation_id"],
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
        raise ValueError(
            f"{run_id}: non-confirmation official evaluation split present"
        )
    confirmation = seed_result["evaluation"]["test"]
    if int(confirmation["example_count"]) != 50:
        raise ValueError(f"{run_id}: official confirmation coverage differs")
    strict_payload = telemetry.get("posthoc_strict_and_output_health")
    if not isinstance(strict_payload, dict) or set(strict_payload) != {"test"}:
        raise ValueError(f"{run_id}: posthoc evaluation is not confirmation-only")
    strict = strict_payload["test"]
    if int(strict["example_count"]) != 50:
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
        configured = (
            float(task["kl_weight"]) if task["variant"] == "nextlat-full" else 0.0
        )
        if (
            abs(float(point["effective_auxiliary_multiplier"]) - expected_multiplier)
            > 1e-9
        ):
            raise ValueError(f"{run_id}: selected 250-call ramp differs")
        if (
            abs(float(point["effective_latent_weight"])) > 1e-12
            or abs(
                float(point["effective_kl_weight"]) - configured * expected_multiplier
            )
            > 1e-9
        ):
            raise ValueError(f"{run_id}: exact KL-only effective weight differs")
    raw_accounting = telemetry.get("dataloader_cycle_accounting")
    batch_size = int(task["batch_size"])
    expected_batches = {32: 18, 64: 9, 128: 4, 256: 2}[batch_size]
    expected_cycle_examples = expected_batches * batch_size
    if not isinstance(raw_accounting, dict):
        raise TypeError(f"{run_id}: dataloader lifecycle telemetry missing")
    common_accounting_valid = (
        raw_accounting.get("physical_train_examples") == 600
        and raw_accounting.get("train_batch_size") == batch_size
        and raw_accounting.get("drop_last") is True
        and raw_accounting.get("completed_training_steps") == steps
        and raw_accounting.get("processed_examples_including_repeated_cycles")
        == steps * batch_size
        and abs(float(raw_accounting.get("steps_per_second")) - steps / seconds) < 1e-12
        and abs(
            float(raw_accounting.get("examples_per_second"))
            - steps * batch_size / seconds
        )
        < 1e-9
    )
    if not (
        common_accounting_valid
        and raw_accounting.get("batches_per_cycle") == expected_batches == 4
        and raw_accounting.get("examples_per_complete_cycle") == 512
        and raw_accounting.get("discarded_examples_per_complete_cycle") == 88
        and raw_accounting.get("completed_full_cycles") == steps // 4
        and raw_accounting.get("partial_cycle_steps") == steps % 4
        and raw_accounting.get("cycled_more_than_once") is True
        and raw_accounting.get("pre_resize_manifest_batches_per_cycle") == 1
        and raw_accounting.get("official_runner_batch_resize_applied") is True
        and int(seed_result.get("training_batch_size")) == batch_size
    ):
        raise ValueError(f"{run_id}: exact batch-128 lifecycle telemetry differs")
    lifecycle_mode = "direct-lifecycle-aware-telemetry"
    accounting = {
        "physical_train_examples": 600,
        "train_batch_size": batch_size,
        "drop_last": True,
        "batches_per_cycle": expected_batches,
        "examples_per_complete_cycle": expected_cycle_examples,
        "discarded_examples_per_complete_cycle": 600 - expected_cycle_examples,
        "completed_training_steps": steps,
        "completed_full_cycles": steps // expected_batches,
        "partial_cycle_steps": steps % expected_batches,
        "processed_examples_including_repeated_cycles": steps * batch_size,
        "steps_per_second": steps / seconds,
        "examples_per_second": steps * batch_size / seconds,
        "cycled_more_than_once": steps > expected_batches,
        "derivation": "official _with_batch_size lifecycle: floor(600/source TRAIN_BATCH_SIZE), drop_last=true",
        "lifecycle_mode": lifecycle_mode,
    }
    monitor = validate_gpu_monitor(root, run_id)
    return {
        "task": task,
        "components": components,
        "optimizer": optimizer,
        "completed_steps": steps,
        "training_seconds": seconds,
        "steps_per_second": steps / seconds,
        "examples_per_second": steps * batch_size / seconds,
        "processed_examples": steps * batch_size,
        "dataloader_accounting": accounting,
        "pre_resize_dataloader_telemetry": raw_accounting,
        "final_train_loss": float(seed_result["final_train_loss"]),
        "confirmation": confirmation,
        "strict_confirmation": strict,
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
        pair_id != zero_task["pair_id"]
        or full_task["cell_id"] != zero_task["cell_id"]
        or full_task["seed"] != zero_task["seed"]
    ):
        raise ValueError("attempted to compare unmatched runs")
    if (
        full["model_state_elements"] != zero["model_state_elements"]
        or full["optimizer_state_elements"] != zero["optimizer_state_elements"]
        or full["optimizer_contract"] != zero["optimizer_contract"]
    ):
        raise ValueError(f"{pair_id}: paired model/optimizer contract differs")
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
        raise ValueError(f"{pair_id}: source configuration differs beyond KL weight")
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
    full_dev, zero_dev = full["strict_confirmation"], zero["strict_confirmation"]
    return {
        "pair_id": pair_id,
        "cell_id": full_task["cell_id"],
        "config_id": full_task["config_id"],
        "family": full_task["family"],
        "optimizer_kind": full_task["optimizer_kind"],
        "kl_weight": float(full_task["kl_weight"]),
        "batch_size": int(full_task["batch_size"]),
        "learning_rate": float(full_task["learning_rate"]),
        "seed": int(full_task["seed"]),
        "tail_common_steps": tail,
        "tail_full_decoder_total_variation": full_tv,
        "tail_zero_decoder_total_variation": zero_tv,
        "tail_auxiliary_target_ratio": full_tv / max(zero_tv, 1e-20),
        "tail_diffusion_ratio": diffusion_ratio,
        "final_train_loss_ratio": full["final_train_loss"]
        / max(zero["final_train_loss"], 1e-20),
        "full_final_train_loss": full["final_train_loss"],
        "zero_final_train_loss": zero["final_train_loss"],
        "steps_throughput_ratio": full["steps_per_second"] / zero["steps_per_second"],
        "examples_throughput_ratio": full["examples_per_second"]
        / zero["examples_per_second"],
        "throughput_ratio": full["steps_per_second"] / zero["steps_per_second"],
        "full_steps_per_second": full["steps_per_second"],
        "zero_steps_per_second": zero["steps_per_second"],
        "full_examples_per_second": full["examples_per_second"],
        "zero_examples_per_second": zero["examples_per_second"],
        "full_processed_examples": full["processed_examples"],
        "zero_processed_examples": zero["processed_examples"],
        "full_completed_cycles": full["dataloader_accounting"]["completed_full_cycles"],
        "zero_completed_cycles": zero["dataloader_accounting"]["completed_full_cycles"],
        "completed_steps_ratio": full["completed_steps"] / zero["completed_steps"],
        "confirmation_full_loss": float(full_dev["loss"]),
        "confirmation_zero_loss": float(zero_dev["loss"]),
        "confirmation_loss_delta": float(full_dev["loss"]) - float(zero_dev["loss"]),
        "confirmation_full_correct": int(full_dev["public_correct_examples"]),
        "confirmation_zero_correct": int(zero_dev["public_correct_examples"]),
        "confirmation_correct_delta": int(full_dev["public_correct_examples"])
        - int(zero_dev["public_correct_examples"]),
        "syntax_valid_rate_delta": float(full_dev["syntax_valid_rate"])
        - float(zero_dev["syntax_valid_rate"]),
        "length_match_rate_delta": float(full_dev["length_match_rate"])
        - float(zero_dev["length_match_rate"]),
        "full_support_invalid_count": int(full_dev["support_invalid_count"]),
        "zero_support_invalid_count": int(zero_dev["support_invalid_count"]),
        "state_elements": full["optimizer_state_elements"],
        "pair_contract_attestation": {
            "common_stochastic_draws": True,
            "first_step_unweighted_components_at_1e-6": True,
            "optimizer_and_model_state_match": True,
            "task_configuration_differs_only_decoder_kl_weight": True,
        },
    }


def analyze(root: Path) -> dict:
    task_path = root / "configs/batch-optimizer-confirmation-tasks.tsv"
    tasks = read_tasks(task_path)
    if len(tasks) != 8 or len({task["run_id"] for task in tasks}) != 8:
        raise ValueError("confirmation requires exact 8/8 unique tasks")
    expected = Counter(
        {("U-b128-lr06", seed, variant): 1 for seed in SEEDS for variant in VARIANTS}
    )
    observed = Counter(
        (task["config_id"], int(task["seed"]), task["variant"]) for task in tasks
    )
    if observed != expected:
        raise ValueError("exact sole-cell/four-seed/full-zero coverage changed")
    if any(
        task["cell_id"] != "U-b128-lr06"
        or task["family"] != "native_muon"
        or task["optimizer_kind"] != "native_muon"
        or int(task["batch_size"]) != 128
        or float(task["learning_rate"]) != 0.0006
        or float(task["kl_weight"]) != 0.1
        or float(task["weight_decay"]) != 0.03
        or int(task["ns_steps"]) != 3
        for task in tasks
    ):
        raise ValueError("pinned Muon/batch/LR/treatment task contract changed")

    partition_path = root / "configs/confirmation-partition-attestation.json"
    partition = json.loads(partition_path.read_text())
    expected_partition = {
        "predecessor_partition_attestation_sha256": "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7",
        "predecessor_confirmation_jsonl_sha256": "89649df26784a6573e3992707d7eab1f9f1f2ec249e6f6ece19681fe34fba609",
        "predecessor_confirmation_ids_sha256": "80f3c1509bef3e227c9a6b94126d6dd5a7b7599886170f51b4cb9f96eab81f16",
        "runtime_confirmation_jsonl_sha256": "89649df26784a6573e3992707d7eab1f9f1f2ec249e6f6ece19681fe34fba609",
        "runtime_train_jsonl_sha256": "d64fae6d2077b40db4dd962624dfa9575a072e8fa4950470aeeff081b0cd3146",
    }
    if not (
        partition.get("status") == "frozen-confirmation-runtime"
        and all(
            partition.get(key) == value for key, value in expected_partition.items()
        )
        and partition.get("confirmation_examples") == 50
        and partition.get("confirmation_per_time_steps") == {"1": 16, "2": 17, "3": 17}
        and partition.get("train_examples") == 600
        and partition.get("runtime_data_root_files")
        == ["dataset_config.json", "test.jsonl", "train.jsonl"]
        and partition.get("development_examples_present") == 0
        and partition.get("ood_examples_present") == 0
        and partition.get("development_access") == "prohibited-not-present"
        and partition.get("ood_access") == "prohibited-not-present"
        and partition.get("confirmation_outcomes_consulted_during_partitioning")
        is False
    ):
        raise ValueError("frozen confirmation-only partition attestation differs")
    runtime_root = Path(partition["runtime_data_root"])
    if sorted(path.name for path in runtime_root.iterdir()) != [
        "dataset_config.json",
        "test.jsonl",
        "train.jsonl",
    ]:
        raise ValueError("runtime data exposes development, OOD, or an unexpected file")
    if (
        sha256(runtime_root / "test.jsonl")
        != partition["runtime_confirmation_jsonl_sha256"]
        or sha256(runtime_root / "train.jsonl")
        != partition["runtime_train_jsonl_sha256"]
        or sha256(runtime_root / "dataset_config.json")
        != partition["runtime_dataset_config_sha256"]
        or sum(1 for _ in (runtime_root / "test.jsonl").open()) != 50
        or sum(1 for _ in (runtime_root / "train.jsonl").open()) != 600
    ):
        raise ValueError("runtime train/confirmation hashes or coverage changed")

    spec = json.loads((root / "configs/prespecification.json").read_text())
    graph_path = root / "configs/batch-optimizer-confirmation-graph.json"
    graph = json.loads(graph_path.read_text())
    advancement_path = root / "inputs/development-advancement-attestation.json"
    advancement = json.loads(advancement_path.read_text())
    if not (
        graph.get("tasks_sha256") == sha256(task_path)
        and graph.get("partition_attestation_sha256") == sha256(partition_path)
        and graph.get("predecessor_advancement_attestation_sha256")
        == sha256(advancement_path)
        and graph.get("cell_id") == "U-b128-lr06"
        and graph.get("task_count") == 8
        and graph.get("pair_count") == 4
        and graph.get("source_count") == 2
        and graph.get("seeds") == list(SEEDS)
        and graph.get("common_draws") is True
        and graph.get("fixed_250_call_ramp") is True
        and graph.get("evaluation_partition")
        == "frozen 50-example confirmation ID only"
        and graph.get("development_access") is False
        and graph.get("development_metrics_copied") is False
        and graph.get("development_artifacts_copied") is False
        and graph.get("ood_access") is False
        and graph.get("final_replication_materialized") is False
        and graph.get("final_replication_launched") is False
        and graph.get("hosted_submission") is False
        and graph.get("final_replication_prespecification") == spec["final_replication"]
    ):
        raise ValueError(
            "confirmation graph hashes/isolation/successor contract differs"
        )
    if graph.get("source_sha256") != {
        "nextlat-full": "d40f14807b35d823c88a882f83969830aaac3befad8ab345eca117e43040cd13",
        "nextlat-zero": "b9cd88d66af2c3ff566788ec6b4d198ab819d4adf95747ad98b114b158b55753",
    }:
        raise ValueError("exact selected source hashes changed")
    if not (
        advancement.get("status") == "attested-sole-development-advancement"
        and advancement.get("source_selection_sha256")
        == "6fc8054e45c0878bf06f9d293aec8eb0b9ef2b4662952d0289fa275b1c1b19f6"
        and advancement.get("source_lifecycle_resolution_sha256")
        == "4dd2bb71590f6c9ddec562c13357076fb1f04a714d090e36234bdee04722cd2c"
        and advancement.get("advanced_count") == 1
        and advancement.get("advanced_cell", {}).get("cell_id") == "U-b128-lr06"
        and advancement.get("confirmation_examples_accessed_by_predecessor") == 0
        and advancement.get("ood_examples_accessed_by_predecessor") == 0
        and advancement.get("development_metrics_copied") is False
        and advancement.get("development_artifacts_copied") is False
    ):
        raise ValueError("sole advancement attestation changed")

    cpu = json.loads((root / "status/cpu-optimizer-contracts.json").read_text())
    if not (
        cpu.get("status") == "passed"
        and cpu.get("launch_eligible") is True
        and cpu.get("required_configuration_count") == 1
        and cpu.get("required_source_count") == 2
        and cpu.get("passed_source_count") == 2
        and cpu.get("failed_source_count") == 0
    ):
        raise ValueError("CPU source contracts did not pass 2/2")
    cuda_paths = sorted((root / "status/cuda-preflight").glob("*.json"))
    if len(cuda_paths) != 2:
        raise ValueError("CUDA source contract coverage is not 2/2")
    cuda = [json.loads(path.read_text()) for path in cuda_paths]
    if any(
        record.get("status") != "passed"
        or record.get("device") != "cuda"
        or record.get("state_roundtrip") != "passed"
        or record.get("all_state_on_device") is not True
        or record.get("all_state_finite") is not True
        for record in cuda
    ):
        raise ValueError("one or more CUDA source contracts failed")
    source_tasks = {task["source_id"]: task for task in tasks}
    if {record.get("source_sha256") for record in cuda} != {
        sha256(root / task["source"]) for task in source_tasks.values()
    }:
        raise ValueError("CUDA source-contract hashes differ")

    gates = spec["confirmation_gates"]
    records = {task["run_id"]: load_run(root, task) for task in tasks}
    grouped: dict[int, dict[str, dict]] = {}
    for record in records.values():
        task = record["task"]
        grouped.setdefault(int(task["seed"]), {})[task["variant"]] = record
    if len(grouped) != 4 or any(
        set(variants) != VARIANTS for variants in grouped.values()
    ):
        raise ValueError("confirmation requires exact 4/4 full/zero pairs")
    pairs = [
        paired_record(
            variants["nextlat-full"],
            variants["nextlat-zero"],
            int(gates["tail_trace_points"]),
        )
        for _, variants in sorted(grouped.items())
    ]
    if {pair["seed"] for pair in pairs} != set(SEEDS):
        raise ValueError("exact four fresh paired seeds changed")

    mean = lambda key: statistics.fmean(pair[key] for pair in pairs)
    aggregate_correct_delta = sum(pair["confirmation_correct_delta"] for pair in pairs)
    positive_exact_seeds = sum(pair["confirmation_correct_delta"] > 0 for pair in pairs)
    diffusion_nonworse_seeds = sum(
        pair["tail_diffusion_ratio"] <= 1.0 for pair in pairs
    )
    auxiliary_nonworse_seeds = sum(
        pair["tail_auxiliary_target_ratio"] <= 1.0 for pair in pairs
    )
    gate_results = {
        "exact_four_fresh_seed_pairs": True,
        "common_draws_and_first_step_components_each_pair": all(
            pair["pair_contract_attestation"]["common_stochastic_draws"]
            and pair["pair_contract_attestation"][
                "first_step_unweighted_components_at_1e-6"
            ]
            for pair in pairs
        ),
        "component_reconstruction_each_trace_point": True,
        "confirmation_more_aggregate_exact": aggregate_correct_delta
        > int(gates["aggregate_confirmation_exact_correct_delta_min_exclusive"]),
        "confirmation_positive_exact_at_least_three_seeds": positive_exact_seeds
        >= int(gates["positive_confirmation_seed_count_min"]),
        "confirmation_mean_token_loss_nonworse": mean("confirmation_loss_delta")
        <= float(gates["mean_confirmation_token_loss_delta_max"]),
        "tail_diffusion_mean_nonworse": mean("tail_diffusion_ratio")
        <= float(gates["mean_tail_diffusion_ratio_max"]),
        "tail_diffusion_nonworse_at_least_three_seeds": diffusion_nonworse_seeds
        >= int(gates["tail_diffusion_nonworse_seed_count_min"]),
        "auxiliary_improves_on_mean": mean("tail_auxiliary_target_ratio")
        < float(gates["mean_auxiliary_target_ratio_max_exclusive"]),
        "auxiliary_nonworse_at_least_three_seeds": auxiliary_nonworse_seeds
        >= int(gates["auxiliary_nonworse_seed_count_min"]),
        "train_fit_mean_final_loss": mean("final_train_loss_ratio")
        <= float(gates["mean_final_train_loss_ratio_max"]),
        "train_fit_each_seed_final_loss": all(
            pair["final_train_loss_ratio"]
            <= float(gates["final_train_loss_each_seed_ratio_max"])
            for pair in pairs
        ),
        "steps_throughput_each_seed": all(
            pair["steps_throughput_ratio"]
            >= float(gates["steps_throughput_each_seed_relative_min"])
            for pair in pairs
        ),
        "examples_throughput_each_seed": all(
            pair["examples_throughput_ratio"]
            >= float(gates["examples_throughput_each_seed_relative_min"])
            for pair in pairs
        ),
        "completed_steps_each_seed": all(
            pair["completed_steps_ratio"]
            >= float(gates["completed_steps_each_seed_relative_min"])
            for pair in pairs
        ),
        "syntax_output_health": mean("syntax_valid_rate_delta")
        >= float(gates["mean_syntax_valid_rate_delta_min"]),
        "length_output_health": mean("length_match_rate_delta")
        >= float(gates["mean_length_match_rate_delta_min"]),
        "support_output_health_each_run": all(
            pair[side] <= int(gates["support_invalid_count_max"])
            for pair in pairs
            for side in ("full_support_invalid_count", "zero_support_invalid_count")
        ),
        "batch128_cycling_exact_and_multiple_each_run": all(
            record["dataloader_accounting"]["batches_per_cycle"] == 4
            and record["dataloader_accounting"]["examples_per_complete_cycle"] == 512
            and record["dataloader_accounting"]["completed_full_cycles"] >= 1
            and record["dataloader_accounting"]["cycled_more_than_once"] is True
            and record["dataloader_accounting"]["lifecycle_mode"]
            == "direct-lifecycle-aware-telemetry"
            for record in records.values()
        ),
    }
    passed = all(gate_results.values())
    aggregate = {
        "aggregate_confirmation_exact_correct_delta": aggregate_correct_delta,
        "positive_confirmation_exact_seed_count": positive_exact_seeds,
        "mean_confirmation_token_loss_delta": mean("confirmation_loss_delta"),
        "mean_tail_diffusion_ratio": mean("tail_diffusion_ratio"),
        "tail_diffusion_nonworse_seed_count": diffusion_nonworse_seeds,
        "mean_tail_auxiliary_target_ratio": mean("tail_auxiliary_target_ratio"),
        "auxiliary_nonworse_seed_count": auxiliary_nonworse_seeds,
        "mean_final_train_loss_ratio": mean("final_train_loss_ratio"),
        "mean_steps_throughput_ratio": mean("steps_throughput_ratio"),
        "mean_examples_throughput_ratio": mean("examples_throughput_ratio"),
        "mean_completed_steps_ratio": mean("completed_steps_ratio"),
        "mean_full_steps_per_second": mean("full_steps_per_second"),
        "mean_zero_steps_per_second": mean("zero_steps_per_second"),
        "mean_full_examples_per_second": mean("full_examples_per_second"),
        "mean_zero_examples_per_second": mean("zero_examples_per_second"),
        "mean_syntax_valid_rate_delta": mean("syntax_valid_rate_delta"),
        "mean_length_match_rate_delta": mean("length_match_rate_delta"),
        "maximum_support_invalid_count": max(
            pair[side]
            for pair in pairs
            for side in ("full_support_invalid_count", "zero_support_invalid_count")
        ),
    }
    return {
        "schema_version": 1,
        "stage": "batch-optimizer-sole-cell-confirmation",
        "status": "completed",
        "confirmation_status": "passed" if passed else "stopped-failed-gates",
        "passed": passed,
        "task_coverage": "8/8",
        "pair_coverage": "4/4",
        "cell_id": "U-b128-lr06",
        "family": "native_muon",
        "optimizer_kind": "native_muon",
        "batch_size": 128,
        "learning_rate": 0.0006,
        "kl_weight": 0.1,
        "seeds": list(SEEDS),
        "gate_results": gate_results,
        "failed_gates": [name for name, value in gate_results.items() if not value],
        "aggregate": aggregate,
        "seed_pairs": pairs,
        "prespecified_confirmation_gates": gates,
        "prespecified_final_replication": spec["final_replication"],
        "final_replication_eligible": passed,
        "final_replication_materialized_by_analysis": False,
        "final_replication_launched": False,
        "dataloader_accounting": spec["dataloader_accounting"],
        "dataloader_lifecycle_status": "direct-lifecycle-aware-telemetry-verified-8-of-8",
        "confirmation_partition_attestation_sha256": sha256(partition_path),
        "graph_sha256": sha256(graph_path),
        "tasks_sha256": sha256(task_path),
        "cpu_contracts_sha256": sha256(root / "status/cpu-optimizer-contracts.json"),
        "cuda_contract_passed_source_count": 2,
        "official_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
        "evaluation_partition": "frozen 50-example confirmation ID only",
        "development_examples_present": 0,
        "development_examples_accessed": 0,
        "ood_examples_present": 0,
        "ood_examples_accessed": 0,
        "hosted_submission_created": False,
        "hosted_job_launched": False,
        "decision_rule": "Pass only if every prespecified four-seed confirmation, train-fit, throughput, health, and lifecycle gate is true.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    root = Path(parser.parse_args().run_root).resolve()
    output = analyze(root)
    output_path = root / "analysis/batch-optimizer-confirmation.json"
    atomic_json(output_path, output)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
