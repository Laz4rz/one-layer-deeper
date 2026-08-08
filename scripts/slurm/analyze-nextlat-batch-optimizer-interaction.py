#!/usr/bin/env python3
"""Fail-closed development-only analysis for the 144-run batch/optimizer screen."""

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

BATCHES = (32, 64, 128, 256)
SEEDS = (881, 883)
KL_WEIGHTS = (0.1,)
FAMILY_LRS = {
    "A": ("fused_adamw", "fused_adamw", (0.0003, 0.0006, 0.001)),
    "N": ("capturable_nadam", "capturable_nadam", (0.0003, 0.0006, 0.001)),
    "U": ("native_muon", "native_muon", (0.0006, 0.001, 0.002)),
}
LR_LABELS = {0.0003: "03", 0.0006: "06", 0.001: "10", 0.002: "20"}
CELL_SPECS = tuple(
    (f"{prefix}-b{batch:03d}-lr{LR_LABELS[lr]}", family, kind, batch, lr)
    for prefix, (family, kind, lrs) in FAMILY_LRS.items()
    for batch in BATCHES
    for lr in lrs
)
CONFIG_IDS = tuple(item[0] for item in CELL_SPECS)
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


def resolve_dataloader_accounting(
    raw: dict,
    *,
    batch_size: int,
    completed_steps: int,
    training_seconds: float,
    allow_historical_legacy: bool = False,
) -> dict:
    """Validate actual post-resolution lifecycle or an exact historical overlay."""
    expected_batches = {32: 18, 64: 9, 128: 4, 256: 2}[batch_size]
    expected_cycle_examples = expected_batches * batch_size
    common = (
        raw.get("physical_train_examples") == 600
        and raw.get("train_batch_size") == batch_size
        and raw.get("drop_last") is True
        and raw.get("completed_training_steps") == completed_steps
        and raw.get("processed_examples_including_repeated_cycles")
        == completed_steps * batch_size
        and abs(float(raw.get("steps_per_second")) - completed_steps / training_seconds)
        < 1e-12
        and abs(
            float(raw.get("examples_per_second"))
            - completed_steps * batch_size / training_seconds
        )
        < 1e-9
    )
    direct = (
        common
        and raw.get("capture_point")
        == "official-training-loader-after-batch-resolution"
        and raw.get("batches_per_cycle") == expected_batches
        and raw.get("examples_per_complete_cycle") == expected_cycle_examples
        and raw.get("discarded_examples_per_complete_cycle")
        == 600 - expected_cycle_examples
        and raw.get("completed_full_cycles") == completed_steps // expected_batches
        and raw.get("partial_cycle_steps") == completed_steps % expected_batches
        and raw.get("cycled_more_than_once") is (completed_steps > expected_batches)
        and isinstance(raw.get("official_runner_batch_resize_applied"), bool)
    )
    if direct:
        lifecycle_mode = "direct-post-resolution-loader-attestation"
    elif (
        allow_historical_legacy
        and common
        and raw.get("batches_per_cycle") == 1
        and raw.get("completed_full_cycles") == completed_steps
        and raw.get("partial_cycle_steps") == 0
    ):
        lifecycle_mode = "historical-overlay-resolved-pre-resize-marker"
    else:
        raise ValueError("post-resolution dataloader lifecycle telemetry differs")
    return {
        "physical_train_examples": 600,
        "train_batch_size": batch_size,
        "drop_last": True,
        "batches_per_cycle": expected_batches,
        "examples_per_complete_cycle": expected_cycle_examples,
        "discarded_examples_per_complete_cycle": 600 - expected_cycle_examples,
        "completed_training_steps": completed_steps,
        "completed_full_cycles": completed_steps // expected_batches,
        "partial_cycle_steps": completed_steps % expected_batches,
        "processed_examples_including_repeated_cycles": completed_steps * batch_size,
        "steps_per_second": completed_steps / training_seconds,
        "examples_per_second": completed_steps * batch_size / training_seconds,
        "cycled_more_than_once": completed_steps > expected_batches,
        "lifecycle_mode": lifecycle_mode,
        "historical_overlay": allow_historical_legacy,
    }


def load_run(
    root: Path, task: dict[str, str], *, allow_historical_legacy: bool = False
) -> dict:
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
    access_policy = telemetry.get("data_access_policy")
    future_access_policy = {
        "phase": "batch-optimizer-interaction",
        "loaded_splits": ["train", "development_id"],
        "evaluated_splits": ["development_id"],
        "confirmation_loaded": False,
        "development_examples_accessed": 100,
        "confirmation_examples_accessed": 0,
        "ood_loaded": False,
        "confirmation_access_prohibited": True,
        "ood_access_prohibited": True,
    }
    historical_access_policy = {
        key: value
        for key, value in future_access_policy.items()
        if key
        not in {"development_examples_accessed", "confirmation_examples_accessed"}
    }
    if access_policy != future_access_policy and not (
        allow_historical_legacy and access_policy == historical_access_policy
    ):
        raise ValueError(f"{run_id}: confirmation/OOD access policy differs")
    if len(official.get("seeds", [])) != 1:
        raise ValueError(f"{run_id}: official seed coverage differs")
    seed_result = official["seeds"][0]
    if int(seed_result["seed"]) != int(task["seed"]):
        raise ValueError(f"{run_id}: official seed differs")
    if set(seed_result.get("evaluation", {})) != {"test"}:
        raise ValueError(f"{run_id}: non-development official evaluation split present")
    development = seed_result["evaluation"]["test"]
    if int(development["example_count"]) != 100:
        raise ValueError(f"{run_id}: official development coverage differs")
    strict_payload = telemetry.get("posthoc_strict_and_output_health")
    if not isinstance(strict_payload, dict) or set(strict_payload) != {"test"}:
        raise ValueError(f"{run_id}: posthoc evaluation is not development-only")
    strict = strict_payload["test"]
    if int(strict["example_count"]) != 100:
        raise ValueError(f"{run_id}: strict development coverage differs")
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
    if not isinstance(raw_accounting, dict):
        raise TypeError(f"{run_id}: dataloader lifecycle telemetry missing")
    batch_size = int(task["batch_size"])
    try:
        accounting = resolve_dataloader_accounting(
            raw_accounting,
            batch_size=batch_size,
            completed_steps=steps,
            training_seconds=seconds,
            allow_historical_legacy=allow_historical_legacy,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"{run_id}: {error}") from error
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
        "development": development,
        "strict_development": strict,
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
    full_dev, zero_dev = full["strict_development"], zero["strict_development"]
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
        "state_elements": full["optimizer_state_elements"],
        "pair_contract_attestation": {
            "common_stochastic_draws": True,
            "first_step_unweighted_components_at_1e-6": True,
            "optimizer_and_model_state_match": True,
            "task_configuration_differs_only_decoder_kl_weight": True,
        },
    }


def analyze(root: Path, *, allow_historical_legacy: bool = False) -> dict:
    task_path = root / "configs/batch-optimizer-tasks.tsv"
    tasks = read_tasks(task_path)
    if len(tasks) != 144 or len({task["run_id"] for task in tasks}) != 144:
        raise ValueError("interaction screen requires exact 144/144 unique tasks")
    expected = Counter(
        {
            (config_id, seed, variant): 1
            for config_id in CONFIG_IDS
            for seed in SEEDS
            for variant in VARIANTS
        }
    )
    if (
        Counter(
            (task["config_id"], int(task["seed"]), task["variant"]) for task in tasks
        )
        != expected
    ):
        raise ValueError("exact cell/seed/variant coverage changed")
    observed_specs = {
        (
            task["config_id"],
            task["family"],
            task["optimizer_kind"],
            int(task["batch_size"]),
            float(task["learning_rate"]),
        )
        for task in tasks
    }
    if observed_specs != set(CELL_SPECS):
        raise ValueError("batch/optimizer/LR cell definitions changed")
    partition_path = root / "configs/development-partition-attestation.json"
    partition = json.loads(partition_path.read_text())
    if not (
        partition.get("status") == "frozen-reused"
        and partition.get("outcomes_consulted_for_partition") is False
        and partition.get("train_examples") == 600
        and partition.get("development_examples") == 100
        and partition.get("runtime_data_root_files")
        == ["dataset_config.json", "test.jsonl", "train.jsonl"]
        and partition.get("confirmation_files_present") == 0
        and partition.get("ood_files_present") == 0
        and partition.get("confirmation_access") == "prohibited-not-materialized"
        and partition.get("ood_access") == "prohibited-not-materialized"
    ):
        raise ValueError("frozen development-only partition attestation differs")
    spec = json.loads((root / "configs/prespecification.json").read_text())
    graph_path = root / "configs/batch-optimizer-graph.json"
    graph = json.loads(graph_path.read_text())
    if not (
        graph.get("task_file_sha256") == sha256(task_path)
        and graph.get("partition_attestation_sha256") == sha256(partition_path)
        and graph.get("task_count") == 144
        and graph.get("source_count") == 72
        and graph.get("confirmation_files_materialized") == 0
        and graph.get("ood_files_materialized") == 0
        and graph.get("common_draws") is True
        and graph.get("fixed_250_call_ramp") is True
    ):
        raise ValueError("graph hashes or isolation contracts differ")
    cpu = json.loads((root / "status/cpu-optimizer-contracts.json").read_text())
    if not (
        cpu.get("status") == "passed"
        and cpu.get("launch_eligible") is True
        and cpu.get("required_configuration_count") == 36
        and cpu.get("required_source_count") == 72
        and cpu.get("passed_source_count") == 72
        and cpu.get("failed_source_count") == 0
    ):
        raise ValueError("CPU source contracts did not pass 72/72")
    cuda_paths = sorted((root / "status/cuda-preflight").glob("*.json"))
    if len(cuda_paths) != 72:
        raise ValueError("CUDA source contract coverage is not 72/72")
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
    gates = spec["efficacy_gates"]
    if allow_historical_legacy:
        manifest = root / "env/immutable-sha256.txt"
        if not manifest.is_file() or sha256(manifest) != (
            "3405612aafc790b7114b0323121f652bcdfba0ad5ecd35a93031634dcfb7481b"
        ):
            raise ValueError(
                "historical overlay requires the exact audited immutable root"
            )
    records = {
        task["run_id"]: load_run(
            root, task, allow_historical_legacy=allow_historical_legacy
        )
        for task in tasks
    }
    grouped: dict[tuple[str, int], dict[str, dict]] = {}
    for record in records.values():
        task = record["task"]
        grouped.setdefault((task["cell_id"], int(task["seed"])), {})[
            task["variant"]
        ] = record
    if len(grouped) != 72 or any(
        set(variants) != VARIANTS for variants in grouped.values()
    ):
        raise ValueError("screen requires exact 72/72 full/zero pairs")
    pairs = [
        paired_record(
            v["nextlat-full"], v["nextlat-zero"], int(gates["tail_trace_points"])
        )
        for _, v in sorted(grouped.items())
    ]
    decisions = []
    for config_id, family, kind, batch, lr in CELL_SPECS:
        selected = [pair for pair in pairs if pair["config_id"] == config_id]
        if len(selected) != 2 or {pair["seed"] for pair in selected} != set(SEEDS):
            raise ValueError(f"{config_id}: exact two-seed coverage differs")
        mean = lambda key, pairs=selected: statistics.fmean(pair[key] for pair in pairs)
        aggregate_correct_delta = sum(
            pair["development_correct_delta"] for pair in selected
        )
        positive_seeds = sum(pair["development_correct_delta"] > 0 for pair in selected)
        gate_results = {
            "exact_two_fresh_seed_pairs": True,
            "common_draws_and_first_step_components": all(
                pair["pair_contract_attestation"]["common_stochastic_draws"]
                and pair["pair_contract_attestation"][
                    "first_step_unweighted_components_at_1e-6"
                ]
                for pair in selected
            ),
            "component_reconstruction_each_point": True,
            "auxiliary_improvement_mean_relative": mean("tail_auxiliary_target_ratio")
            <= float(gates["auxiliary_target_mean_relative_max"]),
            "auxiliary_nonworse_each_seed_relative": all(
                pair["tail_auxiliary_target_ratio"]
                <= float(gates["auxiliary_target_each_seed_relative_max"])
                for pair in selected
            ),
            "diffusion_mean_nonworse": mean("tail_diffusion_ratio")
            <= float(gates["diffusion_mean_relative_max"]),
            "diffusion_each_seed_safety": all(
                pair["tail_diffusion_ratio"]
                <= float(gates["diffusion_each_seed_relative_max"])
                for pair in selected
            ),
            "fit_mean_final_train_loss_relative": mean("final_train_loss_ratio")
            <= float(gates["fit_mean_final_train_loss_relative_max"]),
            "fit_each_seed_final_train_loss_relative": all(
                pair["final_train_loss_ratio"]
                <= float(gates["fit_each_seed_final_train_loss_relative_max"])
                for pair in selected
            ),
            "steps_throughput_each_seed_relative": all(
                pair["steps_throughput_ratio"]
                >= float(gates["steps_throughput_each_seed_relative_min"])
                for pair in selected
            ),
            "examples_throughput_each_seed_relative": all(
                pair["examples_throughput_ratio"]
                >= float(gates["examples_throughput_each_seed_relative_min"])
                for pair in selected
            ),
            "completed_steps_each_seed_relative": all(
                pair["completed_steps_ratio"]
                >= float(gates["completed_steps_each_seed_relative_min"])
                for pair in selected
            ),
            "development_mean_token_loss_nonworse": mean("development_loss_delta")
            <= float(gates["development_mean_token_loss_delta_max"]),
            "development_more_aggregate_exact": aggregate_correct_delta
            >= int(gates["development_aggregate_exact_correct_delta_min"]),
            "development_positive_exact_both_seeds": positive_seeds
            >= int(gates["development_positive_exact_seeds_min"]),
            "mean_syntax_output_health": mean("syntax_valid_rate_delta")
            >= float(gates["mean_syntax_valid_rate_delta_min"]),
            "mean_length_output_health": mean("length_match_rate_delta")
            >= float(gates["mean_length_match_rate_delta_min"]),
            "support_output_health_each_run": all(
                pair[side] <= int(gates["support_invalid_count_max"])
                for pair in selected
                for side in ("full_support_invalid_count", "zero_support_invalid_count")
            ),
            "e1_dataloader_cycled_more_than_once_each_run": all(
                pair[side] >= 1
                for pair in selected
                for side in ("full_completed_cycles", "zero_completed_cycles")
            ),
        }
        aggregate = {
            "mean_tail_auxiliary_target_ratio": mean("tail_auxiliary_target_ratio"),
            "mean_tail_diffusion_ratio": mean("tail_diffusion_ratio"),
            "mean_final_train_loss_ratio": mean("final_train_loss_ratio"),
            "mean_steps_throughput_ratio": mean("steps_throughput_ratio"),
            "mean_examples_throughput_ratio": mean("examples_throughput_ratio"),
            "mean_completed_steps_ratio": mean("completed_steps_ratio"),
            "mean_full_steps_per_second": mean("full_steps_per_second"),
            "mean_zero_steps_per_second": mean("zero_steps_per_second"),
            "mean_full_examples_per_second": mean("full_examples_per_second"),
            "mean_zero_examples_per_second": mean("zero_examples_per_second"),
            "mean_development_token_loss_delta": mean("development_loss_delta"),
            "aggregate_development_exact_correct_delta": aggregate_correct_delta,
            "positive_exact_seeds": positive_seeds,
            "mean_syntax_valid_rate_delta": mean("syntax_valid_rate_delta"),
            "mean_length_match_rate_delta": mean("length_match_rate_delta"),
        }
        decisions.append(
            {
                "cell_id": config_id,
                "config_id": config_id,
                "family": family,
                "optimizer_kind": kind,
                "batch_size": batch,
                "learning_rate": lr,
                "kl_weight": 0.1,
                "eligible": all(gate_results.values()),
                "advanced": False,
                "selection_rank": None,
                "failed_gates": [
                    name for name, value in gate_results.items() if not value
                ],
                "gates": gate_results,
                "aggregate": aggregate,
                "seed_pairs": selected,
            }
        )
    eligible = [item for item in decisions if item["eligible"]]
    eligible.sort(
        key=lambda item: (
            -item["aggregate"]["aggregate_development_exact_correct_delta"],
            item["aggregate"]["mean_development_token_loss_delta"],
            item["aggregate"]["mean_tail_auxiliary_target_ratio"],
            item["aggregate"]["mean_tail_diffusion_ratio"],
            -item["aggregate"]["mean_full_examples_per_second"],
            item["batch_size"],
            item["learning_rate"],
            item["config_id"],
        )
    )
    advanced = []
    selected_families = set()
    for item in eligible:
        if len(advanced) >= 3:
            break
        if item["family"] in selected_families:
            continue
        item["advanced"] = True
        item["selection_rank"] = len(advanced) + 1
        selected_families.add(item["family"])
        advanced.append(
            {
                "selection_rank": item["selection_rank"],
                "cell_id": item["cell_id"],
                "family": item["family"],
                "optimizer_kind": item["optimizer_kind"],
                "batch_size": item["batch_size"],
                "learning_rate": item["learning_rate"],
                "kl_weight": 0.1,
                "source_sha256": graph["source_sha256"][item["cell_id"]][
                    "nextlat-full"
                ],
                "id_only_rank_key": [
                    -item["aggregate"]["aggregate_development_exact_correct_delta"],
                    item["aggregate"]["mean_development_token_loss_delta"],
                    item["aggregate"]["mean_tail_auxiliary_target_ratio"],
                    item["aggregate"]["mean_tail_diffusion_ratio"],
                    -item["aggregate"]["mean_full_examples_per_second"],
                    item["batch_size"],
                    item["learning_rate"],
                ],
            }
        )
    if len(advanced) > 3 or len({item["family"] for item in advanced}) != len(advanced):
        raise ValueError("advancement cap violated")
    decisions.sort(key=lambda item: CONFIG_IDS.index(item["config_id"]))
    return {
        "schema_version": 1,
        "stage": "batch-optimizer-interaction-development",
        "status": "completed",
        "selection_status": "advance" if advanced else "stop",
        "task_coverage": "144/144",
        "pair_coverage": "72/72",
        "cell_coverage": "36/36",
        "cell_decisions": decisions,
        "eligible_cell_count": len(eligible),
        "advanced": advanced,
        "advanced_count": len(advanced),
        "maximum_advanced_cells": 3,
        "maximum_advanced_per_optimizer_family": 1,
        "prespecified_efficacy_gates": gates,
        "prespecified_selection": spec["selection"],
        "dataloader_accounting": spec["dataloader_accounting"],
        "dataloader_lifecycle_resolution": {
            "status": (
                "historical-scratch-overlay"
                if allow_historical_legacy
                else "direct-post-resolution-attestation"
            ),
            "future_runs_require_actual_loader_capture": True,
            "legacy_inference_accepted_by_default": False,
            "historical_immutable_manifest_sha256": (
                "3405612aafc790b7114b0323121f652bcdfba0ad5ecd35a93031634dcfb7481b"
                if allow_historical_legacy
                else None
            ),
        },
        "development_partition_attestation_sha256": sha256(partition_path),
        "graph_sha256": sha256(graph_path),
        "tasks_sha256": sha256(task_path),
        "cpu_contracts_sha256": sha256(root / "status/cpu-optimizer-contracts.json"),
        "cuda_contract_passed_source_count": 72,
        "official_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
        "base_source_sha256": "884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f",
        "evaluation_partition": "frozen 100-example development ID only",
        "confirmation_files_materialized": 0,
        "confirmation_examples_accessed": 0,
        "ood_files_materialized": 0,
        "ood_examples_accessed": 0,
        "confirmation_job_materialized": False,
        "confirmation_job_launched": False,
        "hosted_submission_created": False,
        "hosted_job_launched": False,
        "selection_rule": "Every strict gate on fresh seeds 881/883, then development-only rank; at most three and at most one per family.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--historical-overlay", action="store_true")
    args = parser.parse_args()
    root = Path(args.run_root).resolve()
    output = analyze(root, allow_historical_legacy=args.historical_overlay)
    output_path = args.output or root / "analysis/batch-optimizer-selection.json"
    atomic_json(output_path, output)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
