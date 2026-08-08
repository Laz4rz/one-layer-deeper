#!/usr/bin/env python3
"""Fail-closed confirmation-only analysis for two wave-2 optimizer cells."""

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

CONFIG_IDS = ("N1", "U1")
SEEDS = (769, 773, 787, 797)
KL_WEIGHT = 0.1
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
        "TRAIN_BATCH_SIZE": 256,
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
        "phase": "paired-wave2-stage2-confirmation",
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
        raise ValueError(
            f"{run_id}: non-confirmation official evaluation split present"
        )
    confirmation = seed_result["evaluation"]["test"]
    if int(confirmation["example_count"]) != 50:
        raise ValueError(f"{run_id}: official confirmation coverage differs")
    strict_payload = telemetry.get("posthoc_strict_and_output_health")
    if not isinstance(strict_payload, dict) or set(strict_payload) != {"train", "test"}:
        raise ValueError(f"{run_id}: posthoc evaluation is not train/confirmation-only")
    strict_train = strict_payload["train"]
    strict_confirmation = strict_payload["test"]
    if (
        int(strict_train["example_count"]) != 600
        or int(strict_confirmation["example_count"]) != 50
    ):
        raise ValueError(f"{run_id}: strict train/confirmation coverage differs")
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
    monitor = validate_gpu_monitor(root, run_id)
    return {
        "task": task,
        "components": components,
        "optimizer": optimizer,
        "completed_steps": steps,
        "training_seconds": seconds,
        "steps_per_second": steps / seconds,
        "final_train_loss": float(seed_result["final_train_loss"]),
        "confirmation": confirmation,
        "strict_confirmation": strict_confirmation,
        "strict_train": strict_train,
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
    full_confirmation, zero_confirmation = (
        full["strict_confirmation"],
        zero["strict_confirmation"],
    )
    full_train, zero_train = full["strict_train"], zero["strict_train"]
    return {
        "pair_id": pair_id,
        "cell_id": full_task["cell_id"],
        "config_id": full_task["config_id"],
        "family": full_task["family"],
        "optimizer_kind": full_task["optimizer_kind"],
        "kl_weight": float(full_task["kl_weight"]),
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
    task_path = root / "configs/stage2-wave2-tasks.tsv"
    tasks = read_tasks(task_path)
    if len(tasks) != 16 or len({task["run_id"] for task in tasks}) != 16:
        raise ValueError("wave-2 Stage 2 requires exact 16/16 unique tasks")
    expected = Counter(
        {
            (config_id, seed, variant): 1
            for config_id in CONFIG_IDS
            for seed in SEEDS
            for variant in VARIANTS
        }
    )
    observed = Counter(
        (task["config_id"], int(task["seed"]), task["variant"]) for task in tasks
    )
    if observed != expected or any(
        float(task["kl_weight"]) != KL_WEIGHT for task in tasks
    ):
        raise ValueError("exact two-cell/four-seed/full-zero coverage changed")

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
        raise ValueError(
            "runtime data root exposes development, OOD, or unexpected data"
        )
    if (
        sha256(runtime_root / "test.jsonl")
        != partition["runtime_confirmation_jsonl_sha256"]
    ):
        raise ValueError("runtime confirmation hash changed")

    spec = json.loads((root / "configs/prespecification.json").read_text())
    graph_path = root / "configs/stage2-wave2-graph.json"
    graph = json.loads(graph_path.read_text())
    if not (
        graph.get("task_file_sha256") == sha256(task_path)
        and graph.get("confirmation_partition_attestation_sha256")
        == sha256(partition_path)
        and graph.get("cell_ids") == ["N1-k010", "U1-k010"]
        and graph.get("evaluation_partition")
        == "frozen 50-example confirmation ID only"
        and graph.get("development_access") is False
        and graph.get("development_metrics_copied") is False
        and graph.get("development_artifacts_copied") is False
        and graph.get("ood_access") is False
        and graph.get("conflict_method_materialization") is False
        and graph.get("conflict_method_launch") is False
        and graph.get("hosted_submission") is False
    ):
        raise ValueError("wave-2 Stage-2 graph isolation/successor contract differs")
    predecessor_path = root / "inputs/stage1-wave2-advancement-attestation.json"
    predecessor = json.loads(predecessor_path.read_text())
    advanced = predecessor.get("advanced", [])
    if not (
        graph.get("stage1_advancement_attestation_sha256") == sha256(predecessor_path)
        and predecessor.get("status") == "attested-stage1-advancement-only"
        and predecessor.get("source_analysis_sha256")
        == "2f04759ae25f0cea49cea4792f1386a55f3554095088c6ef622e0cc8b53b9b06"
        and predecessor.get("advanced_count") == 2
        and [item.get("cell_id") for item in advanced] == ["N1-k010", "U1-k010"]
        and predecessor.get("confirmation_examples_accessed_by_stage1") == 0
        and predecessor.get("ood_examples_accessed_by_stage1") == 0
        and predecessor.get("development_metrics_copied") is False
        and predecessor.get("development_artifacts_copied") is False
    ):
        raise ValueError("wave-2 Stage-1 advancement attestation changed")

    gates = spec["confirmation_gates"]
    records = {task["run_id"]: load_run(root, task) for task in tasks}
    grouped: dict[tuple[str, int], dict[str, dict]] = {}
    for record in records.values():
        task = record["task"]
        grouped.setdefault((task["cell_id"], int(task["seed"])), {})[
            task["variant"]
        ] = record
    if len(grouped) != 8 or any(
        set(variants) != VARIANTS for variants in grouped.values()
    ):
        raise ValueError("wave-2 Stage 2 requires exact 8/8 full/zero pairs")
    pairs = [
        paired_record(
            variants["nextlat-full"],
            variants["nextlat-zero"],
            int(gates["tail_trace_points"]),
        )
        for _, variants in sorted(grouped.items())
    ]

    decisions = []
    for config_id in CONFIG_IDS:
        selected_pairs = [pair for pair in pairs if pair["config_id"] == config_id]
        if len(selected_pairs) != 4 or {pair["seed"] for pair in selected_pairs} != set(
            SEEDS
        ):
            raise ValueError(
                f"{config_id}: exact four-seed confirmation coverage differs"
            )
        mean = lambda key, pairs=selected_pairs: statistics.fmean(
            pair[key] for pair in pairs
        )
        aggregate_correct_delta = sum(
            pair["confirmation_correct_delta"] for pair in selected_pairs
        )
        positive_seeds = sum(
            pair["confirmation_correct_delta"] > 0 for pair in selected_pairs
        )
        diffusion_nonworse_seeds = sum(
            pair["tail_diffusion_ratio"] <= 1.0 for pair in selected_pairs
        )
        aggregate_train_full = sum(
            pair["train_full_correct"] for pair in selected_pairs
        )
        aggregate_train_zero = sum(
            pair["train_zero_correct"] for pair in selected_pairs
        )
        gate_results = {
            "exact_four_fresh_seed_pairs": True,
            "component_reconstruction_each_point": True,
            "common_draws_and_pair_contract_each_seed": all(
                all(pair["pair_contract_attestation"].values())
                for pair in selected_pairs
            ),
            "aggregate_confirmation_exact_improvement": aggregate_correct_delta
            > int(gates["aggregate_confirmation_exact_correct_delta_min_exclusive"]),
            "confirmation_exact_positive_on_at_least_three_seeds": positive_seeds
            >= int(gates["positive_confirmation_seed_count_min"]),
            "mean_confirmation_token_loss_nonworse": mean("confirmation_loss_delta")
            <= float(gates["mean_confirmation_token_loss_delta_max"]),
            "mean_tail_diffusion_nonworse": mean("tail_diffusion_ratio")
            <= float(gates["mean_tail_diffusion_ratio_max"]),
            "tail_diffusion_nonworse_on_at_least_three_seeds": diffusion_nonworse_seeds
            >= int(gates["tail_diffusion_nonworse_seed_count_min"]),
            "mean_auxiliary_target_strictly_improves": mean(
                "tail_auxiliary_target_ratio"
            )
            < float(gates["mean_auxiliary_target_ratio_max_exclusive"]),
            "aggregate_train_exact_fit": aggregate_train_full
            >= float(gates["aggregate_train_exact_correct_relative_min"])
            * aggregate_train_zero,
            "mean_final_train_loss_within_constraint": mean("final_train_loss_ratio")
            <= float(gates["mean_final_train_loss_ratio_max"]),
            "throughput_each_seed_within_constraint": all(
                pair["throughput_ratio"]
                >= float(gates["throughput_each_seed_relative_min"])
                for pair in selected_pairs
            ),
            "completed_steps_each_seed_within_constraint": all(
                pair["completed_steps_ratio"]
                >= float(gates["completed_steps_each_seed_relative_min"])
                for pair in selected_pairs
            ),
            "mean_syntax_output_health": mean("syntax_valid_rate_delta")
            >= float(gates["mean_syntax_valid_rate_delta_min"]),
            "mean_length_output_health": mean("length_match_rate_delta")
            >= float(gates["mean_length_match_rate_delta_min"]),
            "support_output_health_each_run": all(
                pair[side] <= int(gates["support_invalid_count_max"])
                for pair in selected_pairs
                for side in ("full_support_invalid_count", "zero_support_invalid_count")
            ),
        }
        aggregate = {
            "aggregate_confirmation_exact_correct_delta": aggregate_correct_delta,
            "positive_confirmation_seed_count": positive_seeds,
            "mean_confirmation_token_loss_delta": mean("confirmation_loss_delta"),
            "mean_tail_diffusion_ratio": mean("tail_diffusion_ratio"),
            "tail_diffusion_nonworse_seed_count": diffusion_nonworse_seeds,
            "mean_tail_auxiliary_target_ratio": mean("tail_auxiliary_target_ratio"),
            "aggregate_train_full_correct": aggregate_train_full,
            "aggregate_train_zero_correct": aggregate_train_zero,
            "mean_final_train_loss_ratio": mean("final_train_loss_ratio"),
            "mean_throughput_ratio": mean("throughput_ratio"),
            "mean_completed_steps_ratio": mean("completed_steps_ratio"),
            "mean_syntax_valid_rate_delta": mean("syntax_valid_rate_delta"),
            "mean_length_match_rate_delta": mean("length_match_rate_delta"),
        }
        first = selected_pairs[0]
        decisions.append(
            {
                "cell_id": first["cell_id"],
                "config_id": config_id,
                "family": first["family"],
                "optimizer_kind": first["optimizer_kind"],
                "kl_weight": KL_WEIGHT,
                "passed": all(gate_results.values()),
                "selected": False,
                "selection_rank": None,
                "confirmation_gates": gate_results,
                "aggregate": aggregate,
                "seed_pairs": selected_pairs,
            }
        )

    eligible = [item for item in decisions if item["passed"]]
    eligible.sort(
        key=lambda item: (
            -item["aggregate"]["aggregate_confirmation_exact_correct_delta"],
            -item["aggregate"]["positive_confirmation_seed_count"],
            item["aggregate"]["mean_confirmation_token_loss_delta"],
            item["aggregate"]["mean_tail_auxiliary_target_ratio"],
            item["aggregate"]["mean_tail_diffusion_ratio"],
            item["config_id"],
        )
    )
    selected = []
    if eligible:
        winner = eligible[0]
        winner["selected"] = True
        winner["selection_rank"] = 1
        selected = [
            {
                "selection_rank": 1,
                "cell_id": winner["cell_id"],
                "config_id": winner["config_id"],
                "family": winner["family"],
                "optimizer_kind": winner["optimizer_kind"],
                "kl_weight": winner["kl_weight"],
                "confirmation_rank_key": [
                    -winner["aggregate"]["aggregate_confirmation_exact_correct_delta"],
                    -winner["aggregate"]["positive_confirmation_seed_count"],
                    winner["aggregate"]["mean_confirmation_token_loss_delta"],
                    winner["aggregate"]["mean_tail_auxiliary_target_ratio"],
                    winner["aggregate"]["mean_tail_diffusion_ratio"],
                    winner["config_id"],
                ],
            }
        ]
    if len(selected) > 1:
        raise ValueError("at-most-one confirmation selection cap violated")
    decisions.sort(key=lambda item: CONFIG_IDS.index(item["config_id"]))
    return {
        "schema_version": 1,
        "stage": "wave2-stage2-confirmation",
        "status": "completed",
        "confirmation_status": "selected" if selected else "none-passed",
        "branch_decision": "freeze-one-optimizer-cell"
        if selected
        else "stop-optimizer-only-branch",
        "task_coverage": "16/16",
        "pair_coverage": "8/8",
        "cell_coverage": "2/2",
        "selected_count": len(selected),
        "selected": selected,
        "cell_decisions": decisions,
        "prespecified_confirmation_gates": gates,
        "confirmation_partition_attestation_sha256": sha256(partition_path),
        "tasks_sha256": sha256(task_path),
        "stage2_graph_sha256": sha256(graph_path),
        "stage1_analysis_sha256": predecessor["source_analysis_sha256"],
        "stage1_advancement_attestation_sha256": sha256(predecessor_path),
        "official_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
        "evaluation_partition": "frozen 50-example confirmation ID only",
        "confirmation_examples_accessed_per_run": 50,
        "development_examples_accessed": 0,
        "ood_examples_accessed": 0,
        "conflict_method_materialized": False,
        "conflict_method_launched": False,
        "hosted_submission_created": False,
        "hosted_submission_launched": False,
        "confirmation_rule": "Each cell passes only if every prespecified exact-improvement, 3/4 seed, token-loss, tail-diffusion, auxiliary, train-fit, throughput, common-draw, syntax/length, and support-validity gate passes; at most one passing cell is selected by the frozen confirmation ranking.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    root = Path(parser.parse_args().run_root).resolve()
    output = analyze(root)
    output_path = root / "analysis/stage2-wave2-confirmation.json"
    atomic_json(output_path, output)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
