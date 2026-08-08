#!/usr/bin/env python3
"""Fail-closed development-only analysis for the A1 objective-routing screen."""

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

METHOD_IDS = tuple(f"M{i}" for i in range(7))
SEEDS = (809, 811)
VARIANTS = {"nextlat-full", "nextlat-zero"}
ERROR = re.compile(
    r"Traceback|SyntaxError|FloatingPointError|non-finite|TimeoutError|CUDA out of memory|out of memory",
    re.IGNORECASE,
)
BASE_STATE = 31_000_159
CONFIG_KEYS = {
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
    "target_action_gradient_scale",
    "component_sum_error",
    "objective_total_error",
    "normalized_latent_error_mean",
    "decoder_total_variation_mean",
}
SCALES = {
    "M0": (1.0, 1.0),
    "M1": (0.1, 0.1),
    "M2": (1.0, 0.0),
    "M3": (0.0, 0.0),
    "M4": (1.0, 0.0),
    "M5": (1.0, 0.0),
    "M6": (1.0, 0.0),
}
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
        if len(row) != len(GPU_COLUMNS) or float(row[0]) <= 0 or int(row[1]) <= 0:
            raise ValueError(f"{run_id}: malformed GPU telemetry")
        if not all(math.isfinite(float(value)) for value in row[3:] if value):
            raise ValueError(f"{run_id}: nonfinite GPU telemetry")
    return {"sample_rows": len(rows) - 1, "csv_sha256": status["csv_sha256"]}


def expected_configuration(task: dict[str, str], variant: str) -> dict:
    source_scale, target_scale = SCALES[task["method_id"]]
    return {
        "ENDPOINT": "p1",
        "D_MODEL": 512,
        "NUM_BLOCKS": 4,
        "NUM_HEADS": 8,
        "TRAIN_BATCH_SIZE": 256,
        "LEARNING_RATE": 0.0006,
        "BETAS": [0.9, 0.98],
        "LATENT_LOSS_WEIGHT": 0.0,
        "DECODER_KL_WEIGHT": 0.1 if variant == "nextlat-full" else 0.0,
        "AUXILIARY_REMEDY": "R2",
        "AUXILIARY_SCHEDULE": "linear_1_250",
        "AUXILIARY_GRADIENT_SCALE": source_scale,
        "OPTIMIZER_VARIANT": "A1_fused_adamw",
        "LR_SCHEDULE": "constant",
        "SCHEDULER_TOTAL_STEPS": 1_000_000,
        "OBJECTIVE_ROUTING_METHOD": task["method_id"],
        "TARGET_ACTION_GRADIENT_SCALE": target_scale,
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
        "phase": "objective-routing-stage1",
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
    learned = task["method_id"] == "M6"
    expected_model = 15_500_084 + int(learned)
    expected_state = BASE_STATE + (3 if learned else 0)
    if (
        int(seed_result["model_state_elements"]) != expected_model
        or int(seed_result["optimizer_state_elements_after_first_step"])
        != expected_state
    ):
        raise ValueError(f"{run_id}: model/optimizer state differs")
    configuration = telemetry.get("task_configuration")
    if (
        not isinstance(configuration, dict)
        or set(configuration) != CONFIG_KEYS
        or configuration != expected_configuration(task, task["variant"])
    ):
        raise ValueError(f"{run_id}: source configuration differs")
    groups = telemetry.get("optimizer_parameter_groups")
    names = (
        [name for group in groups for name in group["parameter_names"]]
        if isinstance(groups, list)
        else []
    )
    expected_tensors, expected_elements = 55 + int(learned), 15_500_052 + int(learned)
    if (
        len(groups or []) != 1
        or len(names) != expected_tensors
        or len(set(names)) != expected_tensors
        or sum(int(group["parameter_elements"]) for group in groups)
        != expected_elements
    ):
        raise ValueError(f"{run_id}: exact optimizer inclusion differs")
    if learned and "uncertainty_log_scale" not in names:
        raise ValueError(f"{run_id}: uncertainty scalar omitted from optimizer")
    component_steps = [int(point["step"]) for point in components]
    optimizer_steps = [int(point["step"]) for point in optimizer]
    if (
        component_steps[0] != 1
        or optimizer_steps[0] != 1
        or any(b <= a for a, b in itertools.pairwise(component_steps))
        or any(b <= a for a, b in itertools.pairwise(optimizer_steps))
    ):
        raise ValueError(f"{run_id}: trace steps invalid")
    configured = 0.1 if task["variant"] == "nextlat-full" else 0.0
    for point in components:
        missing = REQUIRED_COMPONENTS - point.keys()
        if missing:
            raise ValueError(f"{run_id}: component keys missing: {sorted(missing)}")
        if (
            float(point["component_sum_error"]) > 1e-6
            or float(point["objective_total_error"]) > 1e-6
        ):
            raise ValueError(f"{run_id}: objective reconstruction failed")
        multiplier = min(max(float(point["objective_call"]) / 250, 0.0), 1.0)
        if (
            abs(float(point["effective_auxiliary_multiplier"]) - multiplier) > 1e-9
            or abs(float(point["effective_latent_weight"])) > 1e-12
        ):
            raise ValueError(f"{run_id}: linear ramp/latent weight changed")
        method_id = task["method_id"]
        if method_id in {"M0", "M1", "M2", "M3", "M4"}:
            expected_weight = multiplier * configured
        elif method_id == "M5":
            ratio = float(point.get("detached_loss_ratio", math.nan))
            if not 0.25 <= ratio <= 4.0:
                raise ValueError(f"{run_id}: clipped ratio outside contract")
            expected_weight = multiplier * configured * ratio
        else:
            log_scale = float(point.get("uncertainty_log_scale", math.nan))
            expected_weight = multiplier * configured * math.exp(-log_scale)
        if abs(float(point["effective_kl_weight"]) - expected_weight) > 2e-6:
            raise ValueError(f"{run_id}: effective KL weighting differs")
        if method_id == "M4":
            before, after = (
                float(point["pcgrad_dot_before"]),
                float(point["pcgrad_dot_after"]),
            )
            if after < -2e-5 * max(1.0, abs(before)):
                raise ValueError(f"{run_id}: PCGrad priority projection failed")
    return {
        "task": task,
        "components": components,
        "completed_steps": steps,
        "training_seconds": seconds,
        "steps_per_second": steps / seconds,
        "final_train_loss": float(seed_result["final_train_loss"]),
        "development": development,
        "strict_development": strict,
        "model_state_elements": expected_model,
        "optimizer_state_elements": expected_state,
        "optimizer_parameter_names": names,
        "task_configuration": configuration,
        "gpu_monitor": validate_monitor(root, run_id),
    }


def paired_record(full: dict, zero: dict, tail_count: int) -> dict:
    full_task, zero_task = full["task"], zero["task"]
    pair_id = full_task["pair_id"]
    if (
        pair_id != zero_task["pair_id"]
        or full_task["method_id"] != zero_task["method_id"]
        or full_task["seed"] != zero_task["seed"]
    ):
        raise ValueError("unmatched objective-routing pair")
    if (
        full["model_state_elements"] != zero["model_state_elements"]
        or full["optimizer_state_elements"] != zero["optimizer_state_elements"]
        or full["optimizer_parameter_names"] != zero["optimizer_parameter_names"]
    ):
        raise ValueError(f"{pair_id}: paired state/inclusion differs")
    if {
        k: v for k, v in full["task_configuration"].items() if k != "DECODER_KL_WEIGHT"
    } != {
        k: v for k, v in zero["task_configuration"].items() if k != "DECODER_KL_WEIGHT"
    }:
        raise ValueError(f"{pair_id}: configuration differs beyond treatment switch")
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
    median = lambda values: statistics.median(float(value) for value in values)
    diffusion_ratio = median(
        full_steps[step]["diffusion_loss"]
        / max(zero_steps[step]["diffusion_loss"], 1e-20)
        for step in tail
    )
    full_unweighted_fit = median(full_steps[step]["diffusion_loss"] for step in tail)
    zero_unweighted_fit = median(zero_steps[step]["diffusion_loss"] for step in tail)
    if full_unweighted_fit <= 0 or zero_unweighted_fit <= 0:
        raise ValueError(f"{pair_id}: unweighted diffusion fit must be positive")
    unweighted_fit_ratio = full_unweighted_fit / zero_unweighted_fit
    full_tv = median(full_steps[step]["decoder_total_variation_mean"] for step in tail)
    zero_tv = median(zero_steps[step]["decoder_total_variation_mean"] for step in tail)
    full_dev, zero_dev = full["strict_development"], zero["strict_development"]
    return {
        "pair_id": pair_id,
        "method_id": full_task["method_id"],
        "method_slug": full_task["method_slug"],
        "method_prespecified_eligible": full_task["method_eligible"] == "true",
        "seed": int(full_task["seed"]),
        "tail_common_steps": tail,
        "tail_full_decoder_total_variation": full_tv,
        "tail_zero_decoder_total_variation": zero_tv,
        "tail_auxiliary_target_ratio": full_tv / max(zero_tv, 1e-20),
        "tail_diffusion_ratio": diffusion_ratio,
        "unweighted_diffusion_fit_ratio": unweighted_fit_ratio,
        "tail_full_unweighted_diffusion_fit": full_unweighted_fit,
        "tail_zero_unweighted_diffusion_fit": zero_unweighted_fit,
        "throughput_ratio": full["steps_per_second"] / zero["steps_per_second"],
        "completed_steps_ratio": full["completed_steps"] / zero["completed_steps"],
        "full_steps_per_second": full["steps_per_second"],
        "zero_steps_per_second": zero["steps_per_second"],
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
            "common_stochastic_draws": True,
            "first_step_unweighted_components_at_1e-6": True,
            "optimizer_model_state_and_inclusion_match": True,
            "configuration_differs_only_decoder_kl_weight": True,
        },
    }


def analyze(root: Path, *, spec_path: Path | None = None) -> dict:
    task_path = root / "configs/objective-routing-tasks.tsv"
    with task_path.open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    expected = Counter(
        {
            (method_id, seed, variant): 1
            for method_id in METHOD_IDS
            for seed in SEEDS
            for variant in VARIANTS
        }
    )
    if (
        len(tasks) != 28
        or len({task["run_id"] for task in tasks}) != 28
        or Counter(
            (task["method_id"], int(task["seed"]), task["variant"]) for task in tasks
        )
        != expected
    ):
        raise ValueError("exact 28-run task coverage differs")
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
    ):
        raise ValueError("development-only partition attestation differs")
    spec = json.loads((spec_path or root / "configs/prespecification.json").read_text())
    graph = json.loads((root / "configs/objective-routing-graph.json").read_text())
    if (
        graph.get("task_file_sha256") != sha256(task_path)
        or graph.get("development_partition_attestation_sha256")
        != sha256(partition_path)
        or graph.get("confirmation_files_materialized") != 0
        or graph.get("ood_files_materialized") != 0
    ):
        raise ValueError("frozen graph/isolation hashes differ")
    records = {task["run_id"]: load_run(root, task) for task in tasks}
    grouped = {}
    for record in records.values():
        task = record["task"]
        grouped.setdefault((task["method_id"], int(task["seed"])), {})[
            task["variant"]
        ] = record
    if len(grouped) != 14 or any(set(pair) != VARIANTS for pair in grouped.values()):
        raise ValueError("exact 14 matched pairs differ")
    gates = spec["gates"]
    pairs = [
        paired_record(
            pair["nextlat-full"], pair["nextlat-zero"], int(gates["tail_trace_points"])
        )
        for _, pair in sorted(grouped.items())
    ]
    decisions = []
    for method_id in METHOD_IDS:
        selected = [pair for pair in pairs if pair["method_id"] == method_id]
        if len(selected) != 2 or {pair["seed"] for pair in selected} != set(SEEDS):
            raise ValueError(f"{method_id}: two-seed coverage differs")
        mean = lambda key, pairs=selected: statistics.fmean(pair[key] for pair in pairs)
        aggregate_correct = sum(pair["development_correct_delta"] for pair in selected)
        positive_seeds = sum(pair["development_correct_delta"] > 0 for pair in selected)
        gate_results = {
            "exact_two_fresh_seed_pairs": True,
            "objective_and_component_contract_each_point": True,
            "development_aggregate_exact_nonworse": aggregate_correct
            >= int(gates["development_aggregate_exact_correct_delta_min"]),
            "development_positive_seed_count": positive_seeds
            >= int(gates["development_positive_seed_count_min"]),
            "development_mean_token_loss_nonworse": mean("development_loss_delta")
            <= float(gates["development_mean_token_loss_delta_max"]),
            "auxiliary_improvement_mean": mean("tail_auxiliary_target_ratio")
            <= float(gates["auxiliary_target_mean_relative_max"]),
            "auxiliary_nonworse_each_seed": all(
                pair["tail_auxiliary_target_ratio"]
                <= float(gates["auxiliary_target_each_seed_relative_max"])
                for pair in selected
            ),
            "diffusion_mean": mean("tail_diffusion_ratio")
            <= float(gates["diffusion_mean_relative_max"]),
            "diffusion_each_seed": all(
                pair["tail_diffusion_ratio"]
                <= float(gates["diffusion_each_seed_relative_max"])
                for pair in selected
            ),
            "fit_mean": mean("unweighted_diffusion_fit_ratio")
            <= float(gates["fit_mean_unweighted_diffusion_relative_max"]),
            "fit_each_seed": all(
                pair["unweighted_diffusion_fit_ratio"]
                <= float(gates["fit_each_seed_unweighted_diffusion_relative_max"])
                for pair in selected
            ),
            "throughput_each_seed": all(
                pair["throughput_ratio"]
                >= float(gates["throughput_each_seed_relative_min"])
                for pair in selected
            ),
            "completed_steps_each_seed": all(
                pair["completed_steps_ratio"]
                >= float(gates["completed_steps_each_seed_relative_min"])
                for pair in selected
            ),
            "syntax_health": mean("syntax_valid_rate_delta")
            >= float(gates["mean_syntax_valid_rate_delta_min"]),
            "length_health": mean("length_match_rate_delta")
            >= float(gates["mean_length_match_rate_delta_min"]),
            "support_health_each_run": all(
                pair[key] <= int(gates["support_invalid_count_max"])
                for pair in selected
                for key in ("full_support_invalid_count", "zero_support_invalid_count")
            ),
        }
        prespecified_eligible = selected[0]["method_prespecified_eligible"]
        passed_gates = all(gate_results.values())
        decisions.append(
            {
                "method_id": method_id,
                "method_slug": selected[0]["method_slug"],
                "prespecified_promotion_eligible": prespecified_eligible,
                "passed_all_gates": passed_gates,
                "eligible": prespecified_eligible and passed_gates,
                "advanced": False,
                "selection_rank": None,
                "gates": gate_results,
                "aggregate": {
                    "aggregate_development_exact_correct_delta": aggregate_correct,
                    "positive_seed_count": positive_seeds,
                    "mean_development_token_loss_delta": mean("development_loss_delta"),
                    "mean_tail_auxiliary_target_ratio": mean(
                        "tail_auxiliary_target_ratio"
                    ),
                    "mean_tail_diffusion_ratio": mean("tail_diffusion_ratio"),
                    "mean_unweighted_diffusion_fit_ratio": mean(
                        "unweighted_diffusion_fit_ratio"
                    ),
                    "mean_throughput_ratio": mean("throughput_ratio"),
                    "mean_completed_steps_ratio": mean("completed_steps_ratio"),
                    "mean_syntax_valid_rate_delta": mean("syntax_valid_rate_delta"),
                    "mean_length_match_rate_delta": mean("length_match_rate_delta"),
                },
                "seed_pairs": selected,
                "ineligibility_reason": "head-only negative control"
                if not prespecified_eligible
                else None,
            }
        )
    eligible = [item for item in decisions if item["eligible"]]
    eligible.sort(
        key=lambda item: (
            -item["aggregate"]["aggregate_development_exact_correct_delta"],
            -item["aggregate"]["positive_seed_count"],
            item["aggregate"]["mean_development_token_loss_delta"],
            item["aggregate"]["mean_tail_diffusion_ratio"],
            -item["aggregate"]["mean_throughput_ratio"],
            item["method_id"],
        )
    )
    advanced = []
    for item in eligible[:2]:
        item["advanced"] = True
        item["selection_rank"] = len(advanced) + 1
        advanced.append(
            {
                "selection_rank": item["selection_rank"],
                "method_id": item["method_id"],
                "method_slug": item["method_slug"],
                "id_only_rank_key": [
                    -item["aggregate"]["aggregate_development_exact_correct_delta"],
                    -item["aggregate"]["positive_seed_count"],
                    item["aggregate"]["mean_development_token_loss_delta"],
                    item["aggregate"]["mean_tail_diffusion_ratio"],
                    -item["aggregate"]["mean_throughput_ratio"],
                    item["method_id"],
                ],
            }
        )
    decisions.sort(key=lambda item: METHOD_IDS.index(item["method_id"]))
    return {
        "schema_version": 1,
        "stage": "objective-routing-stage1",
        "status": "completed",
        "selection_status": "advance" if advanced else "stop",
        "task_coverage": "28/28",
        "pair_coverage": "14/14",
        "method_coverage": "7/7",
        "method_decisions": decisions,
        "eligible_method_count": len(eligible),
        "advanced": advanced,
        "advanced_count": len(advanced),
        "maximum_advanced_methods": 2,
        "head_only_negative_control_method": "M3",
        "head_only_negative_control_advanced": False,
        "prespecified_gates": gates,
        "prespecified_selection": spec["selection"],
        "development_partition_attestation_sha256": sha256(partition_path),
        "tasks_sha256": sha256(task_path),
        "official_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
        "base_source_sha256": "884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f",
        "optimizer": "A1 fused AdamW lr=6e-4",
        "evaluation_partition": "frozen 100-example development ID only",
        "confirmation_files_materialized": 0,
        "confirmation_examples_accessed": 0,
        "ood_files_materialized": 0,
        "ood_examples_accessed": 0,
        "confirmation_job_materialized": False,
        "confirmation_job_launched": False,
        "hosted_submission_created": False,
        "hosted_job_launched": False,
        "selection_rule": "Pass every frozen development paired gate; exclude M3; rank prespecified eligible methods; select at most two.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(args.run_root).resolve()
    result = analyze(root, spec_path=args.spec)
    output = args.output or root / "analysis/objective-routing-stage1-selection.json"
    atomic_json(output, result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
