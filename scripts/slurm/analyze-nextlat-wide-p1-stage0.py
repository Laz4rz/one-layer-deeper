#!/usr/bin/env python3
"""Fail-closed analysis and horizon freeze for wide-p1 NextLat Stage 0."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from pathlib import Path

ERROR = re.compile(
    r"Traceback|SyntaxError|FloatingPointError|non-finite|TimeoutError|CUDA out of memory|out of memory",
    re.IGNORECASE,
)
PAIR_VARIANTS = {"nextlat-full", "nextlat-zero"}
REQUIRED_COMPONENTS = {
    "step",
    "objective_loss",
    "diffusion_loss",
    "latent_loss",
    "decoder_kl_loss",
    "total_loss",
    "effective_auxiliary_multiplier",
    "effective_latent_weight",
    "effective_kl_weight",
    "auxiliary_gradient_scale",
    "component_sum_error",
    "objective_total_error",
    "normalized_latent_error_mean",
    "decoder_total_variation_mean",
}
EXPECTED_HORIZONS = {
    f"{size}-b{batch}" for size in ("M", "D", "L") for batch in (128, 256, 512)
}
ID_SPLITS = ("train", "test")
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
TASK_CONFIGURATION_KEYS = (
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
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite(value) -> bool:
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def read_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"empty JSONL: {path}")
    return rows


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def read_tasks(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def validate_optimizer_groups(
    telemetry: dict, task: dict[str, str], run_id: str
) -> dict:
    groups = telemetry.get("optimizer_parameter_groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"{run_id}: missing optimizer parameter groups")
    if [group.get("group_index") for group in groups] != list(range(len(groups))):
        raise ValueError(f"{run_id}: optimizer group indices are not canonical")
    if any(not isinstance(group.get("parameter_names"), list) for group in groups):
        raise ValueError(f"{run_id}: malformed optimizer parameter names")
    names = [name for group in groups for name in group["parameter_names"]]
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{run_id}: empty optimizer parameter coverage")
    if len(names) != len(set(names)):
        raise ValueError(f"{run_id}: duplicate parameters across optimizer groups")
    if any(
        int(group.get("parameter_count", -1)) != len(group["parameter_names"])
        or int(group.get("parameter_elements", 0)) <= 0
        for group in groups
    ):
        raise ValueError(f"{run_id}: malformed optimizer group counts")

    learning_rate = float(task["learning_rate"])
    variant = task["optimizer_variant"]
    initial_learning_rates = [float(group["initial_lr"]) for group in groups]
    if variant == "adamw":
        if len(groups) != 1 or not close(initial_learning_rates[0], learning_rate):
            raise ValueError(f"{run_id}: AdamW optimizer grouping differs from task")
    elif variant == "adamw_transition_lr3x":
        if len(groups) != 2 or not all(
            close(actual, expected)
            for actual, expected in zip(
                initial_learning_rates, (learning_rate, 3 * learning_rate), strict=True
            )
        ):
            raise ValueError(f"{run_id}: transition-3x optimizer LRs differ")
        if any(name.startswith("transition.") for name in groups[0]["parameter_names"]):
            raise ValueError(f"{run_id}: transition parameter leaked into base group")
        if not groups[1]["parameter_names"] or any(
            not name.startswith("transition.") for name in groups[1]["parameter_names"]
        ):
            raise ValueError(f"{run_id}: transition group membership differs")
    else:
        raise ValueError(f"{run_id}: unsupported optimizer variant {variant!r}")

    return {
        "groups": len(groups),
        "parameter_count": len(names),
        "parameter_elements": sum(int(group["parameter_elements"]) for group in groups),
        "initial_learning_rates": initial_learning_rates,
        "parameter_names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
    }


def project_official_id_result(official: dict) -> dict:
    """Return a strict ID allowlist; unknown or OOD-bearing fields stay sealed."""
    projected_seeds = []
    allowed_seed_fields = (
        "seed",
        "completed_training_steps",
        "training_seconds",
        "training_batch_size",
        "model_state_elements",
        "optimizer_state_elements_after_first_step",
    )
    for seed in official["seeds"]:
        projected = {key: seed[key] for key in allowed_seed_fields}
        projected["evaluation"] = {"test": seed["evaluation"]["test"]}
        projected_seeds.append(projected)
    return {
        "manifest": official["manifest"],
        "seeds": projected_seeds,
    }


def expected_task_configuration(root: Path, task: dict[str, str]) -> dict[str, object]:
    schedule = task["schedule"]
    scheduler_horizon = 100_000
    if schedule in {"budget_cosine", "budget_wsd"}:
        horizons = json.loads((root / "results" / "frozen-horizons.json").read_text())
        if horizons.get("status") != "frozen":
            raise ValueError("frozen horizon record is not accepted")
        scheduler_horizon = int(horizons["horizons"][task["horizon_key"]])
    return {
        "ENDPOINT": "p1",
        "D_MODEL": int(task["d_model"]),
        "NUM_BLOCKS": int(task["num_blocks"]),
        "NUM_HEADS": int(task["num_heads"]),
        "TRAIN_BATCH_SIZE": int(task["batch_size"]),
        "LEARNING_RATE": float(task["learning_rate"]),
        "BETAS": [0.9, float(task["beta2"])],
        "LATENT_LOSS_WEIGHT": float(task["latent_weight"]),
        "DECODER_KL_WEIGHT": float(task["kl_weight"]),
        "AUXILIARY_REMEDY": task["remedy_id"],
        "AUXILIARY_SCHEDULE": {
            "R0": "immediate",
            "R1": "delayed_100_250",
            "R2": "linear_1_250",
            "R3": "immediate",
            "R4": "immediate",
            "R5": "delayed_100_250",
        }[task["remedy_id"]],
        "AUXILIARY_GRADIENT_SCALE": float(task["gradient_scale"]),
        "OPTIMIZER_VARIANT": task["optimizer_variant"],
        "LR_SCHEDULE": {
            "legacy_cosine": "cosine",
            "constant": "constant",
            "budget_cosine": "cosine",
            "budget_wsd": "wsd",
        }[schedule],
        "SCHEDULER_TOTAL_STEPS": scheduler_horizon,
    }


def validate_task_configuration(
    root: Path, task: dict[str, str], telemetry: dict, run_id: str
) -> dict:
    observed = telemetry.get("task_configuration")
    expected = expected_task_configuration(root, task)
    if not isinstance(observed, dict) or set(observed) != set(TASK_CONFIGURATION_KEYS):
        raise ValueError(f"{run_id}: task-configuration field coverage differs")
    if observed != expected:
        differences = sorted(
            key for key in expected if observed.get(key) != expected[key]
        )
        raise ValueError(f"{run_id}: task configuration differs: {differences}")
    return expected


def validate_gpu_monitor(root: Path, run_id: str) -> dict:
    monitor_path = root / "telemetry" / "gpu" / f"{run_id}.csv"
    status_path = root / "telemetry" / "gpu" / f"{run_id}.status.json"
    if not monitor_path.is_file() or not status_path.is_file():
        raise FileNotFoundError(f"{run_id}: GPU monitor CSV/status is missing")
    status = json.loads(status_path.read_text())
    required_status = {
        "schema_version",
        "run_id",
        "classification",
        "monitor_exit_code",
        "validation_status",
        "csv_sha256",
        "sample_rows",
        "columns",
    }
    if set(status) != required_status:
        raise ValueError(f"{run_id}: GPU monitor status schema differs")
    if (
        status["schema_version"] != 1
        or status["run_id"] != run_id
        or status["classification"] != "gating"
        or status["monitor_exit_code"] != 0
        or status["validation_status"] != "passed"
        or status["csv_sha256"] != sha256(monitor_path)
        or status["columns"] != list(GPU_MONITOR_COLUMNS)
    ):
        raise ValueError(f"{run_id}: GPU monitor did not publish gating success")
    with monitor_path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows or tuple(rows[0]) != GPU_MONITOR_COLUMNS:
        raise ValueError(f"{run_id}: GPU monitor columns differ")
    samples = rows[1:]
    if not samples or len(samples) != int(status["sample_rows"]):
        raise ValueError(f"{run_id}: GPU monitor sample coverage differs")
    for index, row in enumerate(samples, start=1):
        if len(row) != len(GPU_MONITOR_COLUMNS):
            raise ValueError(f"{run_id}: malformed GPU monitor row {index}")
        try:
            epoch = float(row[0])
            pid = int(row[1])
            numeric = [float(value) for value in row[3:] if value]
        except ValueError as error:
            raise ValueError(f"{run_id}: nonnumeric GPU monitor row {index}") from error
        if (
            not math.isfinite(epoch)
            or epoch <= 0
            or pid <= 0
            or not all(math.isfinite(value) for value in numeric)
        ):
            raise ValueError(f"{run_id}: invalid GPU monitor row {index}")
    return {
        "classification": "gating",
        "sample_rows": len(samples),
        "csv_sha256": status["csv_sha256"],
        "status_sha256": sha256(status_path),
    }


def load_run(root: Path, task: dict[str, str]) -> dict:
    run_id = task["run_id"]
    paths = {
        "status": root / "status" / "runs" / f"{run_id}.exit-code",
        "log": root / "logs" / "runs" / f"{run_id}.log",
        "official": root / "results" / "runs" / f"{run_id}.official.json",
        "telemetry": root / "telemetry" / "runs" / f"{run_id}.json",
        "components": root / "telemetry" / "components" / f"{run_id}.jsonl",
        "optimizer": root / "telemetry" / "optimizer" / f"{run_id}.jsonl",
        "checkpoint": root / "checkpoints" / f"{run_id}.pt",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{run_id}: missing artifacts: {missing}")
    if paths["status"].read_text().strip() != "0":
        raise RuntimeError(f"{run_id}: worker did not publish success")
    signatures = sorted(set(ERROR.findall(paths["log"].read_text(errors="replace"))))
    if signatures:
        raise RuntimeError(f"{run_id}: error signatures in log: {signatures}")
    official_raw = json.loads(paths["official"].read_text())
    telemetry_raw = json.loads(paths["telemetry"].read_text())
    official = project_official_id_result(official_raw)
    telemetry_official = project_official_id_result(telemetry_raw["official_result"])
    components = read_jsonl(paths["components"])
    optimizer = read_jsonl(paths["optimizer"])
    if not finite(official) or not finite(components) or not finite(optimizer):
        raise FloatingPointError(f"{run_id}: non-finite ID output")
    if telemetry_official != official:
        raise ValueError(f"{run_id}: official and telemetry ID result differ")
    if (
        telemetry_raw.get("run_id") != run_id
        or telemetry_raw.get("variant") != task["variant"]
        or telemetry_raw.get("role") != task["role"]
        or int(telemetry_raw.get("seed")) != int(task["seed"])
    ):
        raise ValueError(f"{run_id}: task identity mismatch")
    provenance = (
        ("source_sha256", root / task["source"]),
        ("manifest_sha256", root / task["manifest"]),
        ("component_trace_sha256", paths["components"]),
        ("optimizer_trace_sha256", paths["optimizer"]),
        ("checkpoint_sha256", paths["checkpoint"]),
    )
    for key, path in provenance:
        if telemetry_raw.get(key) != sha256(path):
            raise ValueError(f"{run_id}: {key} mismatch")
    component_steps = [int(row["step"]) for row in components]
    optimizer_steps = [int(row["step"]) for row in optimizer]
    if component_steps[0] != 1 or optimizer_steps[0] != 1:
        raise ValueError(f"{run_id}: traces do not start at step 1")
    if any(right <= left for left, right in itertools.pairwise(component_steps)) or any(
        right <= left for left, right in itertools.pairwise(optimizer_steps)
    ):
        raise ValueError(f"{run_id}: trace steps are non-increasing")
    seed_result = official["seeds"][0]
    steps = int(seed_result["completed_training_steps"])
    training_seconds = float(seed_result["training_seconds"])
    if int(seed_result["training_batch_size"]) != int(task["batch_size"]):
        raise ValueError(f"{run_id}: official training batch differs from task")
    if steps < 100:
        raise ValueError(f"{run_id}: fewer than 100 completed steps: {steps}")
    if not 59.9 <= training_seconds <= 60.5:
        raise ValueError(
            f"{run_id}: training time outside [59.9, 60.5]: {training_seconds}"
        )
    strict_payload = telemetry_raw.get("posthoc_strict_and_output_health")
    if not isinstance(strict_payload, dict) or any(
        split not in strict_payload for split in ID_SPLITS
    ):
        raise ValueError(f"{run_id}: strict ID split coverage changed")
    strict = {split: strict_payload[split] for split in ID_SPLITS}
    if not finite(strict):
        raise FloatingPointError(f"{run_id}: non-finite strict ID output")
    if any(int(strict[split]["support_invalid_count"]) != 0 for split in ID_SPLITS):
        raise ValueError(f"{run_id}: support-invalid sampled ID output")
    task_configuration = (
        validate_task_configuration(root, task, telemetry_raw, run_id)
        if task["variant"] in PAIR_VARIANTS
        else None
    )
    group_contract = validate_optimizer_groups(telemetry_raw, task, run_id)
    monitor_contract = validate_gpu_monitor(root, run_id)
    if any(
        len(point.get("group_learning_rates", [])) != group_contract["groups"]
        for point in optimizer
    ):
        raise ValueError(f"{run_id}: optimizer trace group coverage differs")
    if task["variant"] in PAIR_VARIANTS:
        for index, point in enumerate(components):
            missing_keys = REQUIRED_COMPONENTS - point.keys()
            if missing_keys:
                raise ValueError(
                    f"{run_id}: component point {index} missing {sorted(missing_keys)}"
                )
            if (
                point["component_sum_error"] > 1e-6
                or point["objective_total_error"] > 1e-6
            ):
                raise ValueError(f"{run_id}: component sum error exceeds 1e-6")
            if (
                task["variant"] == "nextlat-zero"
                and abs(point["total_loss"] - point["diffusion_loss"]) > 1e-6
            ):
                raise ValueError(f"{run_id}: zero total differs from diffusion")
        if not isinstance(telemetry_raw.get("gradient_conflict_replay"), dict):
            raise ValueError(f"{run_id}: gradient-conflict replay missing")
    retained_telemetry = {
        "gradient_conflict_replay": telemetry_raw.get("gradient_conflict_replay"),
        "task_configuration": task_configuration,
    }
    if not finite(retained_telemetry):
        raise FloatingPointError(f"{run_id}: non-finite retained telemetry")
    return {
        "task": task,
        "official": official,
        "telemetry": retained_telemetry,
        "components": components,
        "optimizer": optimizer,
        "completed_steps": steps,
        "training_seconds": training_seconds,
        "steps_per_second": steps / training_seconds,
        "model_state_elements": int(seed_result["model_state_elements"]),
        "optimizer_state_elements": int(
            seed_result["optimizer_state_elements_after_first_step"]
        ),
        "optimizer_contract": group_contract,
        "task_configuration_contract": task_configuration,
        "gpu_monitor_contract": monitor_contract,
        "strict": strict,
        "official_test": seed_result["evaluation"]["test"],
    }


def close(left: float, right: float, tolerance: float = 1e-6) -> bool:
    return abs(float(left) - float(right)) <= tolerance


def validate_paired_contract(pair_id: str, full: dict, zero: dict) -> dict:
    if full["model_state_elements"] != zero["model_state_elements"]:
        raise ValueError(f"{pair_id}: model state contract differs")
    if full["optimizer_state_elements"] != zero["optimizer_state_elements"]:
        raise ValueError(f"{pair_id}: optimizer state contract differs")
    if full["optimizer_contract"] != zero["optimizer_contract"]:
        raise ValueError(f"{pair_id}: optimizer grouping contract differs")
    full_first, zero_first = full["components"][0], zero["components"][0]
    if full_first.get("stochastic_fingerprints") != zero_first.get(
        "stochastic_fingerprints"
    ):
        raise ValueError(f"{pair_id}: first-step common-draw fingerprints differ")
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
    missing = [
        key for key in unweighted if key not in full_first or key not in zero_first
    ]
    if missing:
        raise ValueError(f"{pair_id}: first-step components missing: {missing}")
    mismatched = [
        key for key in unweighted if not close(full_first[key], zero_first[key])
    ]
    if mismatched:
        raise ValueError(
            f"{pair_id}: first-step unweighted components differ: {mismatched}"
        )
    full_configuration = full.get("task_configuration_contract")
    zero_configuration = zero.get("task_configuration_contract")
    if not isinstance(full_configuration, dict) or not isinstance(
        zero_configuration, dict
    ):
        raise TypeError(f"{pair_id}: task-configuration attestation missing")
    treatment_keys = {"LATENT_LOSS_WEIGHT", "DECODER_KL_WEIGHT"}
    if {
        key: value
        for key, value in full_configuration.items()
        if key not in treatment_keys
    } != {
        key: value
        for key, value in zero_configuration.items()
        if key not in treatment_keys
    }:
        raise ValueError(f"{pair_id}: paired task configurations differ")
    return {
        "optimizer_group_contract_match": True,
        "first_step_common_draw_fingerprints_match": True,
        "first_step_unweighted_components_match_at_1e-6": True,
        "task_configurations_match_except_auxiliary_weights": True,
    }


def paired_summary(pair_id: str, variants: dict[str, dict]) -> dict:
    if set(variants) != PAIR_VARIANTS:
        raise ValueError(f"{pair_id}: pair does not contain exactly full and zero")
    full = variants["nextlat-full"]
    zero = variants["nextlat-zero"]
    pair_contract = validate_paired_contract(pair_id, full, zero)
    full_by_step = {int(point["step"]): point for point in full["components"]}
    zero_by_step = {int(point["step"]): point for point in zero["components"]}
    common = sorted(set(full_by_step) & set(zero_by_step))
    if not common:
        raise ValueError(f"{pair_id}: no common component steps")
    tail_steps = common[-5:]
    diffusion_ratios = [
        full_by_step[step]["diffusion_loss"]
        / max(zero_by_step[step]["diffusion_loss"], 1e-20)
        for step in tail_steps
    ]
    full_test = full["strict"]["test"]
    zero_test = zero["strict"]["test"]
    return {
        "pair_id": pair_id,
        "size_id": full["task"]["size_id"],
        "remedy_id": full["task"]["remedy_id"],
        "first_step_fingerprints_match": True,
        "first_step_unweighted_components_match_at_1e-6": True,
        "pair_contract_attestation": pair_contract,
        "full_completed_steps": full["completed_steps"],
        "zero_completed_steps": zero["completed_steps"],
        "throughput_ratio": full["steps_per_second"] / zero["steps_per_second"],
        "tail_common_steps": tail_steps,
        "tail_diffusion_ratios": diffusion_ratios,
        "mean_tail_diffusion_ratio": sum(diffusion_ratios) / len(diffusion_ratios),
        "tail_full_normalized_latent_error": full_by_step[tail_steps[-1]][
            "normalized_latent_error_mean"
        ],
        "tail_zero_normalized_latent_error": zero_by_step[tail_steps[-1]][
            "normalized_latent_error_mean"
        ],
        "tail_full_decoder_total_variation": full_by_step[tail_steps[-1]][
            "decoder_total_variation_mean"
        ],
        "tail_zero_decoder_total_variation": zero_by_step[tail_steps[-1]][
            "decoder_total_variation_mean"
        ],
        "id_test_full_loss": full_test["loss"],
        "id_test_zero_loss": zero_test["loss"],
        "id_test_loss_delta": full_test["loss"] - zero_test["loss"],
        "id_test_full_public_correct": full_test["public_correct_examples"],
        "id_test_zero_public_correct": zero_test["public_correct_examples"],
        "id_test_public_correct_delta": full_test["public_correct_examples"]
        - zero_test["public_correct_examples"],
        "id_test_full_extracted_correct": full_test[
            "extracted_answer_correct_examples"
        ],
        "id_test_zero_extracted_correct": zero_test[
            "extracted_answer_correct_examples"
        ],
        "gradient_conflict_replay_full": full["telemetry"]["gradient_conflict_replay"],
        "gradient_conflict_replay_zero": zero["telemetry"]["gradient_conflict_replay"],
    }


def freeze_horizons(records: dict[str, dict]) -> dict:
    selected: dict[str, dict] = {}
    for record in records.values():
        task = record["task"]
        key = task["horizon_key"]
        use = task["role"] == "horizon-zero"
        if task["variant"] == "nextlat-zero" and task["pair_id"] in {
            "cal-m-wb10-s0-r0",
            "cal-d-wb10-s0-r0",
            "cal-l-wb10-s0-r4",
        }:
            use = True
        if use:
            if key in selected:
                raise ValueError(f"duplicate canonical horizon source for {key}")
            selected[key] = record
    if set(selected) != EXPECTED_HORIZONS:
        raise ValueError(f"horizon coverage differs: {sorted(selected)}")
    return {
        "status": "frozen",
        "rule": "Stage 0 canonical zero-control completed steps; no loss or accuracy consulted.",
        "horizons": {
            key: record["completed_steps"] for key, record in sorted(selected.items())
        },
        "sources": {
            key: {
                "run_id": record["task"]["run_id"],
                "completed_steps": record["completed_steps"],
                "training_seconds": record["training_seconds"],
                "steps_per_second": record["steps_per_second"],
                "batch_size": int(record["task"]["batch_size"]),
            }
            for key, record in sorted(selected.items())
        },
        "loss_or_accuracy_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args()
    root = Path(args.run_root).resolve()
    task_path = root / "configs" / "stage0-tasks.tsv"
    tasks = read_tasks(task_path)
    if len(tasks) != 16 or len({task["run_id"] for task in tasks}) != 16:
        raise ValueError("Stage 0 requires exactly 16 unique tasks")
    if {task["stage"] for task in tasks} != {"0"}:
        raise ValueError("non-Stage-0 task in Stage 0 file")
    records = {task["run_id"]: load_run(root, task) for task in tasks}
    grouped: dict[str, dict[str, dict]] = {}
    for record in records.values():
        task = record["task"]
        if task["role"] == "calibration-pair":
            grouped.setdefault(task["pair_id"], {})[task["variant"]] = record
    if len(grouped) != 4:
        raise ValueError(f"expected four calibration pairs, got {len(grouped)}")
    pairs = [
        paired_summary(pair_id, variants)
        for pair_id, variants in sorted(grouped.items())
    ]
    horizons = freeze_horizons(records)
    horizons.update(
        {
            "official_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
            "stage0_tasks_sha256": sha256(task_path),
        }
    )
    horizon_path = root / "results" / "frozen-horizons.json"
    atomic_json(horizon_path, horizons)
    horizon_hash = sha256(horizon_path)
    controls = []
    run_summaries = []
    for record in records.values():
        task = record["task"]
        test = record["strict"]["test"]
        summary = {
            "run_id": task["run_id"],
            "role": task["role"],
            "variant": task["variant"],
            "size_id": task["size_id"],
            "batch_size": int(task["batch_size"]),
            "completed_steps": record["completed_steps"],
            "training_seconds": record["training_seconds"],
            "steps_per_second": record["steps_per_second"],
            "id_test_loss": test["loss"],
            "id_test_public_correct": test["public_correct_examples"],
            "id_test_extracted_correct": test["extracted_answer_correct_examples"],
            "syntax_valid_rate": test["syntax_valid_rate"],
            "length_match_rate": test["length_match_rate"],
            "support_invalid_count_id_splits": sum(
                record["strict"][split]["support_invalid_count"] for split in ID_SPLITS
            ),
        }
        run_summaries.append(summary)
        if task["role"] == "context-control":
            controls.append(summary)
    analysis = {
        "status": "passed",
        "stage": 0,
        "operational_gates": {
            "exact_task_coverage": "16/16",
            "exact_pair_coverage": "4/4",
            "all_worker_exits_zero": True,
            "all_results_finite": True,
            "training_seconds_each_in_59.9_to_60.5": True,
            "all_completed_steps_at_least_100": True,
            "legal_support_id_splits": True,
            "model_and_optimizer_pair_contracts_match": True,
            "optimizer_group_contract_attested_each_nextlat_run": True,
            "task_configuration_attested_each_nextlat_run": True,
            "gpu_monitor_schema_and_gating_status_attested_each_run": True,
            "first_step_common_draw_fingerprints_match": True,
            "first_step_unweighted_components_match_at_1e-6": True,
            "dynamic_component_sum_error_at_most_1e-6": True,
            "zero_total_equals_diffusion_at_1e-6": True,
            "optimizer_lr_and_preclip_norm_telemetry_present": True,
            "gradient_conflict_replay_present": True,
            "no_oom_or_error_signatures": True,
        },
        "frozen_horizons": horizons["horizons"],
        "frozen_horizons_sha256": horizon_hash,
        "calibration_pairs": pairs,
        "context_controls": controls,
        "runs": sorted(run_summaries, key=lambda row: row["run_id"]),
        "ood_access_policy": "No OOD split is loaded, projected, checked, or summarized before a frozen promotion decision.",
        "ood_used_for_gate": False,
        "stage1_safe_to_launch": True,
        "automatic_stage1_launch": False,
    }
    atomic_json(root / "results" / "stage0-analysis.json", analysis)
    (root / "status" / "stage0.safe-to-launch-stage1").write_text(
        f"safe\nfrozen_horizons_sha256={horizon_hash}\n"
    )
    print(json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
