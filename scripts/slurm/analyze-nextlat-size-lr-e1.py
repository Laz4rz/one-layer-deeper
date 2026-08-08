#!/usr/bin/env python3
"""Select and summarize the paired NextLat size/LR E1 campaign."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
from pathlib import Path

ERROR_PATTERN = re.compile(
    r"Traceback|SyntaxError|FloatingPointError|non-finite|TimeoutError|CUDA out of memory",
    re.IGNORECASE,
)


EXPECTED_SCREEN_PAIRS = 12
REPLICATION_SEEDS = (101, 211, 307, 401)
REPLICATION_VARIANTS = ("nextlat-full", "nextlat-zero")
REQUIRED_NEXTLAT_COMPONENT_KEYS = frozenset(
    {
        "step",
        "wrapper_elapsed_seconds",
        "objective_loss",
        "diffusion_loss",
        "latent_loss",
        "decoder_kl_loss",
        "total_loss",
        "target_reset_count",
        "source_reset_count",
        "target_latent_rms_mean",
        "predicted_latent_rms_mean",
        "target_delta_rms_mean",
        "predicted_delta_rms_mean",
        "normalized_latent_error_mean",
        "latent_cosine_mean",
        "teacher_entropy_mean",
        "student_entropy_mean",
        "decoder_total_variation_mean",
        "top1_agreement_mean",
        "time_mean",
        "target_time_mean",
        "generation_token_count",
        "reset_union_count",
        "reset_union_rate",
    }
)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256_manifest(path: Path) -> int:
    verified = 0
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            expected, raw_path = line.split(maxsplit=1)
        except ValueError as error:
            raise ValueError(
                f"malformed SHA-256 manifest line {path}:{line_number}"
            ) from error
        artifact = Path(raw_path.strip())
        if not artifact.is_file():
            raise FileNotFoundError(f"manifest artifact is missing: {artifact}")
        actual = sha256(artifact)
        if actual != expected:
            raise ValueError(
                f"manifest hash mismatch for {artifact}: {actual} != {expected}"
            )
        verified += 1
    if not verified:
        raise ValueError(f"SHA-256 manifest is empty: {path}")
    return verified


def all_finite(value) -> bool:
    if isinstance(value, dict):
        return all(all_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(all_finite(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def read_tasks(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def monitor_summary(path: Path) -> dict:
    maxima = {
        "process_memory_mib": None,
        "gpu_memory_used_mib": None,
        "gpu_util_percent": None,
        "power_watts": None,
    }
    samples = 0
    if not path.exists():
        return {**maxima, "samples": 0}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            samples += 1
            for key, current_maximum in maxima.items():
                try:
                    value = float(row[key])
                except (KeyError, TypeError, ValueError):
                    continue
                maxima[key] = (
                    value if current_maximum is None else max(current_maximum, value)
                )
    return {**maxima, "samples": samples}


def training_trace(result: dict) -> list[dict]:
    return [
        item
        for item in result.get("structured_metrics", [])
        if item.get("type") == "train"
    ]


def load_component_trace(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def component_endpoint(trace: list[dict]) -> dict | None:
    if not trace:
        return None
    keys = (
        "step",
        "objective_loss",
        "diffusion_loss",
        "latent_loss",
        "decoder_kl_loss",
        "total_loss",
        "normalized_latent_error_mean",
        "latent_cosine_mean",
        "decoder_total_variation_mean",
        "top1_agreement_mean",
        "target_latent_rms_mean",
        "predicted_latent_rms_mean",
        "target_delta_rms_mean",
        "predicted_delta_rms_mean",
    )
    return {key: trace[-1][key] for key in keys if key in trace[-1]}


def invalid_record(base: dict, message: str) -> dict:
    return {
        **base,
        "diverged": True,
        "error_signatures": [*base["error_signatures"], message],
    }


def load_run(root: Path, task: dict[str, str]) -> dict:
    run_id = task["run_id"]
    status_path = root / "status" / "runs" / f"{run_id}.exit-code"
    log_path = root / "logs" / "runs" / f"{run_id}.log"
    status = int(status_path.read_text().strip()) if status_path.exists() else None
    errors = (
        ERROR_PATTERN.findall(log_path.read_text(errors="replace"))
        if log_path.exists()
        else []
    )
    base = {
        "run_id": run_id,
        "task": task,
        "status": status,
        "error_signatures": sorted(set(errors)),
        "diverged": status not in (0,) or bool(errors),
    }
    if status != 0:
        return base

    official_path = root / "results" / "runs" / f"{run_id}.official.json"
    telemetry_path = root / "telemetry" / "runs" / f"{run_id}.json"
    component_path = root / "telemetry" / "components" / f"{run_id}.jsonl"
    checkpoint_path = root / "checkpoints" / f"{run_id}.pt"
    required_paths = (official_path, telemetry_path, component_path, checkpoint_path)
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        return invalid_record(
            base, f"missing result/telemetry artifacts: {missing_paths}"
        )

    official = json.loads(official_path.read_text())
    telemetry = json.loads(telemetry_path.read_text())
    trace = load_component_trace(component_path)
    required_telemetry = {
        "run_id",
        "role",
        "variant",
        "seed",
        "official_result",
        "posthoc_strict_and_output_health",
        "source_sha256",
        "manifest_sha256",
        "component_trace_sha256",
        "checkpoint_sha256",
        "torch_peak_memory_allocated_bytes",
        "torch_peak_memory_reserved_bytes",
    }
    missing_telemetry = sorted(required_telemetry - telemetry.keys())
    if missing_telemetry:
        return invalid_record(base, f"missing telemetry keys: {missing_telemetry}")
    if not trace:
        return invalid_record(base, "empty component telemetry")
    if official != telemetry["official_result"]:
        return invalid_record(base, "official result mismatch")
    if not all_finite(official) or not all_finite(telemetry) or not all_finite(trace):
        return invalid_record(base, "non-finite result")
    if (
        telemetry["run_id"] != run_id
        or telemetry["role"] != task["role"]
        or telemetry["variant"] != task["variant"]
        or int(telemetry["seed"]) != int(task["seed"])
    ):
        return invalid_record(base, "telemetry task identity mismatch")

    steps = [int(item.get("step", -1)) for item in trace]
    if steps[0] != 1 or any(right <= left for left, right in itertools.pairwise(steps)):
        return invalid_record(
            base, "component telemetry steps are missing or non-increasing"
        )
    if task["variant"] in REPLICATION_VARIANTS:
        for index, item in enumerate(trace):
            missing = sorted(REQUIRED_NEXTLAT_COMPONENT_KEYS - item.keys())
            if missing:
                return invalid_record(
                    base,
                    f"component telemetry point {index} missing keys: {missing}",
                )

    source_path = root / task["source"]
    manifest_path = root / task["manifest"]
    if not source_path.is_file() or not manifest_path.is_file():
        return invalid_record(base, "missing source or runtime manifest")
    if telemetry["source_sha256"] != sha256(source_path) or telemetry[
        "manifest_sha256"
    ] != sha256(manifest_path):
        return invalid_record(base, "provenance hash mismatch")
    if telemetry["component_trace_sha256"] != sha256(component_path):
        return invalid_record(base, "component trace hash mismatch")
    if telemetry["checkpoint_sha256"] != sha256(checkpoint_path):
        return invalid_record(base, "checkpoint hash mismatch")

    try:
        strict = telemetry["posthoc_strict_and_output_health"]
        if set(strict) != {"train", "test", "ood"}:
            raise KeyError("strict split coverage")
        seed_result = official["seeds"][0]
        completed_steps = int(seed_result["completed_training_steps"])
        seconds = float(seed_result["training_seconds"])
        batch_size = int(seed_result["training_batch_size"])
    except (IndexError, KeyError, TypeError, ValueError) as error:
        return invalid_record(base, f"malformed required telemetry: {error}")
    return {
        **base,
        "diverged": False,
        "official": {
            "mean_exact_accuracy": official["score"]["mean_exact_accuracy"],
            "mean_loss": official["score"]["mean_loss"],
            "test": seed_result["evaluation"]["test"],
            "ood": seed_result["evaluation"]["ood"],
            "final_train_objective": seed_result["final_train_loss"],
            "completed_steps": completed_steps,
            "training_seconds": seconds,
            "steps_per_second": completed_steps / seconds,
            "examples_per_second": completed_steps * batch_size / seconds,
            "model_state_elements": seed_result["model_state_elements"],
            "optimizer_state_elements": seed_result[
                "optimizer_state_elements_after_first_step"
            ],
            "evaluation_seconds": seed_result["evaluation_seconds"],
            "training_trace": training_trace(official),
        },
        "strict_train_test_ood": strict,
        "component_trace": str(component_path),
        "component_trace_sha256": sha256(component_path),
        "component_trace_points": len(trace),
        "component_first": trace[0],
        "component_endpoint": component_endpoint(trace),
        "torch_peak_memory_allocated_bytes": telemetry[
            "torch_peak_memory_allocated_bytes"
        ],
        "torch_peak_memory_reserved_bytes": telemetry[
            "torch_peak_memory_reserved_bytes"
        ],
        "gpu_monitor": monitor_summary(root / "telemetry" / "gpu" / f"{run_id}.csv"),
        "checkpoint": telemetry["checkpoint"],
        "checkpoint_sha256": telemetry["checkpoint_sha256"],
        "source_sha256": telemetry["source_sha256"],
        "manifest_sha256": telemetry["manifest_sha256"],
    }


def paired_screen(records: list[dict]) -> list[dict]:
    grouped: dict[str, dict[str, dict]] = {}
    for record in records:
        task = record["task"]
        if task["role"] != "screen":
            continue
        grouped.setdefault(task["pair_id"], {})[task["variant"]] = record
    pairs = []
    for pair_id, variants in sorted(grouped.items()):
        full = variants.get("nextlat-full")
        zero = variants.get("nextlat-zero")
        viable = bool(full and zero and not full["diverged"] and not zero["diverged"])
        item = {
            "pair_id": pair_id,
            "viable": viable,
            "full_run_id": full and full["run_id"],
            "zero_run_id": zero and zero["run_id"],
        }
        if viable:
            full_test = full["strict_train_test_ood"]["test"]
            zero_test = zero["strict_train_test_ood"]["test"]
            item.update(
                {
                    "size_id": full["task"]["size_id"],
                    "num_blocks": int(full["task"]["num_blocks"]),
                    "d_model": int(full["task"]["d_model"]),
                    "num_heads": int(full["task"]["num_heads"]),
                    "learning_rate": full["task"]["learning_rate"],
                    "id_test_full_public_correct": full_test["public_correct_examples"],
                    "id_test_zero_public_correct": zero_test["public_correct_examples"],
                    "id_test_delta_public_correct": full_test["public_correct_examples"]
                    - zero_test["public_correct_examples"],
                    "id_test_full_extracted_correct": full_test[
                        "extracted_answer_correct_examples"
                    ],
                    "id_test_zero_extracted_correct": zero_test[
                        "extracted_answer_correct_examples"
                    ],
                    "id_test_delta_extracted_correct": full_test[
                        "extracted_answer_correct_examples"
                    ]
                    - zero_test["extracted_answer_correct_examples"],
                    "id_test_full_loss": full_test["loss"],
                    "id_test_zero_loss": zero_test["loss"],
                    "id_test_delta_loss": full_test["loss"] - zero_test["loss"],
                    "full_model_state_elements": full["official"][
                        "model_state_elements"
                    ],
                    "zero_model_state_elements": zero["official"][
                        "model_state_elements"
                    ],
                }
            )
        pairs.append(item)
    return pairs


def selection_key(item: dict, grid_order: dict[str, int]):
    # Prespecified lexicographic ID-only rule. OOD fields are never referenced.
    return (
        item["id_test_delta_public_correct"],
        item["id_test_full_public_correct"],
        item["id_test_delta_extracted_correct"],
        item["id_test_full_extracted_correct"],
        -item["id_test_full_loss"],
        -grid_order[item["pair_id"]],
    )


def selection_evidence_sha256(candidates: list[dict]) -> str:
    payload = json.dumps(candidates, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text)
    temporary.replace(path)


def replication_tasks_for_pair(
    candidate_tasks: list[dict[str, str]], pair_id: str
) -> list[dict[str, str]]:
    expected_combinations = {
        (variant, str(seed))
        for variant in REPLICATION_VARIANTS
        for seed in REPLICATION_SEEDS
    }
    all_pair_ids = list(dict.fromkeys(task["pair_id"] for task in candidate_tasks))
    if len(candidate_tasks) != EXPECTED_SCREEN_PAIRS * len(expected_combinations):
        raise RuntimeError(
            f"expected {EXPECTED_SCREEN_PAIRS * len(expected_combinations)} replication "
            f"candidate tasks, got {len(candidate_tasks)}"
        )
    if len(all_pair_ids) != EXPECTED_SCREEN_PAIRS:
        raise RuntimeError(
            f"expected {EXPECTED_SCREEN_PAIRS} replication candidate pairs, "
            f"got {len(all_pair_ids)}"
        )
    for candidate_pair in all_pair_ids:
        tasks = [task for task in candidate_tasks if task["pair_id"] == candidate_pair]
        combinations = [(task["variant"], task["seed"]) for task in tasks]
        if (
            len(combinations) != len(expected_combinations)
            or set(combinations) != expected_combinations
            or len(combinations) != len(set(combinations))
            or any(task["role"] != "replication" for task in tasks)
        ):
            raise RuntimeError(
                f"replication candidate coverage is invalid for {candidate_pair}"
            )
    return [task for task in candidate_tasks if task["pair_id"] == pair_id]


def compute_selection(
    root: Path, records: list[dict]
) -> tuple[dict, list[dict[str, str]]]:
    candidates = paired_screen(records)
    viable = [item for item in candidates if item["viable"]]
    if len(candidates) != EXPECTED_SCREEN_PAIRS or len(viable) != EXPECTED_SCREEN_PAIRS:
        raise RuntimeError(
            f"selection requires exactly {EXPECTED_SCREEN_PAIRS}/{EXPECTED_SCREEN_PAIRS} "
            f"complete finite full/zero screen pairs; got {len(viable)}/{len(candidates)}"
        )
    candidate_tasks_path = root / "configs" / "replication-candidates.tsv"
    candidate_tasks = read_tasks(candidate_tasks_path)
    ordered_pair_ids = list(dict.fromkeys(task["pair_id"] for task in candidate_tasks))
    grid_order = {pair_id: index for index, pair_id in enumerate(ordered_pair_ids)}
    if set(grid_order) != {item["pair_id"] for item in candidates}:
        raise RuntimeError("screen and replication-candidate pair grids differ")
    ranking = sorted(
        viable,
        key=lambda item: selection_key(item, grid_order),
        reverse=True,
    )
    selected = ranking[0]
    selected_tasks = replication_tasks_for_pair(candidate_tasks, selected["pair_id"])
    output = {
        "status": "selected",
        "selection_rule": (
            "Lexicographically maximize on common-seed posthoc ID test only: "
            "(full-zero public exact correct, full public exact correct, "
            "full-zero extracted-answer exact correct, full extracted-answer exact correct, "
            "negative full sampled-token loss, negative prespecified grid order). OOD is excluded."
        ),
        "selected_pair": selected,
        "id_only_ranking": ranking,
        "viable_pairs": len(viable),
        "total_pairs": len(candidates),
        "selection_evidence_sha256": selection_evidence_sha256(candidates),
        "screen_tasks_sha256": sha256(root / "configs" / "screen-tasks.tsv"),
        "replication_candidates_sha256": sha256(candidate_tasks_path),
        "selection_fields": [
            "id_test_delta_public_correct",
            "id_test_full_public_correct",
            "id_test_delta_extracted_correct",
            "id_test_full_extracted_correct",
            "id_test_full_loss",
            "prespecified_grid_order",
        ],
        "ood_used_for_selection": False,
    }
    return output, selected_tasks


def replication_coverage(tasks: list[dict[str, str]]) -> dict:
    return {
        "task_count": len(tasks),
        "pair_ids": sorted({task["pair_id"] for task in tasks}),
        "variants": sorted({task["variant"] for task in tasks}),
        "seeds": sorted({int(task["seed"]) for task in tasks}),
        "unique_variant_seed_combinations": len(
            {(task["variant"], task["seed"]) for task in tasks}
        ),
    }


def validate_replication_tasks(
    root: Path,
    selected_tasks: list[dict[str, str]],
    stored_selection: dict | None = None,
) -> tuple[list[dict[str, str]], str]:
    replication_path = root / "results" / "replication-tasks.tsv"
    actual_tasks = read_tasks(replication_path)
    if actual_tasks != selected_tasks:
        raise RuntimeError(
            "replication tasks do not exactly match the recomputed ID-selected pair"
        )
    coverage = replication_coverage(actual_tasks)
    if (
        coverage["task_count"] != 8
        or coverage["unique_variant_seed_combinations"] != 8
        or coverage["variants"] != sorted(REPLICATION_VARIANTS)
        or coverage["seeds"] != list(REPLICATION_SEEDS)
        or len(coverage["pair_ids"]) != 1
    ):
        raise RuntimeError(f"invalid replication coverage: {coverage}")
    task_hash = sha256(replication_path)
    stored_hash = (stored_selection or {}).get("replication_tasks_sha256")
    if stored_hash is not None and stored_hash != task_hash:
        raise RuntimeError("replication task hash differs from selection record")
    return actual_tasks, task_hash


def write_selection(root: Path, records: list[dict]) -> dict:
    output, selected_tasks = compute_selection(root, records)
    candidate_tasks = read_tasks(root / "configs" / "replication-candidates.tsv")
    replication_path = root / "results" / "replication-tasks.tsv"
    temporary = replication_path.with_name(f".{replication_path.name}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=candidate_tasks[0].keys(),
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(selected_tasks)
    temporary.replace(replication_path)
    actual_tasks, task_hash = validate_replication_tasks(root, selected_tasks)
    output.update(
        {
            "replication_tasks": str(replication_path),
            "replication_tasks_sha256": task_hash,
            "replication_coverage": replication_coverage(actual_tasks),
            "selection_attestation": {
                "status": "passed",
                "id_only_selection_recomputed": True,
                "exact_screen_pair_coverage": "12/12",
                "replication_task_hash_verified": True,
            },
        }
    )
    atomic_write_text(
        root / "results" / "selection.json",
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    return output


def attest_selection(
    root: Path, records: list[dict], stored_selection: dict
) -> tuple[dict, list[dict[str, str]]]:
    recomputed, selected_tasks = compute_selection(root, records)
    core_keys = (
        "selection_rule",
        "selected_pair",
        "id_only_ranking",
        "viable_pairs",
        "total_pairs",
    )
    mismatches = [
        key for key in core_keys if stored_selection.get(key) != recomputed[key]
    ]
    if mismatches:
        raise RuntimeError(
            f"stored selection differs from recomputed ID-only selection: {mismatches}"
        )
    actual_tasks, task_hash = validate_replication_tasks(
        root, selected_tasks, stored_selection
    )
    recomputed.update(
        {
            "replication_tasks": str(root / "results" / "replication-tasks.tsv"),
            "replication_tasks_sha256": task_hash,
            "replication_coverage": replication_coverage(actual_tasks),
            "selection_attestation": {
                "status": "passed",
                "id_only_selection_recomputed": True,
                "stored_selection_sha256": sha256(root / "results" / "selection.json"),
                "stored_core_fields_verified": list(core_keys),
                "exact_screen_pair_coverage": "12/12",
                "replication_rows_match_selected_candidates": True,
                "replication_task_hash_verified": True,
            },
        }
    )
    return recomputed, actual_tasks


def mean_sem(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "sem": None, "values": []}
    sem = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sem": sem,
        "values": values,
    }


def trace_at_step(record: dict, step: int) -> dict | None:
    trace = load_component_trace(Path(record["component_trace"]))
    matches = [item for item in trace if int(item["step"]) == step]
    return matches[-1] if matches else None


def paired_metrics(full: dict, zero: dict) -> dict:
    full_trace = load_component_trace(Path(full["component_trace"]))
    zero_trace = load_component_trace(Path(zero["component_trace"]))
    full_steps = {int(item["step"]) for item in full_trace}
    zero_steps = {int(item["step"]) for item in zero_trace}
    common_steps = full_steps & zero_steps
    if not common_steps:
        raise RuntimeError(
            f"paired runs {full['run_id']} and {zero['run_id']} have no common trace step"
        )
    common_step = max(common_steps)
    full_component = trace_at_step(full, common_step)
    zero_component = trace_at_step(zero, common_step)
    splits = {}
    for split in ("train", "test", "ood"):
        full_split = full["strict_train_test_ood"][split]
        zero_split = zero["strict_train_test_ood"][split]
        splits[split] = {
            "full_public_exact_accuracy": full_split["public_exact_accuracy"],
            "zero_public_exact_accuracy": zero_split["public_exact_accuracy"],
            "delta_public_exact_accuracy": full_split["public_exact_accuracy"]
            - zero_split["public_exact_accuracy"],
            "full_public_correct": full_split["public_correct_examples"],
            "zero_public_correct": zero_split["public_correct_examples"],
            "full_extracted_answer_exact_accuracy": full_split[
                "extracted_answer_exact_accuracy"
            ],
            "zero_extracted_answer_exact_accuracy": zero_split[
                "extracted_answer_exact_accuracy"
            ],
            "delta_extracted_answer_exact_accuracy": full_split[
                "extracted_answer_exact_accuracy"
            ]
            - zero_split["extracted_answer_exact_accuracy"],
            "full_syntax_valid_rate": full_split["syntax_valid_rate"],
            "zero_syntax_valid_rate": zero_split["syntax_valid_rate"],
            "full_length_match_rate": full_split["length_match_rate"],
            "zero_length_match_rate": zero_split["length_match_rate"],
        }
    component = {"common_trace_step": common_step}
    for name, record in (("full", full_component), ("zero", zero_component)):
        if record:
            for key in (
                "diffusion_loss",
                "latent_loss",
                "decoder_kl_loss",
                "total_loss",
                "normalized_latent_error_mean",
                "latent_cosine_mean",
                "decoder_total_variation_mean",
                "top1_agreement_mean",
            ):
                if key in record:
                    component[f"{name}_{key}"] = record[key]
    if "full_diffusion_loss" in component and "zero_diffusion_loss" in component:
        component["delta_diffusion_loss_full_minus_zero"] = (
            component["full_diffusion_loss"] - component["zero_diffusion_loss"]
        )
    return {
        "seed": int(full["task"]["seed"]),
        "full_run_id": full["run_id"],
        "zero_run_id": zero["run_id"],
        "strict": splits,
        "components": component,
        "steps": {
            "full": full["official"]["completed_steps"],
            "zero": zero["official"]["completed_steps"],
        },
        "examples_per_second": {
            "full": full["official"]["examples_per_second"],
            "zero": zero["official"]["examples_per_second"],
        },
        "peak_process_memory_mib": {
            "full": full["gpu_monitor"]["process_memory_mib"],
            "zero": zero["gpu_monitor"]["process_memory_mib"],
        },
    }


def final_summary(root: Path, screen_records: list[dict], selection: dict) -> dict:
    selection, replication_tasks = attest_selection(root, screen_records, selection)
    replication_records = [load_run(root, task) for task in replication_tasks]
    all_records = [*screen_records, *replication_records]
    (root / "results" / "run-records.json").write_text(
        json.dumps(all_records, indent=2, sort_keys=True) + "\n"
    )

    by_seed: dict[int, dict[str, dict]] = {}
    for record in replication_records:
        if record["diverged"]:
            continue
        by_seed.setdefault(int(record["task"]["seed"]), {})[
            record["task"]["variant"]
        ] = record
    replication_pairs = []
    for seed, variants in sorted(by_seed.items()):
        if "nextlat-full" in variants and "nextlat-zero" in variants:
            replication_pairs.append(
                paired_metrics(variants["nextlat-full"], variants["nextlat-zero"])
            )

    id_deltas = [
        pair["strict"]["test"]["delta_public_exact_accuracy"]
        for pair in replication_pairs
    ]
    train_deltas = [
        pair["strict"]["train"]["delta_public_exact_accuracy"]
        for pair in replication_pairs
    ]
    ood_deltas = [
        pair["strict"]["ood"]["delta_public_exact_accuracy"]
        for pair in replication_pairs
    ]
    diffusion_deltas = [
        pair["components"]["delta_diffusion_loss_full_minus_zero"]
        for pair in replication_pairs
        if "delta_diffusion_loss_full_minus_zero" in pair["components"]
    ]
    full_test_correct = sum(
        pair["strict"]["test"]["full_public_correct"] for pair in replication_pairs
    )
    zero_test_correct = sum(
        pair["strict"]["test"]["zero_public_correct"] for pair in replication_pairs
    )
    test_examples = sum(
        next(
            record
            for record in replication_records
            if record["run_id"] == pair["full_run_id"]
        )["strict_train_test_ood"]["test"]["example_count"]
        for pair in replication_pairs
    )
    positive_id_seeds = sum(delta > 0 for delta in id_deltas)
    promotion_pass = bool(
        len(replication_pairs) == 4
        and statistics.mean(id_deltas) > 0
        and positive_id_seeds >= 3
        and full_test_correct > zero_test_correct
    )

    controls = [
        record for record in screen_records if record["task"]["role"] == "control"
    ]
    screen_pairs = paired_screen(screen_records)
    failures = [
        {
            "run_id": record["run_id"],
            "status": record["status"],
            "errors": record["error_signatures"],
        }
        for record in all_records
        if record["diverged"]
    ]
    immutable_path = root / "env" / "immutable-sha256.txt"
    provenance = {
        "official_evaluator_commit": (root / "evaluator" / ".official-contract-commit")
        .read_text()
        .strip(),
        "official_runner_sha256": sha256(
            root / "evaluator" / "benchmark" / "runner.py"
        ),
        "official_base_manifest_sha256": sha256(
            root / "inputs" / "h100_easy_e1.pinned-official.json"
        ),
        "screen_tasks_sha256": sha256(root / "configs" / "screen-tasks.tsv"),
        "replication_candidates_sha256": sha256(
            root / "configs" / "replication-candidates.tsv"
        ),
        "prespecification_sha256": sha256(root / "configs" / "prespecification.json"),
        "immutable_manifest_sha256": sha256(immutable_path),
        "training_budget_seconds": 60,
        "screen_seed": 74,
        "fresh_replication_seeds": [101, 211, 307, 401],
        "hosted_submission": False,
    }
    efficacy = {
        "promotion_rule": (
            "Using four fresh seeds and posthoc strict ID test only: positive mean full-zero "
            "public exact accuracy, full strictly positive on at least 3/4 seeds, and more "
            "aggregate ID-test correct examples. OOD is contextual and cannot promote."
        ),
        "promotion_pass": promotion_pass,
        "conclusion": "candidate" if promotion_pass else "none",
        "id_test_public_exact_delta": mean_sem(id_deltas),
        "train_public_exact_delta": mean_sem(train_deltas),
        "ood_public_exact_delta_context_only": mean_sem(ood_deltas),
        "common_step_diffusion_loss_delta_full_minus_zero": mean_sem(diffusion_deltas),
        "id_test_aggregate": {
            "full_correct": full_test_correct,
            "zero_correct": zero_test_correct,
            "examples_per_variant": test_examples,
            "full_accuracy": full_test_correct / test_examples
            if test_examples
            else None,
            "zero_accuracy": zero_test_correct / test_examples
            if test_examples
            else None,
            "positive_full_minus_zero_seeds": positive_id_seeds,
        },
        "diffusion_fit_helped": bool(
            diffusion_deltas and statistics.mean(diffusion_deltas) < 0
        ),
        "heldout_id_accuracy_helped": bool(
            id_deltas and statistics.mean(id_deltas) > 0
        ),
    }
    summary = {
        "campaign": root.name,
        "operational_status": "passed"
        if not failures and len(replication_pairs) == 4
        else "partial_or_failed",
        "failures_or_divergences": failures,
        "design": {
            "screen": "4 sizes x 3 learning rates x paired NextLat full 1/1 and zero 0/0, seed 74",
            "sizes": [
                {
                    "size_id": "b2d128h4",
                    "num_blocks": 2,
                    "d_model": 128,
                    "num_heads": 4,
                },
                {
                    "size_id": "b3d192h6",
                    "num_blocks": 3,
                    "d_model": 192,
                    "num_heads": 6,
                },
                {
                    "size_id": "b4d256h4",
                    "num_blocks": 4,
                    "d_model": 256,
                    "num_heads": 4,
                },
                {
                    "size_id": "b4d512h8",
                    "num_blocks": 4,
                    "d_model": 512,
                    "num_heads": 8,
                },
            ],
            "learning_rates": ["3e-4", "1e-3", "3e-3"],
            "controls": "plain DLMS and Loopholing at seed 74 are unmatched contextual sanity references only",
            "instrumentation_caveat": (
                "Each run wraps the byte-pinned official runner to retain its model and sample objective "
                "diagnostics every 25 steps; training uses the official 60-second wall-clock loop. "
                "Strict train/test/OOD are common-diagnostic-seed posthoc measurements and non-scoring."
            ),
        },
        "selection": selection,
        "screen_pairs": screen_pairs,
        "fresh_replication_pairs": replication_pairs,
        "contextual_controls": controls,
        "efficacy": efficacy,
        "provenance": provenance,
        "artifacts": {
            "run_records": str(root / "results" / "run-records.json"),
            "per_run_curves": str(root / "telemetry" / "components" / "*.jsonl"),
            "per_run_telemetry": str(root / "telemetry" / "runs" / "*.json"),
            "checkpoints": str(root / "checkpoints" / "*.pt"),
        },
    }
    (root / "results" / "campaign-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )

    columns = [
        "run_id",
        "role",
        "pair_id",
        "seed",
        "variant",
        "size_id",
        "learning_rate",
        "status",
        "diverged",
        "test_public_exact",
        "ood_public_exact",
        "train_public_exact",
        "steps",
        "examples_per_second",
        "peak_process_memory_mib",
        "model_state_elements",
        "diffusion_endpoint",
        "latent_endpoint",
        "decoder_kl_endpoint",
        "latent_cosine_endpoint",
        "top1_agreement_endpoint",
        "test_syntax_valid_rate",
        "test_length_match_rate",
        "source_sha256",
        "manifest_sha256",
    ]
    with (root / "results" / "campaign-runs.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for record in all_records:
            task = record["task"]
            row = {
                "run_id": record["run_id"],
                "role": task["role"],
                "pair_id": task["pair_id"],
                "seed": task["seed"],
                "variant": task["variant"],
                "size_id": task["size_id"],
                "learning_rate": task["learning_rate"],
                "status": record["status"],
                "diverged": record["diverged"],
            }
            if not record["diverged"]:
                strict = record["strict_train_test_ood"]
                endpoint = record["component_endpoint"] or {}
                row.update(
                    {
                        "test_public_exact": strict["test"]["public_exact_accuracy"],
                        "ood_public_exact": strict["ood"]["public_exact_accuracy"],
                        "train_public_exact": strict["train"]["public_exact_accuracy"],
                        "steps": record["official"]["completed_steps"],
                        "examples_per_second": record["official"][
                            "examples_per_second"
                        ],
                        "peak_process_memory_mib": record["gpu_monitor"][
                            "process_memory_mib"
                        ],
                        "model_state_elements": record["official"][
                            "model_state_elements"
                        ],
                        "diffusion_endpoint": endpoint.get("diffusion_loss"),
                        "latent_endpoint": endpoint.get("latent_loss"),
                        "decoder_kl_endpoint": endpoint.get("decoder_kl_loss"),
                        "latent_cosine_endpoint": endpoint.get("latent_cosine_mean"),
                        "top1_agreement_endpoint": endpoint.get("top1_agreement_mean"),
                        "test_syntax_valid_rate": strict["test"]["syntax_valid_rate"],
                        "test_length_match_rate": strict["test"]["length_match_rate"],
                        "source_sha256": record["source_sha256"],
                        "manifest_sha256": record["manifest_sha256"],
                    }
                )
            writer.writerow(row)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--stage", choices=("select", "final"), required=True)
    args = parser.parse_args()
    root = Path(args.run_root)
    immutable_entries = verify_sha256_manifest(root / "env" / "immutable-sha256.txt")
    if immutable_entries < 1:
        raise RuntimeError("immutable campaign manifest verification was empty")
    screen_tasks = read_tasks(root / "configs" / "screen-tasks.tsv")
    screen_records = [load_run(root, task) for task in screen_tasks]
    if args.stage == "select":
        selection = write_selection(root, screen_records)
        print(
            json.dumps(
                {
                    "status": "selected",
                    "pair_id": selection["selected_pair"]["pair_id"],
                },
                sort_keys=True,
            )
        )
        return
    selection = json.loads((root / "results" / "selection.json").read_text())
    summary = final_summary(root, screen_records, selection)
    print(
        json.dumps(
            {
                "operational_status": summary["operational_status"],
                "efficacy_conclusion": summary["efficacy"]["conclusion"],
                "selected_pair": summary["selection"]["selected_pair"]["pair_id"],
                "failures": len(summary["failures_or_divergences"]),
            },
            sort_keys=True,
        )
    )
    raise SystemExit(0 if summary["operational_status"] == "passed" else 1)


if __name__ == "__main__":
    main()
