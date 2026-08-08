#!/usr/bin/env python3
"""Fail-closed ID-only selection for wide-p1 NextLat Stages 1--3."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

PAIR_VARIANTS = {"nextlat-full", "nextlat-zero"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def read_tasks(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_stage0_helpers(root: Path):
    del root
    path = Path(__file__).resolve().with_name("analyze-nextlat-wide-p1-stage0.py")
    spec = importlib.util.spec_from_file_location("wide_stage0_helpers", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Stage 0 helpers: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def common_tail(full: dict, zero: dict) -> dict:
    full_by_step = {int(point["step"]): point for point in full["components"]}
    zero_by_step = {int(point["step"]): point for point in zero["components"]}
    common = sorted(set(full_by_step) & set(zero_by_step))[-5:]
    if not common:
        raise ValueError("paired traces have no common steps")

    def median(side: dict[int, dict], key: str) -> float:
        return statistics.median(float(side[step][key]) for step in common)

    full_diffusion = [float(full_by_step[step]["diffusion_loss"]) for step in common]
    zero_diffusion = [float(zero_by_step[step]["diffusion_loss"]) for step in common]
    ratios = [
        left / max(right, 1e-20)
        for left, right in zip(full_diffusion, zero_diffusion, strict=True)
    ]
    return {
        "common_steps": common,
        "full_diffusion": statistics.median(full_diffusion),
        "zero_diffusion": statistics.median(zero_diffusion),
        "diffusion_ratio": statistics.median(ratios),
        "diffusion_delta": statistics.median(full_diffusion)
        - statistics.median(zero_diffusion),
        "full_normalized_latent_error": median(
            full_by_step, "normalized_latent_error_mean"
        ),
        "zero_normalized_latent_error": median(
            zero_by_step, "normalized_latent_error_mean"
        ),
        "full_decoder_total_variation": median(
            full_by_step, "decoder_total_variation_mean"
        ),
        "zero_decoder_total_variation": median(
            zero_by_step, "decoder_total_variation_mean"
        ),
    }


def id_pair_record(full: dict, zero: dict) -> dict:
    if full["task"]["pair_id"] != zero["task"]["pair_id"]:
        raise ValueError("attempted to compare different pair IDs")
    if int(full["task"]["seed"]) != int(zero["task"]["seed"]):
        raise ValueError("attempted to compare different seeds")
    if full["model_state_elements"] != zero["model_state_elements"]:
        raise ValueError("paired model state differs")
    if full["optimizer_state_elements"] != zero["optimizer_state_elements"]:
        raise ValueError("paired optimizer state differs")
    if full["optimizer_contract"] != zero["optimizer_contract"]:
        raise ValueError("paired optimizer-group contract differs")
    if (
        full["components"][0]["stochastic_fingerprints"]
        != zero["components"][0]["stochastic_fingerprints"]
    ):
        raise ValueError("paired common-draw fingerprints differ")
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
    full_first, zero_first = full["components"][0], zero["components"][0]
    missing = [
        key for key in unweighted if key not in full_first or key not in zero_first
    ]
    if missing:
        raise ValueError(f"paired first-step components missing: {missing}")
    mismatched = [
        key
        for key in unweighted
        if abs(float(full_first[key]) - float(zero_first[key])) > 1e-6
    ]
    if mismatched:
        raise ValueError(
            f"paired first-step unweighted components differ: {mismatched}"
        )
    full_configuration = full.get("task_configuration_contract")
    zero_configuration = zero.get("task_configuration_contract")
    if not isinstance(full_configuration, dict) or not isinstance(
        zero_configuration, dict
    ):
        raise TypeError("paired task-configuration attestation missing")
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
        raise ValueError("paired task configurations differ beyond auxiliary weights")
    tail = common_tail(full, zero)
    full_train, zero_train = full["strict"]["train"], zero["strict"]["train"]
    full_test, zero_test = full["strict"]["test"], zero["strict"]["test"]
    return {
        "pair_id": full["task"]["pair_id"],
        "seed": int(full["task"]["seed"]),
        "size_id": full["task"]["size_id"],
        "panel": full["task"]["panel"],
        "level_id": full["task"]["level_id"],
        "weight_id": (
            full["task"]["level_id"] if full["task"]["panel"] == "weight" else None
        ),
        "system_id": (
            full["task"]["level_id"] if full["task"]["panel"] == "system" else None
        ),
        "remedy_id": full["task"]["remedy_id"],
        "latent_weight": float(full["task"]["latent_weight"]),
        "kl_weight": float(full["task"]["kl_weight"]),
        "grid_order": int(full["task"]["grid_order"]),
        "tail": tail,
        "throughput_ratio": full["steps_per_second"] / zero["steps_per_second"],
        "completed_steps_ratio": full["completed_steps"] / zero["completed_steps"],
        "test_full_loss": full_test["loss"],
        "test_zero_loss": zero_test["loss"],
        "test_loss_delta": full_test["loss"] - zero_test["loss"],
        "test_full_public_correct": full_test["public_correct_examples"],
        "test_zero_public_correct": zero_test["public_correct_examples"],
        "test_public_correct_delta": full_test["public_correct_examples"]
        - zero_test["public_correct_examples"],
        "test_extracted_correct_delta": full_test["extracted_answer_correct_examples"]
        - zero_test["extracted_answer_correct_examples"],
        "train_full_public_correct": full_train["public_correct_examples"],
        "train_zero_public_correct": zero_train["public_correct_examples"],
        "train_public_correct_delta": full_train["public_correct_examples"]
        - zero_train["public_correct_examples"],
        "full_syntax_valid_rate": full_test["syntax_valid_rate"],
        "zero_syntax_valid_rate": zero_test["syntax_valid_rate"],
        "full_length_match_rate": full_test["length_match_rate"],
        "zero_length_match_rate": zero_test["length_match_rate"],
    }


def paired_records(records: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int], dict[str, dict]] = {}
    for record in records:
        task = record["task"]
        grouped.setdefault((task["pair_id"], int(task["seed"])), {})[
            task["variant"]
        ] = record
    output = []
    for key, variants in sorted(grouped.items()):
        if set(variants) != PAIR_VARIANTS:
            raise ValueError(f"incomplete full/zero coverage: {key}")
        output.append(
            id_pair_record(variants["nextlat-full"], variants["nextlat-zero"])
        )
    return output


def weighted_targets_improve(pair: dict, *, relative: float) -> tuple[bool, dict]:
    tail = pair["tail"]
    gates = {}
    if pair["latent_weight"] > 0:
        gates["latent"] = (
            tail["full_normalized_latent_error"]
            <= relative * tail["zero_normalized_latent_error"]
        )
    if pair["kl_weight"] > 0:
        gates["kl"] = (
            tail["full_decoder_total_variation"]
            <= relative * tail["zero_decoder_total_variation"]
        )
    return bool(gates) and all(gates.values()), gates


def stage1(root: Path, tasks: list[dict[str, str]], records: list[dict]) -> dict:
    if len(tasks) != 144 or len(records) != 144:
        raise ValueError("Stage 1 requires exact 144/144 operational task coverage")
    panel_runs = {
        panel: sum(task["panel"] == panel for task in tasks)
        for panel in ("weight", "system", "remedy", "repeat")
    }
    if panel_runs != {"weight": 48, "system": 60, "remedy": 30, "repeat": 6}:
        raise ValueError(f"Stage 1 panel coverage changed: {panel_runs}")
    if {int(task["seed"]) for task in tasks} != {509}:
        raise ValueError("Stage 1 runtime seed coverage changed")
    pairs = paired_records(records)
    if len(pairs) != 72:
        raise ValueError("Stage 1 requires exact 72/72 full/zero pairs")
    evidence = []
    for pair in pairs:
        target_ok, target_gates = weighted_targets_improve(pair, relative=0.98)
        eligible = (
            pair["panel"] != "repeat"
            and target_ok
            and pair["tail"]["diffusion_ratio"] <= 1.05
            and (pair["test_loss_delta"] <= 0 or pair["test_public_correct_delta"] >= 0)
            and pair["throughput_ratio"] >= 0.85
            and pair["completed_steps_ratio"] >= 0.85
            and pair["full_syntax_valid_rate"] >= pair["zero_syntax_valid_rate"] - 0.10
        )
        evidence.append(
            {
                **pair,
                "weighted_target_gates": target_gates,
                "eligible": eligible,
            }
        )
    redacted_path = root / "results" / "stage1-id-redacted-evidence.json"
    atomic_json(
        redacted_path,
        {
            "stage": 1,
            "task_coverage": "144/144",
            "pair_coverage": "72/72",
            "pairs": evidence,
            "fields_present": ["strict_train", "strict_test", "dynamics", "throughput"],
            "ood_fields_present": False,
        },
    )
    advancing = []
    ranking = {}
    for size_id in ("M", "D", "L"):
        levels = {}
        complete = True
        for panel in ("weight", "system", "remedy"):
            candidates = [
                pair
                for pair in evidence
                if pair["size_id"] == size_id
                and pair["panel"] == panel
                and pair["eligible"]
            ]
            candidates.sort(
                key=lambda pair: (
                    pair["test_public_correct_delta"],
                    -pair["test_loss_delta"],
                    -pair["tail"]["diffusion_delta"],
                    pair["train_public_correct_delta"],
                    pair["test_extracted_correct_delta"],
                    -pair["grid_order"],
                ),
                reverse=True,
            )
            ranking[f"{size_id}:{panel}"] = candidates
            selected = candidates[:2]
            if not selected:
                complete = False
            levels[panel] = [pair["level_id"] for pair in selected]
        if complete:
            advancing.append({"size_id": size_id, "levels": levels})
    status = "selected" if advancing else "stop"
    return {
        "status": status,
        "stage": 1,
        "reason": None if advancing else "no size has an eligible level in every panel",
        "advancing_sizes": advancing,
        "id_only_ranking": ranking,
        "id_redacted_evidence": str(redacted_path),
        "id_redacted_evidence_sha256": sha256(redacted_path),
        "task_coverage": "144/144",
        "pair_coverage": "72/72",
        "repeatability_pairs_operational": 3,
        "selection_rule": "Per size/panel, take at most two eligible levels by strict ID public-correct delta, negative ID-loss delta, negative tail diffusion delta, train-correct delta, extracted-answer delta, then fixed grid order.",
        "ood_used_for_selection": False,
        "automatic_stage2_launch": False,
    }


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def aggregate_cell(seed_pairs: list[dict]) -> dict:
    if len(seed_pairs) != 2 or {pair["seed"] for pair in seed_pairs} != {521, 523}:
        raise ValueError("Stage 2 cell does not have exact seeds 521 and 523")
    first = seed_pairs[0]
    target_means = {}
    target_gates = {}
    if first["latent_weight"] > 0:
        target_means["full_normalized_latent_error"] = mean(
            pair["tail"]["full_normalized_latent_error"] for pair in seed_pairs
        )
        target_means["zero_normalized_latent_error"] = mean(
            pair["tail"]["zero_normalized_latent_error"] for pair in seed_pairs
        )
        target_gates["latent"] = (
            target_means["full_normalized_latent_error"]
            < target_means["zero_normalized_latent_error"]
        )
    if first["kl_weight"] > 0:
        target_means["full_decoder_total_variation"] = mean(
            pair["tail"]["full_decoder_total_variation"] for pair in seed_pairs
        )
        target_means["zero_decoder_total_variation"] = mean(
            pair["tail"]["zero_decoder_total_variation"] for pair in seed_pairs
        )
        target_gates["kl"] = (
            target_means["full_decoder_total_variation"]
            < target_means["zero_decoder_total_variation"]
        )
    diffusion_penalties = [pair["tail"]["diffusion_ratio"] - 1 for pair in seed_pairs]
    diffusion_deltas = [pair["tail"]["diffusion_delta"] for pair in seed_pairs]
    public_deltas = [pair["test_public_correct_delta"] for pair in seed_pairs]
    loss_deltas = [pair["test_loss_delta"] for pair in seed_pairs]
    train_full = sum(pair["train_full_public_correct"] for pair in seed_pairs)
    train_zero = sum(pair["train_zero_public_correct"] for pair in seed_pairs)
    eligible = (
        bool(target_gates)
        and all(target_gates.values())
        and mean(diffusion_penalties) <= 0.02
        and all(penalty <= 0.05 for penalty in diffusion_penalties)
        and (
            mean(loss_deltas) <= 0
            or (sum(public_deltas) >= 2 and all(delta > 0 for delta in public_deltas))
        )
        and train_full >= 0.85 * train_zero
    )
    level_parts = first["level_id"].split("+")
    if len(level_parts) != 3:
        raise ValueError("Stage 2 level ID does not encode weight/system/remedy")
    return {
        "pair_id": first["pair_id"],
        "size_id": first["size_id"],
        "weight_id": level_parts[0],
        "system_id": level_parts[1],
        "remedy_id": level_parts[2],
        "seed_pairs": seed_pairs,
        "weighted_target_means": target_means,
        "weighted_target_gates": target_gates,
        "mean_tail_diffusion_penalty": mean(diffusion_penalties),
        "mean_tail_diffusion_delta": mean(diffusion_deltas),
        "maximum_seed_tail_diffusion_penalty": max(diffusion_penalties),
        "positive_strict_id_seeds": sum(delta > 0 for delta in public_deltas),
        "aggregate_public_correct_delta": sum(public_deltas),
        "mean_id_loss_delta": mean(loss_deltas),
        "aggregate_extracted_correct_delta": sum(
            pair["test_extracted_correct_delta"] for pair in seed_pairs
        ),
        "aggregate_train_correct_delta": train_full - train_zero,
        "aggregate_train_full_correct": train_full,
        "aggregate_train_zero_correct": train_zero,
        "grid_order": first["grid_order"],
        "eligible": eligible,
    }


def stage2(root: Path, tasks: list[dict[str, str]], records: list[dict]) -> dict:
    if not tasks or len(tasks) > 96 or len(tasks) % 4:
        raise ValueError(
            "Stage 2 resolved task coverage must be 4..96 and divisible by four"
        )
    pairs = paired_records(records)
    by_cell: dict[str, list[dict]] = {}
    for pair in pairs:
        by_cell.setdefault(pair["pair_id"], []).append(pair)
    cells = [aggregate_cell(seed_pairs) for seed_pairs in by_cell.values()]
    if len(tasks) != 4 * len(cells):
        raise ValueError("Stage 2 task/cell coverage mismatch")
    redacted_path = root / "results" / "stage2-id-redacted-evidence.json"
    atomic_json(
        redacted_path,
        {
            "stage": 2,
            "task_count": len(tasks),
            "cell_count": len(cells),
            "cells": cells,
            "ood_fields_present": False,
        },
    )
    eligible = [cell for cell in cells if cell["eligible"]]
    eligible.sort(
        key=lambda cell: (
            cell["positive_strict_id_seeds"],
            cell["aggregate_public_correct_delta"],
            -cell["mean_id_loss_delta"],
            -cell["mean_tail_diffusion_delta"],
            cell["aggregate_extracted_correct_delta"],
            cell["aggregate_train_correct_delta"],
            -cell["grid_order"],
        ),
        reverse=True,
    )
    selected = eligible[0] if eligible else None
    selected_cell = (
        {
            key: selected[key]
            for key in ("size_id", "weight_id", "system_id", "remedy_id")
        }
        if selected
        else None
    )
    return {
        "status": "selected" if selected else "stop",
        "stage": 2,
        "reason": None if selected else "no crossed cell passed replicated eligibility",
        "selected_cell": selected_cell,
        "selected_evidence": selected,
        "id_only_ranking": eligible,
        "id_redacted_evidence": str(redacted_path),
        "id_redacted_evidence_sha256": sha256(redacted_path),
        "task_count": len(tasks),
        "cell_count": len(cells),
        "selection_rule": "Positive ID seeds, aggregate public-correct delta, negative mean ID-loss delta, negative mean tail diffusion delta, extracted delta, train delta, fixed grid order.",
        "ood_used_for_selection": False,
        "automatic_stage3_launch": False,
    }


def stage3(tasks: list[dict[str, str]], records: list[dict]) -> dict:
    if len(tasks) != 8 or len(records) != 8:
        raise ValueError("Stage 3 requires exact 8/8 task coverage")
    pairs = paired_records(records)
    if len(pairs) != 4 or {pair["seed"] for pair in pairs} != {541, 547, 557, 563}:
        raise ValueError("Stage 3 requires exact four fresh seed pairs")
    public_deltas = [pair["test_public_correct_delta"] for pair in pairs]
    loss_deltas = [pair["test_loss_delta"] for pair in pairs]
    diffusion_deltas = [pair["tail"]["diffusion_delta"] for pair in pairs]
    train_full = sum(pair["train_full_public_correct"] for pair in pairs)
    train_zero = sum(pair["train_zero_public_correct"] for pair in pairs)
    target_gates = {}
    if pairs[0]["latent_weight"] > 0:
        target_gates["latent"] = mean(
            pair["tail"]["full_normalized_latent_error"] for pair in pairs
        ) < mean(pair["tail"]["zero_normalized_latent_error"] for pair in pairs)
    if pairs[0]["kl_weight"] > 0:
        target_gates["kl"] = mean(
            pair["tail"]["full_decoder_total_variation"] for pair in pairs
        ) < mean(pair["tail"]["zero_decoder_total_variation"] for pair in pairs)
    syntax_delta = mean(
        pair["full_syntax_valid_rate"] - pair["zero_syntax_valid_rate"]
        for pair in pairs
    )
    length_delta = mean(
        pair["full_length_match_rate"] - pair["zero_length_match_rate"]
        for pair in pairs
    )
    throughput_ok = all(pair["throughput_ratio"] >= 0.90 for pair in pairs)
    steps_ok = all(pair["completed_steps_ratio"] >= 0.90 for pair in pairs)
    gates = {
        "exact_four_pairs": True,
        "throughput_each_at_least_90pct": throughput_ok,
        "steps_each_at_least_90pct": steps_ok,
        "positive_mean_strict_id_accuracy_delta": mean(public_deltas) > 0,
        "positive_strict_id_on_at_least_three_seeds": sum(
            delta > 0 for delta in public_deltas
        )
        >= 3,
        "more_aggregate_id_correct": sum(public_deltas) > 0,
        "mean_strict_id_token_loss_nonworse": mean(loss_deltas) <= 0,
        "mean_tail_diffusion_nonworse": mean(diffusion_deltas) <= 0,
        "tail_diffusion_nonworse_on_at_least_three_seeds": sum(
            delta <= 0 for delta in diffusion_deltas
        )
        >= 3,
        "aggregate_train_correct_at_least_90pct": train_full >= 0.90 * train_zero,
        "mean_syntax_degradation_at_most_5pp": syntax_delta >= -0.05,
        "mean_length_match_degradation_at_most_5pp": length_delta >= -0.05,
        "every_weighted_target_improves": bool(target_gates)
        and all(target_gates.values()),
    }
    return {
        "status": "promote" if all(gates.values()) else "no-candidate",
        "stage": 3,
        "promotion_gates": gates,
        "seed_pairs": pairs,
        "aggregate_public_correct_delta": sum(public_deltas),
        "mean_id_loss_delta": mean(loss_deltas),
        "mean_tail_diffusion_delta": mean(diffusion_deltas),
        "mean_syntax_validity_delta": syntax_delta,
        "mean_length_match_delta": length_delta,
        "ood_used_for_promotion": False,
        "hosted_submission_created": False,
    }


def attest_task_graph(root: Path, stage: int, tasks: list[dict[str, str]]) -> dict:
    generator_path = (
        Path(__file__).resolve().with_name("generate-nextlat-wide-p1-e1.py")
    )
    module_spec = importlib.util.spec_from_file_location(
        "wide_task_graph_generator", generator_path
    )
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot load task generator: {generator_path}")
    generator = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = generator
    module_spec.loader.exec_module(generator)
    prespecification = json.loads(
        (root / "configs" / "prespecification.json").read_text()
    )
    if stage == 1:
        expected = generator.stage1_rows(prespecification)
        selection_hash = None
    else:
        selection_path = root / "results" / f"stage{stage - 1}-selection.json"
        selection = json.loads(selection_path.read_text())
        expected = generator.resolved_stage_rows(prespecification, selection, stage)
        selection_hash = sha256(selection_path)
        materialization = json.loads(
            (root / "results" / f"stage{stage}-materialization.json").read_text()
        )
        if materialization["selection_sha256"] != selection_hash:
            raise ValueError(
                "materialization does not attest predecessor selection hash"
            )
    if len(expected) != len(tasks):
        raise ValueError("regenerated task count differs")
    compared_fields = [field for field in generator.TASK_FIELDS if field != "source"]
    for index, (expected_row, actual_row) in enumerate(
        zip(expected, tasks, strict=True)
    ):
        if any(expected_row[field] != actual_row[field] for field in compared_fields):
            raise ValueError(f"task row {index} differs from regenerated graph")
        source = root / actual_row["source"]
        if not source.is_file():
            raise FileNotFoundError(f"task source is missing: {source}")
    return {
        "status": "passed",
        "regenerated_task_rows": len(tasks),
        "compared_fields_except_generated_source_path": compared_fields,
        "predecessor_selection_sha256": selection_hash,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--stage", required=True, type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    root = Path(args.run_root).resolve()
    task_path = root / "configs" / f"stage{args.stage}-tasks.tsv"
    tasks = read_tasks(task_path)
    if len(tasks) != len({task["run_id"] for task in tasks}):
        raise ValueError(f"Stage {args.stage} task IDs are not unique")
    if {int(task["stage"]) for task in tasks} != {args.stage}:
        raise ValueError("task file stage identity mismatch")
    task_graph_attestation = attest_task_graph(root, args.stage, tasks)
    helpers = load_stage0_helpers(root)
    records = [helpers.load_run(root, task) for task in tasks]
    pair_count = len({(task["pair_id"], int(task["seed"])) for task in tasks})
    if args.stage == 1:
        output = stage1(root, tasks, records)
    elif args.stage == 2:
        output = stage2(root, tasks, records)
    else:
        output = stage3(tasks, records)
    output.update(
        {
            "tasks_sha256": sha256(task_path),
            "official_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
            "base_source_sha256": "feef559a7d661a0cf32a91a9bf378ce45534c3a8391c8b2c25b36f4b3606e066",
            "task_graph_attestation": task_graph_attestation,
            "run_contract_attestation": {
                "status": "passed",
                "runs": len(records),
                "full_zero_pairs": pair_count,
                "id_splits_only": ["train", "test"],
                "optimizer_groups_exact": True,
                "task_configuration_exact": True,
                "first_step_unweighted_components_paired_at_1e-6": True,
                "gpu_monitor_gating_schema_exact": True,
                "ood_accessed": False,
            },
        }
    )
    output_path = root / "results" / f"stage{args.stage}-selection.json"
    atomic_json(output_path, output)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
