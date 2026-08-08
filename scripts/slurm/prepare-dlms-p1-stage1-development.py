#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare a development-only launch projection of the immutable DLMS Stage-1 graph."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

EXPECTED_DATA_SHA256 = {
    "dataset_config.json": "1f70c2309ce1f89a1f7b98863fd94392edc853b7355da27108f2f38dc11d4c08",
    "test.jsonl": "3cc1b5e56a9faeea0fe1b73c18083a1e86103b9e89df8b4788d922504a504dfd",
    "train.jsonl": "d64fae6d2077b40db4dd962624dfa9575a072e8fa4950470aeeff081b0cd3146",
}
SEEDS = (1031, 1033)
METHODS = ("plain", "loopholing")
ARCHITECTURES = ((2, 128), (2, 256), (2, 512), (4, 128), (4, 256), (4, 512))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(
        path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def prepare(root: Path, frozen_root: Path, partition_attestation: Path) -> dict:
    state_path = root / "status/stage1.execution-state.txt"
    if state_path.read_text().strip() != "materialized:not-submitted":
        raise ValueError("Stage 1 is not in its materialized, inert predecessor state")
    if any(
        path.exists()
        for path in (
            root / "configs/stage1-development-tasks.tsv",
            root / "configs/stage1-development-launch-graph.json",
            root / "status/stage1-development.execution-state.txt",
        )
    ):
        raise ValueError("Stage-1 development launch state already exists")

    original_tasks_path = root / "configs/stage1-tasks.tsv"
    original_graph_path = root / "configs/stage1-graph.json"
    materialized_task_sha256 = sha256(original_tasks_path)
    materialized_graph_sha256 = sha256(original_graph_path)
    graph = json.loads(original_graph_path.read_text())
    systems = tuple(item["system_id"] for item in graph.get("selected_systems", []))
    if not (
        graph.get("status") == "materialized-not-submitted"
        and graph.get("automatic_submission") is False
        and graph.get("training_runs") == 96
        and graph.get("unique_sources") == 48
        and graph.get("task_file_sha256") == materialized_task_sha256
        and len(systems) == 4
        and len(set(systems)) == 4
        and graph.get("development_present") is False
        and graph.get("confirmation_present") is False
        and graph.get("ood_present") is False
    ):
        raise ValueError(
            "materialized Stage-1 graph is not eligible for a derived launch"
        )

    partition_attestation_sha256 = sha256(partition_attestation)
    partition = json.loads(partition_attestation.read_text())
    if not (
        partition.get("status") == "frozen"
        and partition.get("outcomes_consulted") is False
        and partition.get("development_examples") == 100
        and partition.get("confirmation_examples") == 50
        and partition.get("development_jsonl_sha256")
        == EXPECTED_DATA_SHA256["test.jsonl"]
    ):
        raise ValueError("frozen development partition metadata changed")
    observed_frozen_files = sorted(
        path.name for path in frozen_root.iterdir() if path.is_file()
    )
    if observed_frozen_files != sorted(EXPECTED_DATA_SHA256):
        raise ValueError(
            f"frozen development root exposes forbidden files: {observed_frozen_files}"
        )
    for name, expected in EXPECTED_DATA_SHA256.items():
        if sha256(frozen_root / name) != expected:
            raise ValueError(f"frozen development file changed: {name}")
    if (
        count_lines(frozen_root / "train.jsonl") != 600
        or count_lines(frozen_root / "test.jsonl") != 100
    ):
        raise ValueError("frozen development projection has wrong split counts")

    runtime_data = root / "data/stage1-development-id"
    runtime_data.mkdir(parents=True, exist_ok=False)
    for name in EXPECTED_DATA_SHA256:
        shutil.copyfile(frozen_root / name, runtime_data / name)
    runtime_files = sorted(
        path.name for path in runtime_data.iterdir() if path.is_file()
    )
    if runtime_files != sorted(EXPECTED_DATA_SHA256):
        raise ValueError("runtime data projection contains confirmation or OOD data")
    for name, expected in EXPECTED_DATA_SHA256.items():
        if sha256(runtime_data / name) != expected:
            raise ValueError(f"copied runtime data changed: {name}")

    with original_tasks_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = list(reader.fieldnames or ())
        rows = list(reader)
    expected = Counter(
        (method, seed, depth, width, system)
        for method in METHODS
        for seed in SEEDS
        for depth, width in ARCHITECTURES
        for system in systems
    )
    observed = Counter(
        (
            row["method"],
            int(row["seed"]),
            int(row["depth"]),
            int(row["width"]),
            row["config_id"].split(
                f"-d{row['depth']}w{row['width']}h{row['heads']}-", 1
            )[1],
        )
        for row in rows
    )
    if (
        len(rows) != 96
        or observed != expected
        or len({row["config_id"] for row in rows}) != 48
    ):
        raise ValueError("materialized Stage-1 factorial coverage changed")
    if any(
        int(row["heads"]) != 4 or float(row["pad_loss_weight"]) != 1.0 for row in rows
    ):
        raise ValueError("materialized Stage-1 architecture/PAD constants changed")

    manifest0 = json.loads(
        (root / "inputs/h100_easy_e1.pinned-official.json").read_text()
    )
    if not (
        manifest0["runtime"]["device"] == "cuda:0"
        and float(manifest0["runtime"]["total_training_time_seconds"]) == 60.0
        and manifest0["data"]["drop_last"] is True
    ):
        raise ValueError("pinned official H100 manifest changed")
    manifests = {}
    for seed in SEEDS:
        manifest = json.loads(json.dumps(manifest0))
        manifest["name"] = f"dlms-p1-stage1-development-id-seed{seed}"
        manifest["runtime"]["seeds"] = [seed]
        manifest["data"]["data_root"] = str(runtime_data)
        relative = f"manifests/stage1-development-seed{seed}.json"
        atomic_json(root / relative, manifest)
        manifests[seed] = relative

    for row in rows:
        row["role"] = "broad-development-architecture-system-comparison"
        row["manifest"] = manifests[int(row["seed"])]
        source = root / row["source"]
        if (
            sha256(source) != row["source_sha256"]
            or graph.get("source_sha256", {}).get(row["config_id"])
            != row["source_sha256"]
        ):
            raise ValueError(
                f"materialized standalone source changed: {row['config_id']}"
            )
    launch_tasks = root / "configs/stage1-development-tasks.tsv"
    temporary = launch_tasks.with_name(f".{launch_tasks.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(launch_tasks)

    policy = {
        "schema_version": 1,
        "stage": "stage1-development",
        "role": "broad pure-p1 versus Loopholing-p1 development comparison",
        "materialized_graph_sha256": materialized_graph_sha256,
        "materialized_task_file_sha256": materialized_task_sha256,
        "training_budget_seconds": 60.0,
        "seeds": list(SEEDS),
        "methods": list(METHODS),
        "task_count": 96,
        "pair_count": 48,
        "cell_count": 24,
        "unique_source_count": 48,
        "development_partition": {
            "source_role": "already frozen outcome-independent 100-example ID development partition",
            "partition_attestation_sha256": partition_attestation_sha256,
            "runtime_files": runtime_files,
            "runtime_file_sha256": EXPECTED_DATA_SHA256,
            "train_examples": 600,
            "development_examples": 100,
            "confirmation_files_present": 0,
            "ood_files_present": 0,
            "hosted_access": False,
        },
        "inference_diagnostics": {
            "official_primary": "native ancestral sampler at the source-native denoiser-call count",
            "posthoc_no_retraining": [
                "native-call ancestral carry-on",
                "native-call ancestral carry-off",
                "matched-ten-call ancestral carry-on",
                "matched-ten-call ancestral carry-off",
                "matched-ten-call adaptive carry-on",
                "matched-ten-call adaptive carry-off",
            ],
            "selection_metric": "official native-ancestral development exact accuracy only",
            "diagnostics_used_for_selection": False,
        },
        "pair_gates": {
            "required_seeds": 2,
            "shared_initialization": "exact per seed",
            "common_training_draw_prefix_calls": 32,
            "official_seconds_range": [59.5, 61.5],
            "finite_trajectory_and_state": True,
            "minimum_loopholing_to_plain_steps_per_second_each_seed": 0.8,
            "maximum_loopholing_to_plain_final_train_loss_ratio_each_seed": 1.10,
            "maximum_mean_loopholing_to_plain_final_train_loss_ratio": 1.05,
            "minimum_native_ancestral_exact_correct_delta_each_seed": 1,
            "minimum_native_ancestral_aggregate_correct_delta": 2,
        },
        "balanced_selection": {
            "maximum_advanced_cells": 1,
            "eligible_cells": "all operational and pair gates pass for both seeds",
            "ranking": [
                "maximum minimum normalized gate margin across native accuracy, fit, and throughput",
                "maximum aggregate native exact-correct delta",
                "minimum worst-seed final-train-loss ratio",
                "maximum worst-seed throughput ratio",
                "cell ID ascending",
            ],
            "confirmation_metrics_used": False,
            "ood_metrics_used": False,
            "posthoc_diagnostic_metrics_used": False,
        },
        "pad_rate_followup_rule": "warranted only if one cell advances; map allowlisted PAD weights 0/0.3/1 and Loopholing rates 0.5/0.9 on development before any confirmation",
        "automatic_successor": False,
    }
    policy_path = root / "configs/stage1-development-policy.json"
    atomic_json(policy_path, policy)
    launch_graph = {
        "schema_version": 1,
        "stage": "stage1-development",
        "status": "prepared-not-submitted",
        "derived_from_immutable_materialized_graph": True,
        "materialized_graph_sha256": materialized_graph_sha256,
        "materialized_task_file_sha256": materialized_task_sha256,
        "launch_task_file_sha256": sha256(launch_tasks),
        "policy_sha256": sha256(policy_path),
        "manifest_sha256": {
            str(seed): sha256(root / relative) for seed, relative in manifests.items()
        },
        "runtime_data_sha256": EXPECTED_DATA_SHA256,
        "training_runs": 96,
        "unique_sources": 48,
        "automatic_confirmation": False,
        "automatic_ood": False,
        "automatic_hosted": False,
        "automatic_successor": False,
    }
    atomic_json(root / "configs/stage1-development-launch-graph.json", launch_graph)
    atomic_text(
        root / "status/stage1-development.execution-state.txt",
        "prepared:pending-cpu-contracts:not-submitted\n",
    )
    return launch_graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--frozen-development-root", required=True, type=Path)
    parser.add_argument("--partition-attestation", required=True, type=Path)
    args = parser.parse_args()
    result = prepare(
        args.run_root.resolve(),
        args.frozen_development_root.resolve(),
        args.partition_attestation.resolve(),
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
