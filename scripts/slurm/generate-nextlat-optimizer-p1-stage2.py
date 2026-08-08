#!/usr/bin/env python3
"""Generate the exact L1 paired Stage-2 confirmation graph and isolated data root."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

CONFIG_ID = "L1"
FAMILY = "lion"
OPTIMIZER_KIND = "lion"
SEEDS = (619, 631, 641, 643)
VARIANTS = ("nextlat-full", "nextlat-zero")
EXPECTED_STAGE1_ANALYSIS_SHA256 = (
    "4b6ff027dd587964c580fb111fef3db5c1903bd7ceef4e2f2b777bbc96f663df"
)
EXPECTED_STAGE1_GRAPH_SHA256 = (
    "cb7d085a82a09f5d554f52d98b677e988b35fc9ab7258ea54ff77725f04348fc"
)
EXPECTED_STAGE1_OUTPUT_MANIFEST_SHA256 = (
    "015b6840467e9379fa1361995117e3fa51fd7026a7603c2ea10f86d1b7492a4a"
)
EXPECTED_PARTITION_ATTESTATION_SHA256 = (
    "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7"
)
EXPECTED_CONFIRMATION_SHA256 = (
    "89649df26784a6573e3992707d7eab1f9f1f2ec249e6f6ece19681fe34fba609"
)
EXPECTED_CONFIRMATION_IDS_SHA256 = (
    "80f3c1509bef3e227c9a6b94126d6dd5a7b7599886170f51b4cb9f96eab81f16"
)
EXPECTED_TRAIN_SHA256 = (
    "d64fae6d2077b40db4dd962624dfa9575a072e8fa4950470aeeff081b0cd3146"
)
EXPECTED_SOURCES = {
    "nextlat-full": "fa2e960d89d6e362e5865b89b25ab8410aaccde526419be1f0a9be13bf5e1ca4",
    "nextlat-zero": "80ad325d4134aa16ccf1277f67d264cc945c3ac6f44da8557c087f8d05844b43",
}
TASK_FIELDS = (
    "run_id",
    "config_id",
    "family",
    "optimizer_kind",
    "seed",
    "variant",
    "pair_id",
    "learning_rate",
    "beta1",
    "beta2",
    "weight_decay",
    "ns_steps",
    "source",
    "manifest",
    "grid_order",
)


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


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(
        path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, TASK_FIELDS, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def validate_pair_sources(full: str, zero: str) -> None:
    full_lines, zero_lines = full.splitlines(), zero.splitlines()
    differences = [
        (left, right)
        for left, right in zip(zero_lines, full_lines, strict=True)
        if left != right
    ]
    if differences != [("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.1")]:
        raise ValueError(f"L1 pair differs beyond exact KL treatment: {differences}")
    for text, weight in ((full, 0.1), (zero, 0.0)):
        required = (
            "LEARNING_RATE = 0.0001",
            "WEIGHT_DECAY = 0.09",
            "BETAS = (0.9, 0.99)",
            'OPTIMIZER_VARIANT = "L1"',
            'OPTIMIZER_KIND = "lion"',
            "LATENT_LOSS_WEIGHT = 0.0",
            f"DECODER_KL_WEIGHT = {weight!r}",
            'AUXILIARY_REMEDY = "R2"',
            'AUXILIARY_SCHEDULE = "linear_1_250"',
            "return min(max(call / 250, 0.0), 1.0)",
            "AUXILIARY_GRADIENT_SCALE = 1.0",
            'LR_SCHEDULE = "constant"',
        )
        missing = [fragment for fragment in required if fragment not in text]
        if missing:
            raise ValueError(f"L1 source contract missing: {missing}")
        ast.parse(text)


def validate_spec_and_predecessor(spec: dict, stage1_root: Path) -> dict:
    stage = spec.get("stage2", {})
    if (
        tuple(stage.get("seeds", [])) != SEEDS
        or stage.get("configuration") != CONFIG_ID
    ):
        raise ValueError("Stage-2 L1/fresh-seed contract changed")
    if stage.get("expected") != {
        "configuration_count": 1,
        "standalone_source_count": 2,
        "pair_count": 4,
        "task_count": 8,
        "gpu_count": 8,
        "waves": 1,
    }:
        raise ValueError("bounded Stage-2 size contract changed")
    expected_treatment = {
        "name": "KL-only NextLat",
        "latent_loss_weight": 0.0,
        "decoder_kl_weight": 0.1,
        "auxiliary_remedy": "R2",
        "auxiliary_schedule": "linear_1_250",
        "ramp_start_objective_call": 1,
        "ramp_full_objective_call": 250,
        "auxiliary_gradient_scale": 1.0,
    }
    if stage.get("treatment") != expected_treatment:
        raise ValueError("exact Stage-2 KL-only treatment changed")
    predecessor = stage.get("predecessor", {})
    expected_predecessor = {
        "paired_selection_sha256": EXPECTED_STAGE1_ANALYSIS_SHA256,
        "stage1_graph_sha256": EXPECTED_STAGE1_GRAPH_SHA256,
        "stage1_output_manifest_sha256": EXPECTED_STAGE1_OUTPUT_MANIFEST_SHA256,
        "required_sole_advanced_configuration": CONFIG_ID,
    }
    if predecessor != expected_predecessor:
        raise ValueError("Stage-2 predecessor pins changed")
    paths = {
        "analysis": stage1_root / "analysis/stage1-paired-selection.json",
        "graph": stage1_root / "configs/stage1-graph.json",
        "output_manifest": stage1_root / "env/stage1-output-sha256.txt",
        "partition_attestation": stage1_root / "configs/id-partition-attestation.json",
        "confirmation": stage1_root / "partitions/confirmation-id.jsonl",
    }
    expected_hashes = {
        "analysis": EXPECTED_STAGE1_ANALYSIS_SHA256,
        "graph": EXPECTED_STAGE1_GRAPH_SHA256,
        "output_manifest": EXPECTED_STAGE1_OUTPUT_MANIFEST_SHA256,
        "partition_attestation": EXPECTED_PARTITION_ATTESTATION_SHA256,
        "confirmation": EXPECTED_CONFIRMATION_SHA256,
    }
    for key, path in paths.items():
        if sha256(path) != expected_hashes[key]:
            raise ValueError(f"frozen predecessor {key} hash changed")
    analysis = json.loads(paths["analysis"].read_text(encoding="utf-8"))
    if not (
        analysis.get("status") == "completed"
        and analysis.get("selection_status") == "advance"
        and analysis.get("advanced") == [{"config_id": CONFIG_ID, "family": FAMILY}]
        and analysis.get("advanced_count") == 1
        and analysis.get("confirmation_examples_accessed") == 0
        and analysis.get("ood_examples_accessed") == 0
    ):
        raise ValueError("Stage 1 did not solely advance L1 without held-out access")
    return paths


def initialize(args) -> None:
    root = Path(args.run_root).resolve()
    spec_path = Path(args.spec).resolve()
    stage1_root = Path(args.stage1_root).resolve()
    base_manifest_path = Path(args.base_manifest).resolve()
    source_data_root = Path(args.source_data_root).resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    predecessor_paths = validate_spec_and_predecessor(spec, stage1_root)

    source_config = next(
        item for item in spec["stage0_configurations"] if item["id"] == CONFIG_ID
    )
    if source_config != {
        "id": "L1",
        "family": "lion",
        "kind": "lion",
        "lr": 0.0001,
        "betas": [0.9, 0.99],
        "weight_decay": 0.09,
        "ns_steps": 0,
    }:
        raise ValueError("L1 optimizer configuration changed")

    source_paths = {
        "nextlat-full": stage1_root / "submissions/stage1/l1-lion-full.py",
        "nextlat-zero": stage1_root / "submissions/stage1/l1-lion-zero.py",
    }
    for variant, path in source_paths.items():
        if sha256(path) != EXPECTED_SOURCES[variant]:
            raise ValueError(f"frozen Stage-1 L1 {variant} source changed")
    validate_pair_sources(
        source_paths["nextlat-full"].read_text(encoding="utf-8"),
        source_paths["nextlat-zero"].read_text(encoding="utf-8"),
    )

    predecessor_attestation = json.loads(
        predecessor_paths["partition_attestation"].read_text(encoding="utf-8")
    )
    frozen = spec["stage2"]["frozen_confirmation_partition"]
    if frozen != {
        "predecessor_attestation_sha256": EXPECTED_PARTITION_ATTESTATION_SHA256,
        "confirmation_jsonl_sha256": EXPECTED_CONFIRMATION_SHA256,
        "confirmation_ids_sha256": EXPECTED_CONFIRMATION_IDS_SHA256,
        "confirmation_examples": 50,
        "confirmation_per_time_steps": {"1": 16, "2": 17, "3": 17},
        "development_reuse": False,
        "ood_access": False,
    }:
        raise ValueError("frozen confirmation partition pins changed")
    if not (
        predecessor_attestation.get("status") == "frozen"
        and predecessor_attestation.get("outcomes_consulted") is False
        and predecessor_attestation.get("confirmation_jsonl_sha256")
        == EXPECTED_CONFIRMATION_SHA256
        and predecessor_attestation.get("confirmation_ids_sha256")
        == EXPECTED_CONFIRMATION_IDS_SHA256
        and predecessor_attestation.get("confirmation_examples") == 50
        and predecessor_attestation.get("confirmation_per_time_steps")
        == {"1": 16, "2": 17, "3": 17}
    ):
        raise ValueError("predecessor frozen partition attestation changed")
    confirmation_lines = (
        predecessor_paths["confirmation"].read_text(encoding="utf-8").splitlines()
    )
    if len(confirmation_lines) != 50:
        raise ValueError("confirmation partition is not exactly 50 examples")
    confirmation_ids = {json.loads(line)["instance_id"] for line in confirmation_lines}
    if len(confirmation_ids) != 50:
        raise ValueError("confirmation instance IDs are not unique")
    ids_hash = hashlib.sha256(
        ("\n".join(sorted(confirmation_ids)) + "\n").encode()
    ).hexdigest()
    if ids_hash != EXPECTED_CONFIRMATION_IDS_SHA256:
        raise ValueError("confirmation instance-ID hash changed")
    train_path = source_data_root / "train.jsonl"
    if sha256(train_path) != EXPECTED_TRAIN_SHA256:
        raise ValueError("frozen training data hash changed")

    data_root = root / "data/confirmation-id"
    data_root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(train_path, data_root / "train.jsonl")
    shutil.copyfile(predecessor_paths["confirmation"], data_root / "test.jsonl")
    atomic_json(
        data_root / "dataset_config.json",
        {
            "dataset_kind": "squaring_mod",
            "data_format": "separate_input_output",
            "vocab_size": 17,
            "max_seq_len": 13,
            "num_examples": 650,
            "split_counts": {"train": 600, "test": 50},
            "partition_role": "training plus frozen confirmation ID only",
            "development_present": False,
            "ood_present": False,
        },
    )
    if sorted(path.name for path in data_root.iterdir()) != [
        "dataset_config.json",
        "test.jsonl",
        "train.jsonl",
    ]:
        raise ValueError("Stage-2 runtime data root contains an unexpected file")

    attestation = {
        "schema_version": 1,
        "status": "frozen-confirmation-runtime",
        "predecessor_partition_attestation_sha256": EXPECTED_PARTITION_ATTESTATION_SHA256,
        "predecessor_confirmation_jsonl_sha256": EXPECTED_CONFIRMATION_SHA256,
        "predecessor_confirmation_ids_sha256": EXPECTED_CONFIRMATION_IDS_SHA256,
        "runtime_confirmation_jsonl_sha256": sha256(data_root / "test.jsonl"),
        "runtime_train_jsonl_sha256": sha256(data_root / "train.jsonl"),
        "confirmation_examples": 50,
        "confirmation_per_time_steps": {"1": 16, "2": 17, "3": 17},
        "runtime_data_root": str(data_root),
        "runtime_data_root_files": sorted(path.name for path in data_root.iterdir()),
        "development_examples_present": 0,
        "ood_examples_present": 0,
        "development_access": "prohibited-not-present",
        "ood_access": "prohibited-not-present",
        "confirmation_outcomes_consulted_during_partitioning": False,
    }
    atomic_json(root / "configs/confirmation-partition-attestation.json", attestation)

    copied_sources = {}
    for variant, source_path in source_paths.items():
        short = "full" if variant == "nextlat-full" else "zero"
        relative = f"submissions/stage2/l1-lion-{short}.py"
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, destination)
        copied_sources[variant] = relative
        if sha256(destination) != EXPECTED_SOURCES[variant]:
            raise ValueError("copied Stage-2 source hash differs")

    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    if not (
        float(base_manifest["runtime"]["total_training_time_seconds"]) == 60.0
        and base_manifest["runtime"]["device"] == "cuda:0"
    ):
        raise ValueError("official 60-second cuda:0 manifest contract changed")
    for seed in SEEDS:
        manifest = json.loads(json.dumps(base_manifest))
        manifest["name"] = f"squaring-mod-easy-e1-confirmation-id-seed{seed}"
        manifest["data"]["data_root"] = str(data_root)
        manifest["runtime"]["seeds"] = [seed]
        atomic_json(
            root / "manifests" / f"h100_easy_e1-confirmation-seed{seed}.json",
            manifest,
        )

    rows = []
    order = 0
    for seed_index, seed in enumerate(SEEDS):
        variants = VARIANTS if seed_index % 2 == 0 else tuple(reversed(VARIANTS))
        for variant in variants:
            short = "full" if variant == "nextlat-full" else "zero"
            rows.append(
                {
                    "run_id": f"s2-l1-{short}-seed{seed}",
                    "config_id": CONFIG_ID,
                    "family": FAMILY,
                    "optimizer_kind": OPTIMIZER_KIND,
                    "seed": str(seed),
                    "variant": variant,
                    "pair_id": f"l1-seed{seed}",
                    "learning_rate": repr(source_config["lr"]),
                    "beta1": repr(source_config["betas"][0]),
                    "beta2": repr(source_config["betas"][1]),
                    "weight_decay": repr(source_config["weight_decay"]),
                    "ns_steps": str(source_config["ns_steps"]),
                    "source": copied_sources[variant],
                    "manifest": f"manifests/h100_easy_e1-confirmation-seed{seed}.json",
                    "grid_order": str(order),
                }
            )
            order += 1
    if len(rows) != 8 or len({row["run_id"] for row in rows}) != 8:
        raise ValueError("exact eight-task Stage-2 graph changed")
    if Counter((int(row["seed"]), row["variant"]) for row in rows) != Counter(
        {(seed, variant): 1 for seed in SEEDS for variant in VARIANTS}
    ):
        raise ValueError("Stage-2 paired seed coverage changed")
    task_path = root / "configs/stage2-tasks.tsv"
    write_tsv(task_path, rows)

    inputs_root = root / "inputs"
    inputs_root.mkdir(parents=True, exist_ok=True)
    for name, source in (
        ("stage1-paired-selection.json", predecessor_paths["analysis"]),
        ("stage1-graph.json", predecessor_paths["graph"]),
        (
            "stage1-id-partition-attestation.json",
            predecessor_paths["partition_attestation"],
        ),
    ):
        shutil.copyfile(source, root / "inputs" / name)
    graph = {
        "schema_version": 1,
        "campaign_id": spec["stage2"]["campaign_id"],
        "status": "prepared-not-launched",
        "architecture": spec["architecture"],
        "configuration_id": CONFIG_ID,
        "family": FAMILY,
        "optimizer_kind": OPTIMIZER_KIND,
        "learning_rate": source_config["lr"],
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "task_count": 8,
        "pair_count": 4,
        "standalone_source_count": 2,
        "gpu_count": 8,
        "waves": 1,
        "treatment": spec["stage2"]["treatment"],
        "confirmation_gates": spec["stage2"]["confirmation_gates"],
        "stage1_analysis_sha256": EXPECTED_STAGE1_ANALYSIS_SHA256,
        "stage1_graph_sha256": EXPECTED_STAGE1_GRAPH_SHA256,
        "stage1_output_manifest_sha256": EXPECTED_STAGE1_OUTPUT_MANIFEST_SHA256,
        "confirmation_partition_attestation_sha256": sha256(
            root / "configs/confirmation-partition-attestation.json"
        ),
        "task_file_sha256": sha256(task_path),
        "source_sha256": EXPECTED_SOURCES,
        "evaluation_partition": "frozen 50-example confirmation ID only",
        "development_reuse": False,
        "ood_access": False,
        "automatic_conflict_method_launch": False,
        "hosted_submission": False,
    }
    atomic_json(root / "configs/stage2-graph.json", graph)
    print(json.dumps(graph, sort_keys=True, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--stage1-root", required=True)
    parser.add_argument("--base-manifest", required=True)
    parser.add_argument("--source-data-root", required=True)
    initialize(parser.parse_args())


if __name__ == "__main__":
    main()
