#!/usr/bin/env python3
"""Generate the exact two-cell wave-2 confirmation graph and isolated data root."""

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

CONFIG_IDS = ("N1", "U1")
CELL_IDS = ("N1-k010", "U1-k010")
SEEDS = (769, 773, 787, 797)
VARIANTS = ("nextlat-full", "nextlat-zero")
EXPECTED_STAGE1_ANALYSIS_SHA256 = (
    "2f04759ae25f0cea49cea4792f1386a55f3554095088c6ef622e0cc8b53b9b06"
)
EXPECTED_STAGE1_GRAPH_SHA256 = (
    "4ceca203a690c87b034c6298a21b5634f7110acc3bd184ca6f9b479c7d25b7fb"
)
EXPECTED_STAGE1_OUTPUT_SHA256 = (
    "00b41396e0738d2b309cee4c206c4dc333b8294654d0e8286e95ef76feafa70d"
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
    "N1-k010": {
        "nextlat-full": "e7890acfab8c35a28062ed8c42a385951f915249e6947f9edd2e8ecc9a2bc185",
        "nextlat-zero": "15e9b61c5d33b8a0247b97267a2463dc561ed56818a4b6b4f84c6a84678a4b6b",
    },
    "U1-k010": {
        "nextlat-full": "92a440a01680ed58bf324f16a53e873d3f27bf294a26aced7de5c7a463c9dd35",
        "nextlat-zero": "9c5020a6518ed4db39b6dd54a6ddb1eafceb8516dd050d0879ccae1c148c66a9",
    },
}
TASK_FIELDS = (
    "run_id",
    "cell_id",
    "source_id",
    "config_id",
    "family",
    "optimizer_kind",
    "seed",
    "variant",
    "pair_id",
    "kl_weight",
    "learning_rate",
    "beta1",
    "beta2",
    "weight_decay",
    "beta3",
    "alpha",
    "optimizer_warmup",
    "ns_steps",
    "precondition_frequency",
    "max_preconditioner_dim",
    "beta2_decay",
    "momentum_decay",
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


def normalized_cell(value: dict[str, Any]) -> dict[str, Any]:
    betas = value.get("betas", [0.9, 0.98])
    return {
        "cell_id": str(value["cell_id"]),
        "id": str(value["id"]),
        "family": str(value["family"]),
        "kind": str(value["kind"]),
        "kl_weight": float(value["kl_weight"]),
        "lr": float(value["lr"]),
        "betas": [float(betas[0]), float(betas[1])],
        "weight_decay": float(value["weight_decay"]),
        "beta3": float(value.get("beta3", 0.9999)),
        "alpha": float(value.get("alpha", 0.0)),
        "optimizer_warmup": int(value.get("optimizer_warmup", 0)),
        "ns_steps": int(value.get("ns_steps", 0)),
        "precondition_frequency": int(value.get("precondition_frequency", 0)),
        "max_preconditioner_dim": int(value.get("max_preconditioner_dim", 0)),
        "beta2_decay": float(value.get("beta2_decay", -0.8)),
        "momentum_decay": float(value.get("momentum_decay", 0.004)),
    }


def validate_pair_sources(cell: dict[str, Any], full: str, zero: str) -> None:
    differences = [
        (left, right)
        for left, right in zip(zero.splitlines(), full.splitlines(), strict=True)
        if left != right
    ]
    if differences != [("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.1")]:
        raise ValueError(
            f"{cell['cell_id']} source pair differs beyond exact KL treatment"
        )
    for text, weight in ((full, 0.1), (zero, 0.0)):
        required = (
            f"LEARNING_RATE = {cell['lr']!r}",
            f"WEIGHT_DECAY = {cell['weight_decay']!r}",
            f'OPTIMIZER_VARIANT = "{cell["id"]}"',
            f'OPTIMIZER_KIND = "{cell["kind"]}"',
            f"MUON_NS_STEPS = {cell['ns_steps']}",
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
            raise ValueError(f"{cell['cell_id']} source contract missing: {missing}")
        ast.parse(text)


def validate_spec(spec: dict[str, Any]) -> list[dict[str, Any]]:
    if tuple(spec.get("seeds", [])) != SEEDS:
        raise ValueError("fresh confirmation seed contract changed")
    cells = [normalized_cell(item) for item in spec.get("cells", [])]
    if (
        tuple(item["id"] for item in cells) != CONFIG_IDS
        or tuple(item["cell_id"] for item in cells) != CELL_IDS
    ):
        raise ValueError("two advancing cell identities/order changed")
    expected_cells = [
        {
            "cell_id": "N1-k010",
            "id": "N1",
            "family": "capturable_nadam",
            "kind": "capturable_nadam",
            "kl_weight": 0.1,
            "lr": 0.0006,
            "betas": [0.9, 0.98],
            "weight_decay": 0.015,
            "beta3": 0.9999,
            "alpha": 0.0,
            "optimizer_warmup": 0,
            "ns_steps": 0,
            "precondition_frequency": 0,
            "max_preconditioner_dim": 0,
            "beta2_decay": -0.8,
            "momentum_decay": 0.004,
        },
        {
            "cell_id": "U1-k010",
            "id": "U1",
            "family": "native_muon",
            "kind": "native_muon",
            "kl_weight": 0.1,
            "lr": 0.002,
            "betas": [0.9, 0.98],
            "weight_decay": 0.0045,
            "beta3": 0.9999,
            "alpha": 0.0,
            "optimizer_warmup": 0,
            "ns_steps": 3,
            "precondition_frequency": 0,
            "max_preconditioner_dim": 0,
            "beta2_decay": -0.8,
            "momentum_decay": 0.004,
        },
    ]
    if cells != expected_cells:
        raise ValueError("pinned optimizer-specific configurations changed")
    if spec.get("expected") != {
        "configuration_count": 2,
        "standalone_source_count": 4,
        "pair_count": 8,
        "task_count": 16,
        "gpu_count": 8,
        "maximum_concurrent_tasks": 8,
        "waves": 2,
    }:
        raise ValueError("bounded 16-run confirmation contract changed")
    if spec.get("selection") != {
        "maximum_selected_cells": 1,
        "eligible_rank_order": [
            "aggregate confirmation exact-correct delta descending",
            "positive confirmation seed count descending",
            "mean confirmation token loss delta ascending",
            "mean auxiliary target ratio ascending",
            "mean tail diffusion ratio ascending",
            "optimizer ID ascending",
        ],
        "selection_partition": "frozen 50-example confirmation ID only",
    }:
        raise ValueError("confirmation-only capped selection contract changed")
    return cells


def initialize(args) -> None:
    root = Path(args.run_root).resolve()
    spec_path = Path(args.spec).resolve()
    stage1_root = Path(args.stage1_root).resolve()
    partition_root = Path(args.frozen_partition_root).resolve()
    source_data_root = Path(args.source_data_root).resolve()
    base_manifest_path = Path(args.base_manifest).resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    cells = validate_spec(spec)

    predecessor_paths = {
        "analysis": stage1_root / "analysis/stage1-wave2-paired-selection.json",
        "graph": stage1_root / "configs/stage1-wave2-graph.json",
        "output": stage1_root / "env/stage1-wave2-output-sha256.txt",
    }
    expected_hashes = {
        "analysis": EXPECTED_STAGE1_ANALYSIS_SHA256,
        "graph": EXPECTED_STAGE1_GRAPH_SHA256,
        "output": EXPECTED_STAGE1_OUTPUT_SHA256,
    }
    for key, path in predecessor_paths.items():
        if sha256(path) != expected_hashes[key]:
            raise ValueError(f"frozen wave-2 Stage-1 {key} hash changed")
    predecessor = json.loads(predecessor_paths["analysis"].read_text(encoding="utf-8"))
    advanced = predecessor.get("advanced", [])
    if not (
        predecessor.get("status") == "completed"
        and predecessor.get("selection_status") == "advance"
        and predecessor.get("advanced_count") == 2
        and [item.get("cell_id") for item in advanced] == list(CELL_IDS)
        and [item.get("config_id") for item in advanced] == list(CONFIG_IDS)
        and all(float(item.get("kl_weight")) == 0.1 for item in advanced)
        and predecessor.get("confirmation_examples_accessed") == 0
        and predecessor.get("ood_examples_accessed") == 0
    ):
        raise ValueError(
            "predecessor did not advance exactly N1-k010/U1-k010 without held-out access"
        )

    partition_attestation = partition_root / "configs/id-partition-attestation.json"
    confirmation_path = partition_root / "partitions/confirmation-id.jsonl"
    if sha256(partition_attestation) != EXPECTED_PARTITION_ATTESTATION_SHA256:
        raise ValueError("frozen partition attestation changed")
    if sha256(confirmation_path) != EXPECTED_CONFIRMATION_SHA256:
        raise ValueError("frozen confirmation JSONL changed")
    attestation = json.loads(partition_attestation.read_text(encoding="utf-8"))
    if not (
        attestation.get("status") == "frozen"
        and attestation.get("outcomes_consulted") is False
        and attestation.get("confirmation_examples") == 50
        and attestation.get("confirmation_per_time_steps")
        == {"1": 16, "2": 17, "3": 17}
        and attestation.get("confirmation_ids_sha256")
        == EXPECTED_CONFIRMATION_IDS_SHA256
    ):
        raise ValueError("frozen confirmation attestation contract changed")
    confirmation_lines = confirmation_path.read_text(encoding="utf-8").splitlines()
    confirmation_ids = {json.loads(line)["instance_id"] for line in confirmation_lines}
    ids_sha256 = hashlib.sha256(
        ("\n".join(sorted(confirmation_ids)) + "\n").encode()
    ).hexdigest()
    if (
        len(confirmation_lines) != 50
        or len(confirmation_ids) != 50
        or ids_sha256 != EXPECTED_CONFIRMATION_IDS_SHA256
    ):
        raise ValueError("confirmation partition identity/coverage changed")
    train_path = source_data_root / "train.jsonl"
    if sha256(train_path) != EXPECTED_TRAIN_SHA256:
        raise ValueError("frozen training JSONL changed")

    data_root = root / "data/confirmation-id"
    data_root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(train_path, data_root / "train.jsonl")
    shutil.copyfile(confirmation_path, data_root / "test.jsonl")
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
    runtime_files = sorted(path.name for path in data_root.iterdir())
    if runtime_files != ["dataset_config.json", "test.jsonl", "train.jsonl"]:
        raise ValueError("runtime data root contains an unexpected file")
    confirmation_attestation = {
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
        "runtime_data_root_files": runtime_files,
        "development_examples_present": 0,
        "ood_examples_present": 0,
        "development_access": "prohibited-not-present",
        "ood_access": "prohibited-not-present",
        "confirmation_outcomes_consulted_during_partitioning": False,
    }
    partition_output = root / "configs/confirmation-partition-attestation.json"
    atomic_json(partition_output, confirmation_attestation)

    source_paths: dict[tuple[str, str], Path] = {}
    source_hashes: dict[str, dict[str, str]] = {}
    for cell in cells:
        source_hashes[cell["cell_id"]] = {}
        texts = {}
        for variant in VARIANTS:
            short = "full" if variant == "nextlat-full" else "zero"
            predecessor_source = (
                stage1_root
                / "submissions/wave2-stage1"
                / f"{cell['id'].lower()}-k010-{short}.py"
            )
            expected_hash = EXPECTED_SOURCES[cell["cell_id"]][variant]
            if sha256(predecessor_source) != expected_hash:
                raise ValueError(f"frozen {cell['cell_id']}/{variant} source changed")
            destination = (
                root
                / "submissions/wave2-stage2"
                / f"{cell['id'].lower()}-k010-{short}.py"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(predecessor_source, destination)
            if sha256(destination) != expected_hash:
                raise ValueError("copied optimizer-specific source hash changed")
            source_paths[(cell["cell_id"], variant)] = destination.relative_to(root)
            source_hashes[cell["cell_id"]][variant] = expected_hash
            texts[variant] = destination.read_text(encoding="utf-8")
        validate_pair_sources(cell, texts["nextlat-full"], texts["nextlat-zero"])

    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    if not (
        float(base_manifest["runtime"]["total_training_time_seconds"]) == 60.0
        and base_manifest["runtime"]["device"] == "cuda:0"
    ):
        raise ValueError("official 60-second cuda:0 manifest changed")
    manifest_paths = {}
    for seed in SEEDS:
        manifest = json.loads(json.dumps(base_manifest))
        manifest["name"] = f"squaring-mod-easy-e1-wave2-confirmation-seed{seed}"
        manifest["data"]["data_root"] = str(data_root)
        manifest["runtime"]["seeds"] = [seed]
        path = root / "manifests" / f"h100_easy_e1-wave2-confirmation-seed{seed}.json"
        atomic_json(path, manifest)
        manifest_paths[seed] = path.relative_to(root)

    rows = []
    order = 0
    for seed_index, seed in enumerate(SEEDS):
        for cell_index, cell in enumerate(cells):
            variants = (
                VARIANTS
                if (seed_index + cell_index) % 2 == 0
                else tuple(reversed(VARIANTS))
            )
            for variant in variants:
                short = "full" if variant == "nextlat-full" else "zero"
                rows.append(
                    {
                        "run_id": f"s2w2-{cell['id'].lower()}-k010-{short}-seed{seed}",
                        "cell_id": cell["cell_id"],
                        "source_id": f"{cell['cell_id']}-{short}",
                        "config_id": cell["id"],
                        "family": cell["family"],
                        "optimizer_kind": cell["kind"],
                        "seed": str(seed),
                        "variant": variant,
                        "pair_id": f"{cell['id'].lower()}-k010-seed{seed}",
                        "kl_weight": repr(cell["kl_weight"]),
                        "learning_rate": repr(cell["lr"]),
                        "beta1": repr(cell["betas"][0]),
                        "beta2": repr(cell["betas"][1]),
                        "weight_decay": repr(cell["weight_decay"]),
                        "beta3": repr(cell["beta3"]),
                        "alpha": repr(cell["alpha"]),
                        "optimizer_warmup": str(cell["optimizer_warmup"]),
                        "ns_steps": str(cell["ns_steps"]),
                        "precondition_frequency": str(cell["precondition_frequency"]),
                        "max_preconditioner_dim": str(cell["max_preconditioner_dim"]),
                        "beta2_decay": repr(cell["beta2_decay"]),
                        "momentum_decay": repr(cell["momentum_decay"]),
                        "source": str(source_paths[(cell["cell_id"], variant)]),
                        "manifest": str(manifest_paths[seed]),
                        "grid_order": str(order),
                    }
                )
                order += 1
    expected_coverage = Counter(
        {
            (cell, seed, variant): 1
            for cell in CELL_IDS
            for seed in SEEDS
            for variant in VARIANTS
        }
    )
    if (
        len(rows) != 16
        or len({row["run_id"] for row in rows}) != 16
        or Counter((row["cell_id"], int(row["seed"]), row["variant"]) for row in rows)
        != expected_coverage
    ):
        raise ValueError("exact 16-task paired confirmation graph changed")
    task_path = root / "configs/stage2-wave2-tasks.tsv"
    write_tsv(task_path, rows)

    inputs_root = root / "inputs"
    inputs_root.mkdir(parents=True, exist_ok=True)
    advancement_attestation = {
        "schema_version": 1,
        "status": "attested-stage1-advancement-only",
        "source_analysis_sha256": EXPECTED_STAGE1_ANALYSIS_SHA256,
        "source_graph_sha256": EXPECTED_STAGE1_GRAPH_SHA256,
        "source_output_manifest_sha256": EXPECTED_STAGE1_OUTPUT_SHA256,
        "advanced": [
            {
                "selection_rank": int(item["selection_rank"]),
                "cell_id": item["cell_id"],
                "config_id": item["config_id"],
                "family": item["family"],
                "optimizer_kind": item["optimizer_kind"],
                "kl_weight": float(item["kl_weight"]),
            }
            for item in advanced
        ],
        "advanced_count": 2,
        "confirmation_examples_accessed_by_stage1": 0,
        "ood_examples_accessed_by_stage1": 0,
        "development_metrics_copied": False,
        "development_artifacts_copied": False,
        "use": "eligibility and source identity only",
    }
    advancement_path = inputs_root / "stage1-wave2-advancement-attestation.json"
    atomic_json(advancement_path, advancement_attestation)
    for name, source in (
        ("stage1-wave2-graph.json", predecessor_paths["graph"]),
        ("frozen-id-partition-attestation.json", partition_attestation),
    ):
        shutil.copyfile(source, inputs_root / name)
    graph = {
        "schema_version": 1,
        "campaign_id": spec["campaign_id"],
        "status": "prepared-not-launched",
        "architecture": spec["architecture"],
        "cell_ids": list(CELL_IDS),
        "configuration_ids": list(CONFIG_IDS),
        "families": [cell["family"] for cell in cells],
        "optimizer_kinds": [cell["kind"] for cell in cells],
        "kl_weight": 0.1,
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "task_count": 16,
        "pair_count": 8,
        "standalone_source_count": 4,
        "gpu_count": 8,
        "maximum_concurrent_tasks": 8,
        "waves": 2,
        "treatment": spec["treatment"],
        "confirmation_gates": spec["confirmation_gates"],
        "selection": spec["selection"],
        "stage1_analysis_sha256": EXPECTED_STAGE1_ANALYSIS_SHA256,
        "stage1_graph_sha256": EXPECTED_STAGE1_GRAPH_SHA256,
        "stage1_output_manifest_sha256": EXPECTED_STAGE1_OUTPUT_SHA256,
        "stage1_advancement_attestation_sha256": sha256(advancement_path),
        "development_metrics_copied": False,
        "development_artifacts_copied": False,
        "confirmation_partition_attestation_sha256": sha256(partition_output),
        "task_file_sha256": sha256(task_path),
        "source_sha256": source_hashes,
        "evaluation_partition": "frozen 50-example confirmation ID only",
        "development_access": False,
        "ood_access": False,
        "conflict_method_materialization": False,
        "conflict_method_launch": False,
        "hosted_submission": False,
    }
    atomic_json(root / "configs/stage2-wave2-graph.json", graph)
    print(json.dumps(graph, sort_keys=True, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--stage1-root", required=True)
    parser.add_argument("--frozen-partition-root", required=True)
    parser.add_argument("--base-manifest", required=True)
    parser.add_argument("--source-data-root", required=True)
    initialize(parser.parse_args())


if __name__ == "__main__":
    main()
