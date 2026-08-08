#!/usr/bin/env python3
"""Materialize the sole-cell, four-seed batch/optimizer confirmation graph."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

CELL_ID = "U-b128-lr06"
SEEDS = (887, 907, 911, 919)
FINAL_SEEDS = (929, 937, 941, 947, 953, 967)
VARIANTS = ("nextlat-full", "nextlat-zero")
EXPECTED = {
    "selection": "6fc8054e45c0878bf06f9d293aec8eb0b9ef2b4662952d0289fa275b1c1b19f6",
    "lifecycle": "4dd2bb71590f6c9ddec562c13357076fb1f04a714d090e36234bdee04722cd2c",
    "graph": "3e49c42d1f24e7a96f7d48dc2a1b1a5bf4d1c1eaf437542c269194e266e599fc",
    "tasks": "f0670d5c1955eb2824f7a344e5c8421c1a257f5b59e777034128af858bbb8117",
    "immutable": "3405612aafc790b7114b0323121f652bcdfba0ad5ecd35a93031634dcfb7481b",
    "output": "17257c68871bceb2ab284ecd329721798f293d3f84fe26bef9d3954aec67743c",
    "partition": "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7",
    "confirmation": "89649df26784a6573e3992707d7eab1f9f1f2ec249e6f6ece19681fe34fba609",
    "confirmation_ids": "80f3c1509bef3e227c9a6b94126d6dd5a7b7599886170f51b4cb9f96eab81f16",
    "train": "d64fae6d2077b40db4dd962624dfa9575a072e8fa4950470aeeff081b0cd3146",
    "full_source": "d40f14807b35d823c88a882f83969830aaac3befad8ab345eca117e43040cd13",
    "zero_source": "b9cd88d66af2c3ff566788ec6b4d198ab819d4adf95747ad98b114b158b55753",
}
FIELDS = (
    "run_id",
    "cell_id",
    "source_id",
    "config_id",
    "family",
    "optimizer_kind",
    "batch_size",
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


def atomic_json(path: Path, payload: object) -> None:
    atomic_text(
        path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def validate_spec(spec: dict) -> None:
    if tuple(spec.get("seeds", ())) != SEEDS:
        raise ValueError("fresh four-seed confirmation contract changed")
    if tuple(spec.get("final_replication", {}).get("seeds", ())) != FINAL_SEEDS:
        raise ValueError("prespecified six final-replication seeds changed")
    if spec.get("cell") != {
        "cell_id": CELL_ID,
        "family": "native_muon",
        "kind": "native_muon",
        "batch_size": 128,
        "kl_weight": 0.1,
        "lr": 0.0006,
        "betas": [0.9, 0.98],
        "weight_decay": 0.03,
        "ns_steps": 3,
    }:
        raise ValueError("sole advancing cell contract changed")
    if spec.get("expected") != {
        "configuration_count": 1,
        "standalone_source_count": 2,
        "pair_count": 4,
        "task_count": 8,
        "gpu_count": 8,
        "maximum_concurrent_tasks": 8,
        "waves": 1,
    }:
        raise ValueError("bounded eight-run graph changed")
    if spec.get("dataloader_accounting") != {
        "drop_last": True,
        "physical_train_examples": 600,
        "train_batch_size": 128,
        "batches_per_cycle": 4,
        "examples_per_complete_cycle": 512,
        "discarded_examples_per_complete_cycle": 88,
        "require_multiple_cycles": True,
        "report_steps_per_second": True,
        "report_examples_per_second": True,
    }:
        raise ValueError("batch-128 cycling contract changed")


def validate_pair(full: str, zero: str) -> None:
    differences = [
        (left, right)
        for left, right in zip(zero.splitlines(), full.splitlines(), strict=True)
        if left != right
    ]
    if differences != [("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.1")]:
        raise ValueError("confirmation source pair differs beyond exact KL treatment")
    for text, weight in ((full, 0.1), (zero, 0.0)):
        required = (
            "TRAIN_BATCH_SIZE = 128",
            "LEARNING_RATE = 0.0006",
            "WEIGHT_DECAY = 0.03",
            f"DECODER_KL_WEIGHT = {weight!r}",
            'OPTIMIZER_VARIANT = "U-b128-lr06"',
            'OPTIMIZER_KIND = "native_muon"',
            "MUON_NS_STEPS = 3",
            "LATENT_LOSS_WEIGHT = 0.0",
            'AUXILIARY_REMEDY = "R2"',
            'AUXILIARY_SCHEDULE = "linear_1_250"',
            "return min(max(call / 250, 0.0), 1.0)",
            "AUXILIARY_GRADIENT_SCALE = 1.0",
            'LR_SCHEDULE = "constant"',
        )
        missing = [fragment for fragment in required if fragment not in text]
        if missing:
            raise ValueError(f"source contract missing: {missing}")
        ast.parse(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--predecessor-root", required=True)
    parser.add_argument("--frozen-partition-root", required=True)
    parser.add_argument("--source-data-root", required=True)
    parser.add_argument("--base-manifest", required=True)
    args = parser.parse_args()

    root = Path(args.run_root).resolve()
    predecessor = Path(args.predecessor_root).resolve()
    partition_root = Path(args.frozen_partition_root).resolve()
    source_data = Path(args.source_data_root).resolve()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    validate_spec(spec)

    predecessor_paths = {
        "selection": predecessor / "analysis/batch-optimizer-selection.json",
        "lifecycle": predecessor / "analysis/batch-optimizer-lifecycle-resolution.json",
        "graph": predecessor / "configs/batch-optimizer-graph.json",
        "tasks": predecessor / "configs/batch-optimizer-tasks.tsv",
        "immutable": predecessor / "env/immutable-sha256.txt",
        "output": predecessor / "env/batch-optimizer-resolved-output-sha256.txt",
    }
    for name, path in predecessor_paths.items():
        if sha256(path) != EXPECTED[name]:
            raise ValueError(f"frozen predecessor {name} hash changed")
    if (
        predecessor / "status/batch-optimizer.final-execution-state.txt"
    ).read_text().strip() != "completed:passed-after-lifecycle-aware-analysis":
        raise ValueError("predecessor final execution state changed")
    if (
        predecessor / "status/batch-optimizer.final-overall.exit-code"
    ).read_text().strip() != "0":
        raise ValueError("predecessor final exit code changed")
    selected = json.loads(predecessor_paths["selection"].read_text(encoding="utf-8"))
    advanced = selected.get("advanced", [])
    if not (
        selected.get("status") == "completed"
        and selected.get("selection_status") == "advance"
        and selected.get("advanced_count") == 1
        and len(advanced) == 1
        and advanced[0].get("cell_id") == CELL_ID
        and advanced[0].get("family") == "native_muon"
        and advanced[0].get("optimizer_kind") == "native_muon"
        and advanced[0].get("batch_size") == 128
        and float(advanced[0].get("learning_rate")) == 0.0006
        and float(advanced[0].get("kl_weight")) == 0.1
        and advanced[0].get("source_sha256") == EXPECTED["full_source"]
        and selected.get("confirmation_examples_accessed") == 0
        and selected.get("ood_examples_accessed") == 0
    ):
        raise ValueError("predecessor did not advance exactly the pinned sole cell")
    resolution = json.loads(predecessor_paths["lifecycle"].read_text(encoding="utf-8"))
    if not (
        resolution.get("status") == "resolved:completed"
        and resolution.get("selection_status") == "advance-one"
        and resolution.get("successful_official_run_count") == 144
        and resolution.get("timed_training_rerun_count") == 0
    ):
        raise ValueError("predecessor lifecycle resolution changed")

    attestation_path = partition_root / "configs/id-partition-attestation.json"
    confirmation_path = partition_root / "partitions/confirmation-id.jsonl"
    train_path = source_data / "train.jsonl"
    for path, digest, label in (
        (attestation_path, EXPECTED["partition"], "partition attestation"),
        (confirmation_path, EXPECTED["confirmation"], "confirmation JSONL"),
        (train_path, EXPECTED["train"], "training JSONL"),
    ):
        if sha256(path) != digest:
            raise ValueError(f"frozen {label} changed")
    attestation = json.loads(attestation_path.read_text(encoding="utf-8"))
    if not (
        attestation.get("status") == "frozen"
        and attestation.get("outcomes_consulted") is False
        and attestation.get("confirmation_examples") == 50
        and attestation.get("confirmation_per_time_steps")
        == {"1": 16, "2": 17, "3": 17}
        and attestation.get("confirmation_ids_sha256") == EXPECTED["confirmation_ids"]
    ):
        raise ValueError("frozen confirmation partition identity changed")
    lines = confirmation_path.read_text(encoding="utf-8").splitlines()
    ids = {json.loads(line)["instance_id"] for line in lines}
    ids_hash = hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode()).hexdigest()
    if len(lines) != 50 or len(ids) != 50 or ids_hash != EXPECTED["confirmation_ids"]:
        raise ValueError("confirmation coverage/IDs changed")
    if sum(1 for _ in train_path.open(encoding="utf-8")) != 600:
        raise ValueError("training coverage changed")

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
        raise ValueError("confirmation runtime data root exposes an unexpected file")
    partition_output = root / "configs/confirmation-partition-attestation.json"
    atomic_json(
        partition_output,
        {
            "schema_version": 1,
            "status": "frozen-confirmation-runtime",
            "predecessor_partition_attestation_sha256": EXPECTED["partition"],
            "predecessor_confirmation_jsonl_sha256": EXPECTED["confirmation"],
            "predecessor_confirmation_ids_sha256": EXPECTED["confirmation_ids"],
            "runtime_confirmation_jsonl_sha256": sha256(data_root / "test.jsonl"),
            "runtime_train_jsonl_sha256": sha256(data_root / "train.jsonl"),
            "runtime_dataset_config_sha256": sha256(data_root / "dataset_config.json"),
            "confirmation_examples": 50,
            "confirmation_per_time_steps": {"1": 16, "2": 17, "3": 17},
            "train_examples": 600,
            "runtime_data_root": str(data_root),
            "runtime_data_root_files": runtime_files,
            "development_examples_present": 0,
            "ood_examples_present": 0,
            "development_access": "prohibited-not-present",
            "ood_access": "prohibited-not-present",
            "confirmation_outcomes_consulted_during_partitioning": False,
        },
    )

    source_paths: dict[str, str] = {}
    source_hashes: dict[str, str] = {}
    texts: dict[str, str] = {}
    for variant, expected_hash in (
        ("nextlat-full", EXPECTED["full_source"]),
        ("nextlat-zero", EXPECTED["zero_source"]),
    ):
        short = "full" if variant.endswith("full") else "zero"
        source = predecessor / f"submissions/batch-optimizer/u-b128-lr06-{short}.py"
        if sha256(source) != expected_hash:
            raise ValueError(f"pinned predecessor {variant} source changed")
        destination = root / f"submissions/confirmation/u-b128-lr06-{short}.py"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if sha256(destination) != expected_hash:
            raise ValueError("copied confirmation source hash changed")
        source_paths[variant] = str(destination.relative_to(root))
        source_hashes[variant] = expected_hash
        texts[variant] = destination.read_text(encoding="utf-8")
    validate_pair(texts["nextlat-full"], texts["nextlat-zero"])

    base_manifest = json.loads(Path(args.base_manifest).read_text(encoding="utf-8"))
    if not (
        float(base_manifest["runtime"]["total_training_time_seconds"]) == 60.0
        and base_manifest["runtime"]["device"] == "cuda:0"
    ):
        raise ValueError("official 60-second CUDA manifest changed")
    manifest_paths: dict[int, str] = {}
    for seed in SEEDS:
        manifest = json.loads(json.dumps(base_manifest))
        manifest["name"] = f"nextlat-batch-optimizer-confirmation-seed{seed}"
        manifest["data"]["data_root"] = str(data_root)
        manifest["runtime"]["seeds"] = [seed]
        path = root / f"manifests/h100_easy_e1-confirmation-seed{seed}.json"
        atomic_json(path, manifest)
        manifest_paths[seed] = str(path.relative_to(root))

    rows: list[dict[str, str]] = []
    for index, seed in enumerate(SEEDS):
        variants = VARIANTS if index % 2 == 0 else tuple(reversed(VARIANTS))
        for variant in variants:
            short = "full" if variant.endswith("full") else "zero"
            rows.append(
                {
                    "run_id": f"boc-u-b128-lr06-{short}-seed{seed}",
                    "cell_id": CELL_ID,
                    "source_id": f"{CELL_ID}-{short}",
                    "config_id": CELL_ID,
                    "family": "native_muon",
                    "optimizer_kind": "native_muon",
                    "batch_size": "128",
                    "seed": str(seed),
                    "variant": variant,
                    "pair_id": f"u-b128-lr06-seed{seed}",
                    "kl_weight": "0.1",
                    "learning_rate": "0.0006",
                    "beta1": "0.9",
                    "beta2": "0.98",
                    "weight_decay": "0.03",
                    "beta3": "0.9999",
                    "alpha": "0.0",
                    "optimizer_warmup": "0",
                    "ns_steps": "3",
                    "precondition_frequency": "0",
                    "max_preconditioner_dim": "0",
                    "beta2_decay": "-0.8",
                    "momentum_decay": "0.004",
                    "source": source_paths[variant],
                    "manifest": manifest_paths[seed],
                    "grid_order": str(len(rows)),
                }
            )
    expected_coverage = Counter(
        (seed, variant) for seed in SEEDS for variant in VARIANTS
    )
    if (
        len(rows) != 8
        or len({row["run_id"] for row in rows}) != 8
        or Counter((int(row["seed"]), row["variant"]) for row in rows)
        != expected_coverage
    ):
        raise ValueError("exact four-pair confirmation graph changed")
    tasks_path = root / "configs/batch-optimizer-confirmation-tasks.tsv"
    with tasks_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    advancement_path = root / "inputs/development-advancement-attestation.json"
    atomic_json(
        advancement_path,
        {
            "schema_version": 1,
            "status": "attested-sole-development-advancement",
            "source_selection_sha256": EXPECTED["selection"],
            "source_lifecycle_resolution_sha256": EXPECTED["lifecycle"],
            "source_graph_sha256": EXPECTED["graph"],
            "source_tasks_sha256": EXPECTED["tasks"],
            "source_immutable_manifest_sha256": EXPECTED["immutable"],
            "source_resolved_output_manifest_sha256": EXPECTED["output"],
            "advanced_cell": {
                "cell_id": CELL_ID,
                "family": "native_muon",
                "optimizer_kind": "native_muon",
                "batch_size": 128,
                "learning_rate": 0.0006,
                "kl_weight": 0.1,
                "full_source_sha256": EXPECTED["full_source"],
                "zero_source_sha256": EXPECTED["zero_source"],
            },
            "advanced_count": 1,
            "confirmation_examples_accessed_by_predecessor": 0,
            "ood_examples_accessed_by_predecessor": 0,
            "development_metrics_copied": False,
            "development_artifacts_copied": False,
            "use": "eligibility and immutable source identity only",
        },
    )
    graph = {
        "schema_version": 1,
        "campaign_id": spec["campaign_id"],
        "status": "prepared-not-launched",
        "cell_id": CELL_ID,
        "family": "native_muon",
        "optimizer_kind": "native_muon",
        "batch_size": 128,
        "learning_rate": 0.0006,
        "kl_weight": 0.1,
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "task_count": 8,
        "pair_count": 4,
        "source_count": 2,
        "gpu_count": 8,
        "maximum_concurrent_tasks": 8,
        "common_draws": True,
        "fixed_250_call_ramp": True,
        "dataloader_accounting": spec["dataloader_accounting"],
        "confirmation_gates": spec["confirmation_gates"],
        "final_replication_prespecification": spec["final_replication"],
        "predecessor_advancement_attestation_sha256": sha256(advancement_path),
        "partition_attestation_sha256": sha256(partition_output),
        "tasks_sha256": sha256(tasks_path),
        "source_sha256": source_hashes,
        "evaluation_partition": "frozen 50-example confirmation ID only",
        "development_access": False,
        "development_metrics_copied": False,
        "development_artifacts_copied": False,
        "ood_access": False,
        "final_replication_materialized": False,
        "final_replication_launched": False,
        "hosted_submission": False,
    }
    atomic_json(root / "configs/batch-optimizer-confirmation-graph.json", graph)
    print(json.dumps(graph, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
