#!/usr/bin/env python3
"""Generate exact paired optimizer Stage-1 sources, tasks, and frozen ID partition."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_BASE_SHA256 = (
    "884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f"
)
EXPECTED_SUMMARY_SHA256 = (
    "0d742eb6c0fb63fd04d2898bb2e1e5b377edaeab627b3bb27b2e5456c7eff5e8"
)
REPRESENTATIVES = ("A1", "M1", "L1", "R0")
SEEDS = (613, 617)
VARIANTS = ("nextlat-full", "nextlat-zero")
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


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"expected one source fragment, found {count}: {old!r}")
    return text.replace(old, new)


@dataclass(frozen=True)
class OptimizerConfig:
    id: str
    family: str
    kind: str
    lr: float
    beta1: float
    beta2: float
    weight_decay: float
    ns_steps: int

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> OptimizerConfig:
        return cls(
            id=str(value["id"]),
            family=str(value["family"]),
            kind=str(value["kind"]),
            lr=float(value["lr"]),
            beta1=float(value["betas"][0]),
            beta2=float(value["betas"][1]),
            weight_decay=float(value["weight_decay"]),
            ns_steps=int(value["ns_steps"]),
        )


def load_and_validate_spec(
    path: Path, summary_path: Path
) -> tuple[dict[str, Any], list[OptimizerConfig]]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    stage = spec.get("stage1", {})
    if spec.get("base_source_sha256") != EXPECTED_BASE_SHA256:
        raise ValueError("fixed p1 base-source hash changed")
    if sha256(summary_path) != EXPECTED_SUMMARY_SHA256:
        raise ValueError("frozen Stage-0 operational summary hash changed")
    if (
        stage.get("predecessor", {}).get("operational_summary_sha256")
        != EXPECTED_SUMMARY_SHA256
    ):
        raise ValueError("Stage-1 predecessor summary pin changed")
    if tuple(stage.get("representatives", [])) != REPRESENTATIVES:
        raise ValueError("Stage-1 representative IDs/order changed")
    if tuple(stage.get("seeds", [])) != SEEDS:
        raise ValueError("Stage-1 seeds changed")
    expected = stage.get("expected")
    if expected != {
        "family_count": 4,
        "configuration_count": 4,
        "standalone_source_count": 8,
        "pair_count": 8,
        "task_count": 16,
        "gpu_count": 8,
        "waves": 2,
    }:
        raise ValueError("bounded Stage-1 size contract changed")
    treatment = stage.get("treatment", {})
    if treatment != {
        "name": "KL-only NextLat",
        "latent_loss_weight": 0.0,
        "decoder_kl_weight": 0.1,
        "auxiliary_remedy": "R2",
        "auxiliary_schedule": "linear_1_250",
        "ramp_start_objective_call": 1,
        "ramp_full_objective_call": 250,
        "auxiliary_gradient_scale": 1.0,
    }:
        raise ValueError("exact KL-only treatment/ramp changed")
    by_id = {
        item.id: item
        for item in (
            OptimizerConfig.from_dict(value) for value in spec["stage0_configurations"]
        )
    }
    configs = [by_id[config_id] for config_id in REPRESENTATIVES]
    if len({item.family for item in configs}) != 4:
        raise ValueError("Stage 1 requires exactly one representative per family")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    selected = [
        item["config_id"] for item in summary["configurations"] if item["advanced"]
    ]
    if selected != list(REPRESENTATIVES):
        raise ValueError("Stage-0 safe representatives differ from Stage-1 graph")
    for config in configs:
        observed = next(
            item for item in summary["configurations"] if item["config_id"] == config.id
        )
        expected_values = (
            config.family,
            config.kind,
            config.lr,
            [config.beta1, config.beta2],
            config.weight_decay,
            config.ns_steps,
        )
        actual_values = (
            observed["family"],
            observed["optimizer_kind"],
            observed["learning_rate"],
            observed["betas"],
            observed["weight_decay"],
            observed["ns_steps"],
        )
        if actual_values != expected_values:
            raise ValueError(f"Stage-0 representative parameters differ: {config.id}")
    return spec, configs


def transform_source(
    base: str, implementations: str, config: OptimizerConfig, variant: str
) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"unsupported variant: {variant}")
    text = base
    replacements = (
        ("LEARNING_RATE = 0.0003", f"LEARNING_RATE = {config.lr!r}"),
        ("WEIGHT_DECAY = 0.03", f"WEIGHT_DECAY = {config.weight_decay!r}"),
        ("BETAS = (0.9, 0.98)", f"BETAS = ({config.beta1!r}, {config.beta2!r})"),
        ('OPTIMIZER_VARIANT = "adamw"', f'OPTIMIZER_VARIANT = "{config.id}"'),
        ('LR_SCHEDULE = "cosine"', 'LR_SCHEDULE = "constant"'),
        ("SCHEDULER_TOTAL_STEPS = 555", "SCHEDULER_TOTAL_STEPS = 1000000"),
    )
    for old, new in replacements:
        text = replace_once(text, old, new)
    if variant == "nextlat-zero":
        text = replace_once(text, "DECODER_KL_WEIGHT = 0.1", "DECODER_KL_WEIGHT = 0.0")
    text = replace_once(
        text,
        "OBJECTIVE_CALLS = 0",
        f'OPTIMIZER_KIND = "{config.kind}"\n'
        f"OPTIMIZER_BETAS = ({config.beta1!r}, {config.beta2!r})\n"
        f"MUON_NS_STEPS = {config.ns_steps}\nOBJECTIVE_CALLS = 0",
    )
    start = text.index("def build_optimizer(model, spec: OptimizerSpec):")
    end = text.index("\n\nSUBMISSION = Submission(", start)
    text = text[:start] + implementations.rstrip() + text[end:]
    required = (
        "LATENT_LOSS_WEIGHT = 0.0",
        'AUXILIARY_REMEDY = "R2"',
        'AUXILIARY_SCHEDULE = "linear_1_250"',
        "return min(max(call / 250, 0.0), 1.0)",
        "AUXILIARY_GRADIENT_SCALE = 1.0",
        'LR_SCHEDULE = "constant"',
    )
    missing = [fragment for fragment in required if fragment not in text]
    if missing:
        raise ValueError(f"exact KL-only/ramp source contract missing: {missing}")
    expected_kl = 0.1 if variant == "nextlat-full" else 0.0
    if f"DECODER_KL_WEIGHT = {expected_kl!r}" not in text:
        raise ValueError("generated KL treatment weight differs")
    ast.parse(text)
    if len(text.encode("utf-8")) > 256 * 1024:
        raise ValueError("generated standalone source exceeds 256 KiB")
    return text


def validate_pair_sources(full: str, zero: str, config_id: str) -> None:
    full_lines, zero_lines = full.splitlines(), zero.splitlines()
    differences = [
        (left, right)
        for left, right in zip(zero_lines, full_lines, strict=True)
        if left != right
    ]
    if differences != [("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.1")]:
        raise ValueError(
            f"{config_id}: paired sources differ beyond KL treatment: {differences}"
        )


def partition_id_data(
    root: Path, source_root: Path, partition_spec: dict[str, Any]
) -> dict[str, Any]:
    expected_hashes = partition_spec["source_sha256"]
    for name, expected in expected_hashes.items():
        if sha256(source_root / name) != expected:
            raise ValueError(f"source ID dataset hash changed: {name}")
    train_lines = (source_root / "train.jsonl").read_text(encoding="utf-8").splitlines()
    test_lines = (source_root / "test.jsonl").read_text(encoding="utf-8").splitlines()
    if len(train_lines) != 600 or len(test_lines) != 150:
        raise ValueError("source train/test ID coverage changed")
    rows = [(json.loads(line), line) for line in test_lines]
    if len({row[0]["instance_id"] for row in rows}) != 150:
        raise ValueError("source test instance IDs are not unique")
    allocation = {
        int(key): int(value)
        for key, value in partition_spec["development_per_time_steps"].items()
    }
    grouped: dict[int, list[tuple[dict, str]]] = {}
    for row, line in rows:
        grouped.setdefault(int(row["time_steps"]), []).append((row, line))
    if {key: len(value) for key, value in grouped.items()} != {1: 50, 2: 50, 3: 50}:
        raise ValueError("source test time-step strata changed")
    development: list[tuple[dict, str]] = []
    confirmation: list[tuple[dict, str]] = []
    for time_steps in sorted(grouped):
        ordered = sorted(
            grouped[time_steps],
            key=lambda item: (
                hashlib.sha256(item[0]["instance_id"].encode()).hexdigest(),
                item[0]["instance_id"],
            ),
        )
        cutoff = allocation[time_steps]
        development.extend(ordered[:cutoff])
        confirmation.extend(ordered[cutoff:])
    development.sort(key=lambda item: item[0]["instance_id"])
    confirmation.sort(key=lambda item: item[0]["instance_id"])
    if len(development) != 100 or len(confirmation) != 50:
        raise ValueError("development/confirmation partition is not exact 100/50")
    dev_ids = {item[0]["instance_id"] for item in development}
    confirm_ids = {item[0]["instance_id"] for item in confirmation}
    if dev_ids & confirm_ids or dev_ids | confirm_ids != {
        item[0]["instance_id"] for item in rows
    }:
        raise ValueError(
            "development/confirmation partition is not exhaustive and disjoint"
        )

    data_root = root / "data" / "development-id"
    data_root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_root / "train.jsonl", data_root / "train.jsonl")
    atomic_text(
        data_root / "test.jsonl", "\n".join(item[1] for item in development) + "\n"
    )
    metadata = {
        "dataset_kind": "squaring_mod",
        "data_format": "separate_input_output",
        "vocab_size": 17,
        "max_seq_len": 13,
        "num_examples": 700,
        "split_counts": {"train": 600, "test": 100},
        "partition_role": "training plus frozen development ID only",
        "confirmation_present": False,
        "ood_present": False,
    }
    atomic_json(data_root / "dataset_config.json", metadata)
    confirmation_path = root / "partitions" / "confirmation-id.jsonl"
    atomic_text(confirmation_path, "\n".join(item[1] for item in confirmation) + "\n")
    development_path = root / "partitions" / "development-id.jsonl"
    atomic_text(development_path, "\n".join(item[1] for item in development) + "\n")
    ids_text = lambda values: "\n".join(sorted(values)) + "\n"
    return {
        "schema_version": 1,
        "status": "frozen",
        "rule": partition_spec["rule"],
        "outcomes_consulted": False,
        "source_root": str(source_root),
        "source_sha256": expected_hashes,
        "source_test_examples": 150,
        "development_examples": 100,
        "confirmation_examples": 50,
        "development_per_time_steps": dict(
            sorted(Counter(int(item[0]["time_steps"]) for item in development).items())
        ),
        "confirmation_per_time_steps": dict(
            sorted(Counter(int(item[0]["time_steps"]) for item in confirmation).items())
        ),
        "development_ids_sha256": hashlib.sha256(
            ids_text(dev_ids).encode()
        ).hexdigest(),
        "confirmation_ids_sha256": hashlib.sha256(
            ids_text(confirm_ids).encode()
        ).hexdigest(),
        "development_jsonl_sha256": sha256(development_path),
        "confirmation_jsonl_sha256": sha256(confirmation_path),
        "runtime_data_root": str(data_root),
        "runtime_data_root_files": sorted(path.name for path in data_root.iterdir()),
        "confirmation_runtime_access": "prohibited-not-in-manifest-data-root",
        "ood_runtime_access": "prohibited-no-ood-files-in-manifest-data-root",
    }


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


def initialize(args) -> None:
    root = Path(args.run_root).resolve()
    spec_path = Path(args.spec).resolve()
    base_path = Path(args.base_source).resolve()
    implementation_path = Path(args.implementations).resolve()
    manifest_path = Path(args.base_manifest).resolve()
    summary_path = Path(args.stage0_summary).resolve()
    source_data_root = Path(args.source_data_root).resolve()
    spec, configs = load_and_validate_spec(spec_path, summary_path)
    if sha256(base_path) != EXPECTED_BASE_SHA256:
        raise ValueError("fixed selected L/WK10/S9/R2 source SHA-256 mismatch")
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if float(base_manifest["runtime"]["total_training_time_seconds"]) != 60.0:
        raise ValueError("official manifest training budget must be exactly 60 seconds")
    if base_manifest["runtime"]["device"] != "cuda:0":
        raise ValueError("Stage 1 requires exact official cuda:0 manifest")
    partition = partition_id_data(
        root, source_data_root, spec["stage1"]["id_partition"]
    )
    atomic_json(root / "configs" / "id-partition-attestation.json", partition)

    base = base_path.read_text(encoding="utf-8")
    implementations = implementation_path.read_text(encoding="utf-8")
    source_paths: dict[tuple[str, str], str] = {}
    source_hashes: dict[str, dict[str, str]] = {}
    for config in configs:
        generated = {
            variant: transform_source(base, implementations, config, variant)
            for variant in VARIANTS
        }
        validate_pair_sources(
            generated["nextlat-full"], generated["nextlat-zero"], config.id
        )
        source_hashes[config.id] = {}
        for variant in VARIANTS:
            short = "full" if variant == "nextlat-full" else "zero"
            relative = (
                f"submissions/stage1/{config.id.lower()}-{config.kind}-{short}.py"
            )
            atomic_text(root / relative, generated[variant])
            source_paths[(config.id, variant)] = relative
            source_hashes[config.id][variant] = sha256(root / relative)

    for seed in SEEDS:
        manifest = json.loads(json.dumps(base_manifest))
        manifest["name"] = f"squaring-mod-easy-e1-development-id-seed{seed}"
        manifest["data"]["data_root"] = partition["runtime_data_root"]
        manifest["runtime"]["seeds"] = [seed]
        atomic_json(
            root / "manifests" / f"h100_easy_e1-development-seed{seed}.json", manifest
        )

    rows: list[dict[str, str]] = []
    grid_order = 0
    for seed_index, seed in enumerate(SEEDS):
        wave = configs if seed_index == 0 else list(reversed(configs))
        for config_index, config in enumerate(wave):
            variants = (
                VARIANTS
                if (config_index + seed_index) % 2 == 0
                else tuple(reversed(VARIANTS))
            )
            for variant in variants:
                rows.append(
                    {
                        "run_id": f"s1-{config.id.lower()}-{'full' if variant == 'nextlat-full' else 'zero'}-seed{seed}",
                        "config_id": config.id,
                        "family": config.family,
                        "optimizer_kind": config.kind,
                        "seed": str(seed),
                        "variant": variant,
                        "pair_id": f"{config.id.lower()}-seed{seed}",
                        "learning_rate": repr(config.lr),
                        "beta1": repr(config.beta1),
                        "beta2": repr(config.beta2),
                        "weight_decay": repr(config.weight_decay),
                        "ns_steps": str(config.ns_steps),
                        "source": source_paths[(config.id, variant)],
                        "manifest": f"manifests/h100_easy_e1-development-seed{seed}.json",
                        "grid_order": str(grid_order),
                    }
                )
                grid_order += 1
    if len(rows) != 16 or len({row["run_id"] for row in rows}) != 16:
        raise ValueError("exact 16-task Stage-1 graph changed")
    if Counter((row["config_id"], int(row["seed"])) for row in rows) != Counter(
        {(config_id, seed): 2 for config_id in REPRESENTATIVES for seed in SEEDS}
    ):
        raise ValueError("paired Stage-1 config/seed coverage changed")
    write_tsv(root / "configs" / "stage1-tasks.tsv", rows)
    atomic_text(
        root / "configs" / "prespecification.json",
        spec_path.read_text(encoding="utf-8"),
    )
    atomic_text(
        root / "inputs" / "stage0-operational-summary.json",
        summary_path.read_text(encoding="utf-8"),
    )
    graph = {
        "schema_version": 1,
        "campaign_id": spec["stage1"]["campaign_id"],
        "status": "prepared-not-launched",
        "architecture": spec["architecture"],
        "configuration_ids": list(REPRESENTATIVES),
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "task_count": 16,
        "pair_count": 8,
        "standalone_source_count": 8,
        "gpu_count": 8,
        "waves": 2,
        "treatment": spec["stage1"]["treatment"],
        "efficacy_gates": spec["stage1"]["efficacy_gates"],
        "base_source_sha256": sha256(base_path),
        "stage0_operational_summary_sha256": sha256(summary_path),
        "id_partition_attestation_sha256": sha256(
            root / "configs" / "id-partition-attestation.json"
        ),
        "task_file_sha256": sha256(root / "configs" / "stage1-tasks.tsv"),
        "source_sha256": source_hashes,
        "ood_access": False,
        "confirmation_access": False,
        "automatic_stage2_launch": False,
        "hosted_submission": False,
    }
    atomic_json(root / "configs" / "stage1-graph.json", graph)
    print(json.dumps(graph, sort_keys=True, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--base-source", required=True)
    parser.add_argument("--implementations", required=True)
    parser.add_argument("--base-manifest", required=True)
    parser.add_argument("--stage0-summary", required=True)
    parser.add_argument("--source-data-root", required=True)
    initialize(parser.parse_args())


if __name__ == "__main__":
    main()
