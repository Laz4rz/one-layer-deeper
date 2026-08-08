#!/usr/bin/env python3
"""Materialize the bounded 72-run wave-2 paired efficacy screen."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_BASE_SHA256 = (
    "884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f"
)
EXPECTED_WAVE2_SUMMARY_SHA256 = (
    "0e99d81f513d07df722659fbfb3e5c2494ab569703f886fa9db959b1d3a69fcc"
)
EXPECTED_WAVE1_SUMMARY_SHA256 = (
    "0d742eb6c0fb63fd04d2898bb2e1e5b377edaeab627b3bb27b2e5456c7eff5e8"
)
EXPECTED_PARTITION_ATTESTATION_SHA256 = (
    "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7"
)
EXPECTED_FAILED_GRAPH_SHA256 = (
    "dc6036647be19828a1e7d4d6e8a2bdcec8a485fbde89390686172f756fd34dbd"
)
EXPECTED_FAILED_TASKS_SHA256 = (
    "7c19c1f98cf2447aff9c33a18b89a9159c8d898602ffd3212b462353a794a4a3"
)
EXPECTED_FAILED_IMMUTABLE_SHA256 = (
    "8fd8e2e8ac509a353adfd5959455b5b272d333c3ee326f363597a68a60d2242c"
)
FAILED_SOAP_RUNS = tuple(
    f"s1w2-p1-{weight}-full-seed{seed}"
    for weight in ("k001", "k003", "k010")
    for seed in (743, 751)
)
CONFIG_IDS = ("A1", "E0", "S2", "F1", "N1", "U1")
WAVE2_IDS = CONFIG_IDS[1:]
SEEDS = (757, 761)
KL_WEIGHTS = (0.01, 0.03, 0.1)
VARIANTS = ("nextlat-full", "nextlat-zero")
WEIGHT_LABELS = {0.01: "k001", 0.03: "k003", 0.1: "k010"}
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


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(
            f"expected exactly one source fragment, found {text.count(old)}: {old!r}"
        )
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
    beta3: float
    alpha: float
    optimizer_warmup: int
    ns_steps: int
    precondition_frequency: int
    max_preconditioner_dim: int
    beta2_decay: float
    momentum_decay: float

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> OptimizerConfig:
        betas = value.get("betas", [0.9, 0.98])
        return cls(
            id=str(value["id"]),
            family=str(value["family"]),
            kind=str(value["kind"]),
            lr=float(value["lr"]),
            beta1=float(betas[0]),
            beta2=float(betas[1]),
            weight_decay=float(value["weight_decay"]),
            beta3=float(value.get("beta3", 0.9999)),
            alpha=float(value.get("alpha", 0.0)),
            optimizer_warmup=int(value.get("optimizer_warmup", 0)),
            ns_steps=int(value.get("ns_steps", 0)),
            precondition_frequency=int(value.get("precondition_frequency", 0)),
            max_preconditioner_dim=int(value.get("max_preconditioner_dim", 0)),
            beta2_decay=float(value.get("beta2_decay", -0.8)),
            momentum_decay=float(value.get("momentum_decay", 0.004)),
        )

    def comparison_tuple(self) -> tuple:
        return (
            self.family,
            self.kind,
            self.lr,
            [self.beta1, self.beta2],
            self.weight_decay,
            self.beta3,
            self.alpha,
            self.optimizer_warmup,
            self.ns_steps,
            self.precondition_frequency,
            self.max_preconditioner_dim,
            self.beta2_decay,
            self.momentum_decay,
        )


def source_summary_tuple(item: dict[str, Any]) -> tuple:
    betas = item.get("betas", [0.9, 0.98])
    return (
        str(item["family"]),
        str(item["optimizer_kind"]),
        float(item["learning_rate"]),
        [float(betas[0]), float(betas[1])],
        float(item["weight_decay"]),
        float(item.get("beta3", 0.9999)),
        float(item.get("alpha", 0.0)),
        int(item.get("optimizer_warmup", 0)),
        int(item.get("ns_steps", 0)),
        int(item.get("precondition_frequency", 0)),
        int(item.get("max_preconditioner_dim", 0)),
        float(item.get("beta2_decay", -0.8)),
        float(item.get("momentum_decay", 0.004)),
    )


def load_and_validate_spec(
    spec_path: Path,
    wave2_summary_path: Path,
    wave1_summary_path: Path,
    predecessor_partition_path: Path,
    failed_campaign_root: Path,
) -> tuple[dict[str, Any], list[OptimizerConfig], dict[str, Any]]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("base_source_sha256") != EXPECTED_BASE_SHA256:
        raise ValueError("fixed base-source hash changed")
    if sha256(wave2_summary_path) != EXPECTED_WAVE2_SUMMARY_SHA256:
        raise ValueError("wave-2 Stage-0 summary hash changed")
    if sha256(wave1_summary_path) != EXPECTED_WAVE1_SUMMARY_SHA256:
        raise ValueError("A1 Stage-0 summary hash changed")
    if sha256(predecessor_partition_path) != EXPECTED_PARTITION_ATTESTATION_SHA256:
        raise ValueError("frozen development partition attestation hash changed")
    if (
        tuple(spec.get("seeds", [])) != SEEDS
        or tuple(spec.get("kl_weights", [])) != KL_WEIGHTS
    ):
        raise ValueError("paired seed or KL-weight grid changed")
    configs = [
        OptimizerConfig.from_dict(item) for item in spec.get("representatives", [])
    ]
    if tuple(item.id for item in configs) != CONFIG_IDS:
        raise ValueError("representative IDs/order changed")
    if len({item.family for item in configs}) != 6:
        raise ValueError("representatives must cover six distinct optimizer families")
    if spec.get("expected") != {
        "optimizer_count": 6,
        "weight_cell_count": 18,
        "standalone_source_count": 36,
        "pair_count": 36,
        "task_count": 72,
        "gpu_count": 8,
        "maximum_concurrent_tasks": 8,
    }:
        raise ValueError("bounded 72-run size contract changed")
    if spec.get("selection") != {
        "maximum_advanced_cells": 3,
        "maximum_advanced_per_optimizer_family": 1,
        "eligible_rank_order": [
            "mean development token loss delta ascending",
            "aggregate development exact-correct delta descending",
            "mean auxiliary target ratio ascending",
            "mean diffusion ratio ascending",
            "KL weight ascending",
            "optimizer ID ascending",
        ],
        "selection_partition": "frozen development ID only",
    }:
        raise ValueError("ID-only capped selection policy changed")

    wave2 = json.loads(wave2_summary_path.read_text(encoding="utf-8"))
    selected_ids = tuple(item["config_id"] for item in wave2.get("representatives", []))
    if (
        tuple(item for item in selected_ids if item != "P1") != WAVE2_IDS
        or "P1" not in selected_ids
    ):
        raise ValueError("wave-2 operational representatives changed")
    observed_wave2 = {item["config_id"]: item for item in wave2["configurations"]}
    predecessor_spec_path = (
        wave2_summary_path.parent.parent / "configs/prespecification.json"
    )
    predecessor_spec = json.loads(predecessor_spec_path.read_text(encoding="utf-8"))
    predecessor_configs = {
        item.id: item
        for item in (
            OptimizerConfig.from_dict(value)
            for value in predecessor_spec.get("stage0_configurations", [])
        )
    }
    for config in configs[1:]:
        observed_tuple = source_summary_tuple(observed_wave2[config.id])
        if (
            observed_tuple[:5] != config.comparison_tuple()[:5]
            or observed_tuple[8] != config.ns_steps
        ):
            raise ValueError(
                f"wave-2 representative summary parameters changed: {config.id}"
            )
        if predecessor_configs.get(config.id) != config:
            raise ValueError(f"wave-2 pinned optimizer options changed: {config.id}")

    wave1 = json.loads(wave1_summary_path.read_text(encoding="utf-8"))
    advanced = [
        item for item in wave1.get("configurations", []) if item.get("advanced")
    ]
    a1 = next((item for item in advanced if item.get("config_id") == "A1"), None)
    if a1 is None:
        raise ValueError("fused AdamW A1 was not a safe Stage-0 representative")
    if source_summary_tuple(a1)[:5] != configs[0].comparison_tuple()[:5]:
        raise ValueError("fused AdamW A1 reference parameters changed")
    exclusion = attest_failed_soap_campaign(failed_campaign_root, spec)
    return spec, configs, exclusion


def attest_failed_soap_campaign(root: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Read only operational failure evidence; never inspect partial efficacy outputs."""
    expected_policy = {
        "excluded_config_id": "P1",
        "excluded_family": "bounded_soap",
        "evidence_input_contract": "explicit CLI root pinned by graph, task, and immutable-manifest SHA-256",
        "campaign_execution_state": "failed:1",
        "worker_phase_exit_code": 1,
        "analysis_exit_code": 1,
        "failed_treatment_run_ids": list(FAILED_SOAP_RUNS),
        "expected_failure_steps_by_seed": {"743": 7, "751": 8},
        "matched_zero_controls_completed": 6,
        "use": "operational exclusion evidence only",
        "partial_non_soap_results_analyzed": False,
        "partial_efficacy_ranking_performed": False,
    }
    if spec.get("soap_exclusion") != expected_policy:
        raise ValueError("SOAP exclusion policy changed")
    pinned = {
        "graph": (
            root / "configs/stage1-wave2-graph.json",
            EXPECTED_FAILED_GRAPH_SHA256,
        ),
        "tasks": (
            root / "configs/stage1-wave2-tasks.tsv",
            EXPECTED_FAILED_TASKS_SHA256,
        ),
        "immutable_manifest": (
            root / "env/immutable-sha256.txt",
            EXPECTED_FAILED_IMMUTABLE_SHA256,
        ),
    }
    for label, (path, expected_digest) in pinned.items():
        if sha256(path) != expected_digest:
            raise ValueError(f"failed SOAP campaign {label} hash changed")
    states = {
        "execution_state": (root / "status/stage1-wave2.execution-state.txt")
        .read_text()
        .strip(),
        "worker_phase_exit_code": (root / "status/stage1-wave2.workers.exit-code")
        .read_text()
        .strip(),
        "overall_exit_code": (root / "status/stage1-wave2.overall.exit-code")
        .read_text()
        .strip(),
        "manual_analysis_exit_code": (
            root / "status/stage1-wave2.manual-analysis.exit-code"
        )
        .read_text()
        .strip(),
        "slurm_job_id": (root / "status/stage1-wave2.slurm-job-id.txt")
        .read_text()
        .strip(),
    }
    if states != {
        "execution_state": "failed:1",
        "worker_phase_exit_code": "1",
        "overall_exit_code": "1",
        "manual_analysis_exit_code": "1",
        "slurm_job_id": states["slurm_job_id"],
    }:
        raise ValueError(f"failed SOAP campaign state changed: {states}")
    if (root / "analysis/stage1-wave2-paired-selection.json").exists():
        raise ValueError(
            "failed campaign unexpectedly has a partial selection artifact"
        )
    status_root = root / "status/runs"
    status_paths = sorted(status_root.glob("*.exit-code"))
    if len(status_paths) != 84:
        raise ValueError("failed campaign worker status coverage changed")
    failed_ids = tuple(
        path.name.removesuffix(".exit-code")
        for path in status_paths
        if path.read_text().strip() != "0"
    )
    if failed_ids != tuple(sorted(FAILED_SOAP_RUNS)):
        raise ValueError(f"failed campaign failure set changed: {failed_ids}")
    zero_ids = tuple(run_id.replace("-full-", "-zero-") for run_id in FAILED_SOAP_RUNS)
    if any(
        (status_root / f"{run_id}.exit-code").read_text().strip() != "0"
        for run_id in zero_ids
    ):
        raise ValueError("failed SOAP campaign matched zero-control completion changed")
    failure_steps = {}
    for run_id in FAILED_SOAP_RUNS:
        text = (root / "logs/runs" / f"{run_id}.log").read_text(errors="replace")
        matches = re.findall(
            r"FloatingPointError: non-finite training loss at step (\d+)", text
        )
        if matches != [
            str(
                expected_policy["expected_failure_steps_by_seed"][
                    run_id.rsplit("seed", 1)[1]
                ]
            )
        ]:
            raise ValueError(f"failed SOAP signature changed: {run_id}")
        failure_steps[run_id] = int(matches[0])
    return {
        "schema_version": 1,
        "status": "attested-operational-exclusion-only",
        "excluded_config_id": "P1",
        "excluded_family": "bounded_soap",
        "source_campaign": root.name,
        "source_slurm_job_id": states["slurm_job_id"],
        "source_campaign_execution_state": states["execution_state"],
        "source_worker_phase_exit_code": int(states["worker_phase_exit_code"]),
        "source_manual_analysis_exit_code": int(states["manual_analysis_exit_code"]),
        "source_selection_artifact_present": False,
        "failed_treatment_run_ids": list(FAILED_SOAP_RUNS),
        "failed_treatment_steps": failure_steps,
        "matched_zero_controls_completed": 6,
        "source_graph_sha256": EXPECTED_FAILED_GRAPH_SHA256,
        "source_tasks_sha256": EXPECTED_FAILED_TASKS_SHA256,
        "source_immutable_manifest_sha256": EXPECTED_FAILED_IMMUTABLE_SHA256,
        "partial_run_metrics_accessed": False,
        "partial_non_soap_results_analyzed": False,
        "partial_efficacy_ranking_performed": False,
        "evidence_use": "SOAP operational exclusion only",
    }


def transform_source(
    base: str,
    implementations: str,
    config: OptimizerConfig,
    kl_weight: float,
    variant: str,
) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"unsupported paired variant: {variant}")
    effective_weight = kl_weight if variant == "nextlat-full" else 0.0
    text = base
    for old, new in (
        ("LEARNING_RATE = 0.0003", f"LEARNING_RATE = {config.lr!r}"),
        ("WEIGHT_DECAY = 0.03", f"WEIGHT_DECAY = {config.weight_decay!r}"),
        ("BETAS = (0.9, 0.98)", f"BETAS = ({config.beta1!r}, {config.beta2!r})"),
        ("DECODER_KL_WEIGHT = 0.1", f"DECODER_KL_WEIGHT = {effective_weight!r}"),
        ('OPTIMIZER_VARIANT = "adamw"', f'OPTIMIZER_VARIANT = "{config.id}"'),
        ('LR_SCHEDULE = "cosine"', 'LR_SCHEDULE = "constant"'),
        ("SCHEDULER_TOTAL_STEPS = 555", "SCHEDULER_TOTAL_STEPS = 1000000"),
    ):
        text = replace_once(text, old, new)
    constants = (
        f'OPTIMIZER_KIND = "{config.kind}"\n'
        f"OPTIMIZER_BETAS = ({config.beta1!r}, {config.beta2!r})\n"
        f"OPTIMIZER_BETA3 = {config.beta3!r}\n"
        f"OPTIMIZER_ALPHA = {config.alpha!r}\n"
        f"OPTIMIZER_WARMUP = {config.optimizer_warmup}\n"
        f"MUON_NS_STEPS = {config.ns_steps}\n"
        f"PRECONDITION_FREQUENCY = {config.precondition_frequency}\n"
        f"MAX_PRECONDITIONER_DIM = {config.max_preconditioner_dim}\n"
        f"ADAFACTOR_BETA2_DECAY = {config.beta2_decay!r}\n"
        f"NADAM_MOMENTUM_DECAY = {config.momentum_decay!r}\n"
    )
    text = replace_once(text, "OBJECTIVE_CALLS = 0", constants + "OBJECTIVE_CALLS = 0")
    start = text.index("def build_optimizer(model, spec: OptimizerSpec):")
    end = text.index("\n\nSUBMISSION = Submission(", start)
    text = text[:start] + implementations.rstrip() + text[end:]
    for required in (
        "LATENT_LOSS_WEIGHT = 0.0",
        'AUXILIARY_REMEDY = "R2"',
        'AUXILIARY_SCHEDULE = "linear_1_250"',
        "return min(max(call / 250, 0.0), 1.0)",
        "AUXILIARY_GRADIENT_SCALE = 1.0",
        'LR_SCHEDULE = "constant"',
    ):
        if required not in text:
            raise ValueError(f"generated treatment contract missing: {required}")
    ast.parse(text)
    if len(text.encode("utf-8")) > 256 * 1024:
        raise ValueError("standalone source exceeds 256 KiB")
    return text


def validate_pair_sources(
    full: str, zero: str, expected_weight: float, cell_id: str
) -> None:
    differences = [
        (left, right)
        for left, right in zip(zero.splitlines(), full.splitlines(), strict=True)
        if left != right
    ]
    expected = [("DECODER_KL_WEIGHT = 0.0", f"DECODER_KL_WEIGHT = {expected_weight!r}")]
    if differences != expected:
        raise ValueError(
            f"{cell_id}: paired sources differ beyond KL weight: {differences}"
        )


def materialize_frozen_development(
    root: Path,
    source_root: Path,
    spec: dict[str, Any],
    predecessor_partition_path: Path,
) -> dict[str, Any]:
    expected = spec["frozen_development_partition"]["source_files_sha256"]
    observed_files = sorted(
        path.name for path in source_root.iterdir() if path.is_file()
    )
    if observed_files != ["dataset_config.json", "test.jsonl", "train.jsonl"]:
        raise ValueError(
            f"frozen development source contains unexpected files: {observed_files}"
        )
    for name, digest in expected.items():
        if sha256(source_root / name) != digest:
            raise ValueError(f"frozen development file changed: {name}")
    if sum(1 for _ in (source_root / "train.jsonl").open()) != 600:
        raise ValueError("frozen train count changed")
    if sum(1 for _ in (source_root / "test.jsonl").open()) != 100:
        raise ValueError("frozen development count changed")
    data_root = root / "data/development-id"
    data_root.mkdir(parents=True, exist_ok=True)
    for name in expected:
        shutil.copyfile(source_root / name, data_root / name)
    copied_files = sorted(path.name for path in data_root.iterdir() if path.is_file())
    if copied_files != ["dataset_config.json", "test.jsonl", "train.jsonl"]:
        raise ValueError("runtime data projection contains a forbidden split")
    return {
        "schema_version": 1,
        "status": "frozen-reused",
        "predecessor_partition_attestation_sha256": sha256(predecessor_partition_path),
        "outcomes_consulted_for_partition": False,
        "runtime_data_root": str(data_root),
        "runtime_data_root_files": copied_files,
        "runtime_file_sha256": {
            name: sha256(data_root / name) for name in copied_files
        },
        "train_examples": 600,
        "development_examples": 100,
        "confirmation_files_present": 0,
        "ood_files_present": 0,
        "loaded_splits": ["train", "development_id"],
        "evaluated_splits": ["development_id"],
        "confirmation_access": "prohibited-not-materialized",
        "ood_access": "prohibited-not-materialized",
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
    wave2_summary_path = Path(args.wave2_summary).resolve()
    wave1_summary_path = Path(args.wave1_summary).resolve()
    frozen_data_root = Path(args.frozen_development_root).resolve()
    predecessor_partition_path = Path(args.frozen_partition_attestation).resolve()
    failed_campaign_root = Path(args.failed_soap_campaign_root).resolve()
    spec, configs, exclusion = load_and_validate_spec(
        spec_path,
        wave2_summary_path,
        wave1_summary_path,
        predecessor_partition_path,
        failed_campaign_root,
    )
    if sha256(base_path) != EXPECTED_BASE_SHA256:
        raise ValueError("fixed L/WK10/S9/R2 source hash changed")
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if float(base_manifest["runtime"]["total_training_time_seconds"]) != 60.0:
        raise ValueError("official training budget must be exactly 60 seconds")
    if base_manifest["runtime"]["device"] != "cuda:0":
        raise ValueError("exact official cuda:0 manifest required")
    partition = materialize_frozen_development(
        root, frozen_data_root, spec, predecessor_partition_path
    )
    atomic_json(root / "configs/development-partition-attestation.json", partition)
    atomic_json(root / "configs/soap-exclusion-attestation.json", exclusion)

    base = base_path.read_text(encoding="utf-8")
    implementations = implementation_path.read_text(encoding="utf-8")
    source_paths: dict[tuple[str, float, str], str] = {}
    source_hashes: dict[str, dict[str, str]] = {}
    for config in configs:
        for weight in KL_WEIGHTS:
            label = WEIGHT_LABELS[weight]
            cell_id = f"{config.id}-{label}"
            generated = {
                variant: transform_source(
                    base, implementations, config, weight, variant
                )
                for variant in VARIANTS
            }
            validate_pair_sources(
                generated["nextlat-full"], generated["nextlat-zero"], weight, cell_id
            )
            source_hashes[cell_id] = {}
            for variant in VARIANTS:
                short = "full" if variant == "nextlat-full" else "zero"
                relative = (
                    f"submissions/wave2-stage1/{config.id.lower()}-{label}-{short}.py"
                )
                atomic_text(root / relative, generated[variant])
                source_paths[(config.id, weight, variant)] = relative
                source_hashes[cell_id][variant] = sha256(root / relative)

    for seed in SEEDS:
        manifest = json.loads(json.dumps(base_manifest))
        manifest["name"] = f"nextlat-wave2-paired-development-id-seed{seed}"
        manifest["data"]["data_root"] = partition["runtime_data_root"]
        manifest["runtime"]["seeds"] = [seed]
        atomic_json(
            root / f"manifests/h100_easy_e1-development-seed{seed}.json", manifest
        )

    cells = [(config, weight) for config in configs for weight in KL_WEIGHTS]
    rows: list[dict[str, str]] = []
    order = 0
    for seed_index, seed in enumerate(SEEDS):
        wave = cells if seed_index == 0 else list(reversed(cells))
        for cell_index, (config, weight) in enumerate(wave):
            variants = (
                VARIANTS
                if (cell_index + seed_index) % 2 == 0
                else tuple(reversed(VARIANTS))
            )
            label = WEIGHT_LABELS[weight]
            cell_id = f"{config.id}-{label}"
            for variant in variants:
                short = "full" if variant == "nextlat-full" else "zero"
                source_id = f"{cell_id}-{short}"
                rows.append(
                    {
                        "run_id": f"s1w2-{config.id.lower()}-{label}-{short}-seed{seed}",
                        "cell_id": cell_id,
                        "source_id": source_id,
                        "config_id": config.id,
                        "family": config.family,
                        "optimizer_kind": config.kind,
                        "seed": str(seed),
                        "variant": variant,
                        "pair_id": f"{cell_id.lower()}-seed{seed}",
                        "kl_weight": repr(weight),
                        "learning_rate": repr(config.lr),
                        "beta1": repr(config.beta1),
                        "beta2": repr(config.beta2),
                        "weight_decay": repr(config.weight_decay),
                        "beta3": repr(config.beta3),
                        "alpha": repr(config.alpha),
                        "optimizer_warmup": str(config.optimizer_warmup),
                        "ns_steps": str(config.ns_steps),
                        "precondition_frequency": str(config.precondition_frequency),
                        "max_preconditioner_dim": str(config.max_preconditioner_dim),
                        "beta2_decay": repr(config.beta2_decay),
                        "momentum_decay": repr(config.momentum_decay),
                        "source": source_paths[(config.id, weight, variant)],
                        "manifest": f"manifests/h100_easy_e1-development-seed{seed}.json",
                        "grid_order": str(order),
                    }
                )
                order += 1
    if len(rows) != 72 or len({row["run_id"] for row in rows}) != 72:
        raise ValueError("exact 72-task graph changed")
    expected_coverage = Counter(
        {
            (config.id, weight, seed, variant): 1
            for config in configs
            for weight in KL_WEIGHTS
            for seed in SEEDS
            for variant in VARIANTS
        }
    )
    if (
        Counter(
            (
                row["config_id"],
                float(row["kl_weight"]),
                int(row["seed"]),
                row["variant"],
            )
            for row in rows
        )
        != expected_coverage
    ):
        raise ValueError("optimizer/weight/seed/variant coverage changed")
    task_path = root / "configs/stage1-wave2-tasks.tsv"
    write_tsv(task_path, rows)
    atomic_text(
        root / "configs/prespecification.json", spec_path.read_text(encoding="utf-8")
    )
    atomic_text(
        root / "inputs/wave2-stage0-operational-summary.json",
        wave2_summary_path.read_text(encoding="utf-8"),
    )
    atomic_text(
        root / "inputs/wave1-stage0-operational-summary.json",
        wave1_summary_path.read_text(encoding="utf-8"),
    )
    graph = {
        "schema_version": 1,
        "campaign_id": spec["campaign_id"],
        "status": "prepared-not-launched",
        "architecture": spec["architecture"],
        "configuration_ids": list(CONFIG_IDS),
        "families": [item.family for item in configs],
        "kl_weights": list(KL_WEIGHTS),
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "weight_cell_count": 18,
        "task_count": 72,
        "pair_count": 36,
        "standalone_source_count": 36,
        "gpu_count": 8,
        "maximum_concurrent_tasks": 8,
        "treatment": spec["treatment"],
        "efficacy_gates": spec["efficacy_gates"],
        "selection": spec["selection"],
        "base_source_sha256": sha256(base_path),
        "implementations_sha256": sha256(implementation_path),
        "wave2_stage0_summary_sha256": sha256(wave2_summary_path),
        "wave1_stage0_summary_sha256": sha256(wave1_summary_path),
        "development_partition_attestation_sha256": sha256(
            root / "configs/development-partition-attestation.json"
        ),
        "soap_exclusion_attestation_sha256": sha256(
            root / "configs/soap-exclusion-attestation.json"
        ),
        "task_file_sha256": sha256(task_path),
        "source_sha256": source_hashes,
        "confirmation_files_materialized": 0,
        "ood_files_materialized": 0,
        "automatic_successor_launch": False,
        "hosted_submission": False,
    }
    atomic_json(root / "configs/stage1-wave2-graph.json", graph)
    print(json.dumps(graph, sort_keys=True, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--base-source", required=True)
    parser.add_argument("--implementations", required=True)
    parser.add_argument("--base-manifest", required=True)
    parser.add_argument("--wave2-summary", required=True)
    parser.add_argument("--wave1-summary", required=True)
    parser.add_argument("--frozen-development-root", required=True)
    parser.add_argument("--frozen-partition-attestation", required=True)
    parser.add_argument("--failed-soap-campaign-root", required=True)
    initialize(parser.parse_args())


if __name__ == "__main__":
    main()
