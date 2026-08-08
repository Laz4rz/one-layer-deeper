#!/usr/bin/env python3
"""Generate the bounded 32-run train-only second optimizer wave."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_BASE_SHA256 = (
    "884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f"
)
EXPECTED_IDS = (
    "B0",
    "E0",
    "E1",
    "E2",
    "S0",
    "S1",
    "S2",
    "P0",
    "P1",
    "F0",
    "F1",
    "N0",
    "N1",
    "U0",
    "U1",
    "U2",
)
EXPECTED_FAMILY_COUNTS = {
    "baseline": 1,
    "ademamix": 3,
    "schedule_free_adamw": 3,
    "bounded_soap": 2,
    "device_safe_adafactor": 2,
    "capturable_nadam": 2,
    "native_muon": 3,
}
TASK_FIELDS = (
    "run_id",
    "config_id",
    "family",
    "optimizer_kind",
    "seed",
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
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one source fragment: {old!r}")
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
    def from_dict(cls, value: dict[str, Any]):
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


def load_and_validate_spec(path: Path):
    spec = json.loads(path.read_text())
    if spec.get("base_source_sha256") != EXPECTED_BASE_SHA256:
        raise ValueError("fixed base-source hash changed")
    if spec.get("stage0_seeds") != [733, 739]:
        raise ValueError("second-wave train-only seeds changed")
    configurations = [
        OptimizerConfig.from_dict(item)
        for item in spec.get("stage0_configurations", [])
    ]
    if tuple(item.id for item in configurations) != EXPECTED_IDS:
        raise ValueError("second-wave configuration IDs/order changed")
    observed_counts = {
        family: sum(item.family == family for item in configurations)
        for family in EXPECTED_FAMILY_COUNTS
    }
    if observed_counts != EXPECTED_FAMILY_COUNTS:
        raise ValueError(f"family/configuration coverage changed: {observed_counts}")
    if any(
        item.kind != item.family for item in configurations if item.family != "baseline"
    ):
        raise ValueError("non-baseline family/kind mapping changed")
    if configurations[0].kind != "fused_adamw":
        raise ValueError("baseline optimizer kind changed")
    if spec.get("expected") != {
        "configuration_count": 16,
        "task_count": 32,
        "gpu_count": 8,
        "waves": 4,
    }:
        raise ValueError("bounded Stage-0 size changed")
    references = spec.get("reference_sources", {})
    expected_pins = {
        "ademamix": "c3d73c09f1287e5c33b95189bb0aa7de0a5a7667",
        "schedule_free_adamw": "70785b53e778d0e872c0bbb75ff4ee54ee10c291",
        "soap": "a1e553530fde97d0e6b307d7c82ac6d38b072340",
        "native_torch": "7269437d655783a26cba32aa88195b741ff496aa",
    }
    if {
        key: references.get(key, {}).get("commit") for key in expected_pins
    } != expected_pins:
        raise ValueError("optimizer reference pins changed")
    if (
        spec.get("data_policy", {}).get("id_present") is not False
        or spec.get("data_policy", {}).get("ood_present") is not False
    ):
        raise ValueError("Stage 0 must remain train-only")
    return spec, configurations


def transform_source(base: str, implementations: str, item: OptimizerConfig) -> str:
    text = base
    for old, new in (
        ("LEARNING_RATE = 0.0003", f"LEARNING_RATE = {item.lr!r}"),
        ("WEIGHT_DECAY = 0.03", f"WEIGHT_DECAY = {item.weight_decay!r}"),
        ("BETAS = (0.9, 0.98)", f"BETAS = ({item.beta1!r}, {item.beta2!r})"),
        ("DECODER_KL_WEIGHT = 0.1", "DECODER_KL_WEIGHT = 0.0"),
        ('OPTIMIZER_VARIANT = "adamw"', f'OPTIMIZER_VARIANT = "{item.id}"'),
        ('LR_SCHEDULE = "cosine"', 'LR_SCHEDULE = "constant"'),
        ("SCHEDULER_TOTAL_STEPS = 555", "SCHEDULER_TOTAL_STEPS = 1000000"),
    ):
        text = replace_once(text, old, new)
    constants = (
        f'OPTIMIZER_KIND = "{item.kind}"\n'
        f"OPTIMIZER_BETAS = ({item.beta1!r}, {item.beta2!r})\n"
        f"OPTIMIZER_BETA3 = {item.beta3!r}\n"
        f"OPTIMIZER_ALPHA = {item.alpha!r}\n"
        f"OPTIMIZER_WARMUP = {item.optimizer_warmup}\n"
        f"MUON_NS_STEPS = {item.ns_steps}\n"
        f"PRECONDITION_FREQUENCY = {item.precondition_frequency}\n"
        f"MAX_PRECONDITIONER_DIM = {item.max_preconditioner_dim}\n"
        f"ADAFACTOR_BETA2_DECAY = {item.beta2_decay!r}\n"
        f"NADAM_MOMENTUM_DECAY = {item.momentum_decay!r}\n"
    )
    text = replace_once(text, "OBJECTIVE_CALLS = 0", constants + "OBJECTIVE_CALLS = 0")
    start = text.index("def build_optimizer(model, spec: OptimizerSpec):")
    end = text.index("\n\nSUBMISSION = Submission(", start)
    text = text[:start] + implementations.rstrip() + text[end:]
    ast.parse(text)
    if len(text.encode()) > 256 * 1024:
        raise ValueError("standalone source exceeds 256 KiB")
    return text


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="") as handle:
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
    spec, configurations = load_and_validate_spec(spec_path)
    if sha256(base_path) != EXPECTED_BASE_SHA256:
        raise ValueError("fixed selected L/WK10/S9/R2 source hash mismatch")
    runtime_data = (
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    if sorted(path.name for path in runtime_data.iterdir() if path.is_file()) != [
        "dataset_config.json",
        "train.jsonl",
        "train_probe.jsonl",
    ]:
        raise ValueError("runtime data is not the exact train-only projection")
    base_manifest = json.loads(manifest_path.read_text())
    if float(base_manifest["runtime"]["total_training_time_seconds"]) != 60.0:
        raise ValueError("training budget changed")
    if not str(base_manifest["runtime"]["device"]).startswith("cuda"):
        raise ValueError("CUDA manifest required")
    base_manifest["data"]["data_root"] = str(runtime_data)
    base = base_path.read_text()
    implementations = implementation_path.read_text()
    generated = {
        item.id: transform_source(base, implementations, item)
        for item in configurations
    }
    atomic_text(root / "configs/prespecification.json", spec_path.read_text())
    for seed in spec["stage0_seeds"]:
        manifest = json.loads(json.dumps(base_manifest))
        manifest["runtime"]["seeds"] = [seed]
        manifest["name"] = f"nextlat-wave2-train-only-seed{seed}"
        atomic_json(
            root / f"manifests/h100_easy_e1-train-only-seed{seed}.json", manifest
        )
    source_paths = {}
    for item in configurations:
        relative = f"submissions/stage0/{item.id.lower()}-{item.kind}-zero.py"
        atomic_text(root / relative, generated[item.id])
        source_paths[item.id] = relative
    rows = []
    order = 0
    for seed_index, seed in enumerate(spec["stage0_seeds"]):
        wave = configurations if seed_index == 0 else list(reversed(configurations))
        for item in wave:
            rows.append(
                {
                    "run_id": f"s0w2-{item.id.lower()}-zero-seed{seed}",
                    "config_id": item.id,
                    "family": item.family,
                    "optimizer_kind": item.kind,
                    "seed": str(seed),
                    "learning_rate": repr(item.lr),
                    "beta1": repr(item.beta1),
                    "beta2": repr(item.beta2),
                    "weight_decay": repr(item.weight_decay),
                    "ns_steps": str(item.ns_steps),
                    "source": source_paths[item.id],
                    "manifest": f"manifests/h100_easy_e1-train-only-seed{seed}.json",
                    "grid_order": str(order),
                }
            )
            order += 1
    if len(rows) != 32 or len({row["run_id"] for row in rows}) != 32:
        raise ValueError("exact 32-task graph changed")
    write_tsv(root / "configs/stage0-wave2-tasks.tsv", rows)
    graph = {
        "schema_version": 1,
        "campaign_id": spec["campaign_id"],
        "status": "prepared-not-launched",
        "configuration_ids": list(EXPECTED_IDS),
        "families": EXPECTED_FAMILY_COUNTS,
        "seeds": spec["stage0_seeds"],
        "task_count": 32,
        "standalone_source_count": 16,
        "gpu_count": 8,
        "waves": 4,
        "train_only": True,
        "automatic_successor_stages": False,
        "hosted_submission": False,
        "base_source_sha256": sha256(base_path),
        "implementations_sha256": sha256(implementation_path),
        "runtime_data_sha256": {
            path.name: sha256(path)
            for path in sorted(runtime_data.iterdir())
            if path.is_file()
        },
        "source_sha256": {
            item.id: sha256(root / source_paths[item.id]) for item in configurations
        },
        "task_file_sha256": sha256(root / "configs/stage0-wave2-tasks.tsv"),
    }
    atomic_json(root / "configs/stage0-wave2-graph.json", graph)
    print(json.dumps(graph, sort_keys=True, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--base-source", required=True)
    parser.add_argument("--implementations", required=True)
    parser.add_argument("--base-manifest", required=True)
    initialize(parser.parse_args())


if __name__ == "__main__":
    main()
