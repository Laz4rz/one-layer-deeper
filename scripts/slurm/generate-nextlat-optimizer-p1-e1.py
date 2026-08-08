#!/usr/bin/env python3
"""Generate the bounded 16-run p1 NextLat optimizer calibration."""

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
EXPECTED_CONFIG_IDS = ("A0", "A1", "M0", "M1", "L0", "L1", "R0", "R1")
EXPECTED_KINDS = {"fused_adamw", "muon", "lion", "radam"}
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


def load_and_validate_spec(path: Path) -> tuple[dict[str, Any], list[OptimizerConfig]]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("base_source_sha256") != EXPECTED_BASE_SHA256:
        raise ValueError("fixed selected p1 base-source hash changed")
    if spec.get("stage0_seeds") != [601, 607]:
        raise ValueError("Stage-0 seeds must remain exactly [601, 607]")
    configurations = [
        OptimizerConfig.from_dict(item)
        for item in spec.get("stage0_configurations", [])
    ]
    if tuple(item.id for item in configurations) != EXPECTED_CONFIG_IDS:
        raise ValueError("Stage-0 configuration IDs/order changed")
    if {item.kind for item in configurations} != EXPECTED_KINDS:
        raise ValueError("Stage-0 optimizer-kind coverage changed")
    if any(
        sum(item.family == family for item in configurations) != 2
        for family in EXPECTED_KINDS
    ):
        raise ValueError("each optimizer family requires exactly two LR cells")
    if any(item.ns_steps != 3 for item in configurations if item.kind == "muon"):
        raise ValueError("minimal Muon screen is fixed to three Newton-Schulz steps")
    if any(item.ns_steps != 0 for item in configurations if item.kind != "muon"):
        raise ValueError("Newton-Schulz steps are only valid for Muon")
    expected = spec.get("expected")
    if expected != {
        "configuration_count": 8,
        "standalone_source_count": 8,
        "task_count": 16,
        "gpu_count": 8,
    }:
        raise ValueError("bounded Stage-0 size contract changed")
    references = spec.get("reference_sources", {})
    if references.get("lion", {}).get("commit") != (
        "6a54c8741e7c3265d4547c4f35f47a0391122dc5"
    ):
        raise ValueError("Lion reference pin changed")
    if references.get("native", {}).get("version") != "2.12.1+cu130":
        raise ValueError("native Torch pin changed")
    return spec, configurations


def transform_source(
    base: str, implementations: str, configuration: OptimizerConfig
) -> str:
    """Create one standalone zero-control source with fixed p1 science."""
    text = base
    replacements = (
        ("LEARNING_RATE = 0.0003", f"LEARNING_RATE = {configuration.lr!r}"),
        ("WEIGHT_DECAY = 0.03", f"WEIGHT_DECAY = {configuration.weight_decay!r}"),
        (
            "BETAS = (0.9, 0.98)",
            f"BETAS = ({configuration.beta1!r}, {configuration.beta2!r})",
        ),
        ("DECODER_KL_WEIGHT = 0.1", "DECODER_KL_WEIGHT = 0.0"),
        ('OPTIMIZER_VARIANT = "adamw"', f'OPTIMIZER_VARIANT = "{configuration.id}"'),
        ('LR_SCHEDULE = "cosine"', 'LR_SCHEDULE = "constant"'),
        ("SCHEDULER_TOTAL_STEPS = 555", "SCHEDULER_TOTAL_STEPS = 1000000"),
    )
    for old, new in replacements:
        text = replace_once(text, old, new)
    text = replace_once(
        text,
        "OBJECTIVE_CALLS = 0",
        f'OPTIMIZER_KIND = "{configuration.kind}"\n'
        f"OPTIMIZER_BETAS = ({configuration.beta1!r}, {configuration.beta2!r})\n"
        f"MUON_NS_STEPS = {configuration.ns_steps}\n"
        "OBJECTIVE_CALLS = 0",
    )
    start = text.index("def build_optimizer(model, spec: OptimizerSpec):")
    end = text.index("\n\nSUBMISSION = Submission(", start)
    text = text[:start] + implementations.rstrip() + text[end:]
    ast.parse(text)
    if len(text.encode("utf-8")) > 256 * 1024:
        raise ValueError("generated standalone source exceeds 256 KiB")
    return text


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

    spec, configurations = load_and_validate_spec(spec_path)
    if sha256(base_path) != EXPECTED_BASE_SHA256:
        raise ValueError("fixed selected L/WK10/S9/R2 source SHA-256 mismatch")
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if float(base_manifest["runtime"]["total_training_time_seconds"]) != 60.0:
        raise ValueError("official manifest training budget must be exactly 60 seconds")
    if not str(base_manifest["runtime"]["device"]).startswith("cuda"):
        raise ValueError("Stage 0 requires the official CUDA manifest")

    base = base_path.read_text(encoding="utf-8")
    implementations = implementation_path.read_text(encoding="utf-8")
    generated = {
        item.id: transform_source(base, implementations, item)
        for item in configurations
    }

    atomic_text(root / "configs" / "prespecification.json", spec_path.read_text())
    for seed in spec["stage0_seeds"]:
        manifest = json.loads(json.dumps(base_manifest))
        manifest["runtime"]["seeds"] = [seed]
        atomic_json(root / "manifests" / f"h100_easy_e1-seed{seed}.json", manifest)
    source_paths: dict[str, str] = {}
    for item in configurations:
        relative = f"submissions/stage0/{item.id.lower()}-{item.kind}-zero.py"
        atomic_text(root / relative, generated[item.id])
        source_paths[item.id] = relative

    rows: list[dict[str, str]] = []
    order = 0
    # One cell per optimizer configuration in each eight-GPU wave. Reverse the
    # second wave to avoid retaining a fixed launch-position ordering.
    for seed_index, seed in enumerate(spec["stage0_seeds"]):
        wave = configurations if seed_index == 0 else list(reversed(configurations))
        for item in wave:
            rows.append(
                {
                    "run_id": f"s0-{item.id.lower()}-zero-seed{seed}",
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
                    "manifest": f"manifests/h100_easy_e1-seed{seed}.json",
                    "grid_order": str(order),
                }
            )
            order += 1
    if len(rows) != 16 or len({row["run_id"] for row in rows}) != 16:
        raise ValueError("exact 16-task Stage-0 graph changed")
    write_tsv(root / "configs" / "stage0-tasks.tsv", rows)

    graph = {
        "schema_version": 1,
        "campaign_id": spec["campaign_id"],
        "status": "prepared-not-launched",
        "architecture": spec["architecture"],
        "optimizer_families": sorted(EXPECTED_KINDS),
        "configuration_ids": list(EXPECTED_CONFIG_IDS),
        "seeds": spec["stage0_seeds"],
        "standalone_source_count": len(generated),
        "task_count": len(rows),
        "gpu_count": 8,
        "waves": 2,
        "automatic_successor_stages": False,
        "hosted_submission": False,
        "base_source_sha256": sha256(base_path),
        "implementations_sha256": sha256(implementation_path),
        "prespecification_sha256": sha256(root / "configs" / "prespecification.json"),
        "task_file_sha256": sha256(root / "configs" / "stage0-tasks.tsv"),
        "source_sha256": {
            item.id: sha256(root / source_paths[item.id]) for item in configurations
        },
    }
    atomic_json(root / "configs" / "stage0-graph.json", graph)
    print(json.dumps(graph, sort_keys=True, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--base-source", required=True)
    parser.add_argument("--implementations", required=True)
    parser.add_argument("--base-manifest", required=True)
    args = parser.parse_args()
    initialize(args)


if __name__ == "__main__":
    main()
