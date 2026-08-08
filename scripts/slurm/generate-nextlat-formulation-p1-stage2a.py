#!/usr/bin/env python3
"""Materialize the bounded fresh-seed formulation Stage 2A graph."""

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

SEEDS = (827, 829)
VARIANTS = ("nextlat-full", "nextlat-zero")
EXPECTED_IDS = ("F20", "F13", "F09", "F11", "F24", "F14")
TASK_FIELDS = (
    "run_id",
    "formulation_id",
    "stage1_rank",
    "formulation_slug",
    "seed",
    "variant",
    "pair_id",
    "transition_head",
    "latent_loss",
    "auxiliary_mask",
    "time_pairing",
    "temperature",
    "decoder_weight",
    "latent_weight",
    "learning_rate",
    "beta1",
    "beta2",
    "weight_decay",
    "source",
    "manifest",
    "grid_order",
)


def sha256(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as h:
        for c in iter(lambda: h.read(1024 * 1024), b""):
            d.update(c)
    return d.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_name(f".{path.name}.tmp")
    t.write_text(text)
    t.replace(path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(
        path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as h:
        w = csv.DictWriter(h, TASK_FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def source_pair_contract(full: Path, zero: Path) -> list[list[str]]:
    f, z = full.read_text().splitlines(), zero.read_text().splitlines()
    ast.parse(full.read_text())
    ast.parse(zero.read_text())
    differences = [
        [left, right] for left, right in zip(z, f, strict=True) if left != right
    ]
    if (
        len(differences) != 2
        or differences[0] != ["LATENT_LOSS_WEIGHT = 0.0", "LATENT_LOSS_WEIGHT = 0.1"]
        or differences[1][0] != "DECODER_KL_WEIGHT = 0.0"
    ):
        raise ValueError(
            f"source pair differs beyond exact two treatment coefficients: {differences}"
        )
    return differences


def initialize(args) -> dict:
    root = Path(args.run_root).resolve()
    spec_path = Path(args.spec).resolve()
    predecessor = Path(args.stage1_root).resolve()
    base_manifest_path = Path(args.base_manifest).resolve()
    spec = json.loads(spec_path.read_text())
    pins = spec["predecessor"]
    expected_paths = {
        "selection_sha256": predecessor / "analysis/formulation-stage1-selection.json",
        "graph_sha256": predecessor / "configs/formulation-graph.json",
        "output_manifest_sha256": predecessor / "env/formulation-output-sha256.txt",
        "immutable_manifest_sha256": predecessor / "env/immutable-sha256.txt",
        "development_partition_attestation_sha256": predecessor
        / "configs/development-partition-attestation.json",
    }
    for key, path in expected_paths.items():
        if sha256(path) != pins[key]:
            raise ValueError(f"predecessor {key} changed")
    analysis = json.loads(expected_paths["selection_sha256"].read_text())
    graph = json.loads(expected_paths["graph_sha256"].read_text())
    advanced = analysis.get("advanced")
    if not (
        analysis.get("status") == "completed"
        and analysis.get("advanced_count") == 6
        and tuple(x["formulation_id"] for x in advanced) == EXPECTED_IDS
        and analysis.get("confirmation_examples_accessed") == 0
        and analysis.get("ood_examples_accessed") == 0
        and analysis.get("stage2_job_launched") is False
        and analysis.get("muon_job_launched") is False
    ):
        raise ValueError("frozen Stage-1 selection/held-out-access contract changed")
    if (
        tuple(spec["fresh_development_seeds"]) != SEEDS
        or tuple(spec["advancing_formulations"]) != EXPECTED_IDS
        or spec["expected"]
        != {
            "formulation_count": 6,
            "standalone_source_count": 12,
            "pair_count": 12,
            "task_count": 24,
            "seed_count": 2,
            "gpu_count": 8,
            "waves": 3,
            "maximum_concurrent_tasks": 8,
        }
    ):
        raise ValueError("bounded Stage-2A graph changed")
    source_data = predecessor / "data/development-id"
    destination = root / "data/development-id"
    destination.mkdir(parents=True, exist_ok=True)
    expected_files = spec["frozen_development_partition"]["source_files_sha256"]
    if sorted(p.name for p in source_data.iterdir() if p.is_file()) != [
        "dataset_config.json",
        "test.jsonl",
        "train.jsonl",
    ]:
        raise ValueError("predecessor data root exposed unexpected files")
    for name, digest in expected_files.items():
        if sha256(source_data / name) != digest:
            raise ValueError(f"frozen development file changed: {name}")
        shutil.copyfile(source_data / name, destination / name)
    partition = {
        "schema_version": 1,
        "status": "frozen-reused-stage2a",
        "outcomes_consulted_for_partition": False,
        "predecessor_partition_attestation_sha256": sha256(
            expected_paths["development_partition_attestation_sha256"]
        ),
        "runtime_data_root": str(destination),
        "runtime_data_root_files": ["dataset_config.json", "test.jsonl", "train.jsonl"],
        "runtime_file_sha256": {
            n: sha256(destination / n) for n in sorted(expected_files)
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
    atomic_json(root / "configs/development-partition-attestation.json", partition)
    cells = {c["id"]: c for c in graph["oa_cells"]}
    source_attestation = {}
    copied = {}
    for selected in advanced:
        fid = selected["formulation_id"]
        cell = cells[fid]
        if selected["factors"] != {
            "transition_head": cell["head"],
            "latent_loss": cell["loss"],
            "auxiliary_mask": cell["mask"],
            "time_pairing": cell["pairing"],
            "temperature": cell["temperature"],
            "decoder_weight": cell["decoder_weight"],
        }:
            raise ValueError(f"{fid}: Stage-1 factors disagree")
        source_attestation[fid] = {}
        for variant in VARIANTS:
            short = "full" if variant == "nextlat-full" else "zero"
            matches = list(
                (predecessor / "submissions/formulation").glob(
                    f"{fid.lower()}-*-{short}.py"
                )
            )
            if len(matches) != 1:
                raise ValueError(f"{fid}/{variant}: predecessor source lookup differs")
            src = matches[0]
            expected_hash = graph["source_sha256"][fid][variant]
            if sha256(src) != expected_hash:
                raise ValueError(f"{fid}/{variant}: predecessor source hash changed")
            rel = f"submissions/stage2a/{src.name}"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, root / rel)
            copied[(fid, variant)] = rel
            source_attestation[fid][variant] = {
                "predecessor_relative_path": str(src.relative_to(predecessor)),
                "predecessor_sha256": expected_hash,
                "copied_relative_path": rel,
                "copied_sha256": sha256(root / rel),
            }
        source_attestation[fid]["pair_line_differences"] = source_pair_contract(
            root / copied[(fid, "nextlat-full")], root / copied[(fid, "nextlat-zero")]
        )
    base = json.loads(base_manifest_path.read_text())
    if (
        base["runtime"]["device"] != "cuda:0"
        or float(base["runtime"]["total_training_time_seconds"]) != 60.0
    ):
        raise ValueError("official-shaped runtime contract changed")
    manifests = {}
    for seed in SEEDS:
        manifest = json.loads(json.dumps(base))
        manifest["name"] = f"nextlat-formulation-stage2a-development-seed{seed}"
        manifest["data"]["data_root"] = str(destination)
        manifest["runtime"]["seeds"] = [seed]
        rel = f"manifests/h100_easy_e1-development-seed{seed}.json"
        atomic_json(root / rel, manifest)
        manifests[seed] = rel
    rows = []
    for seed_index, seed in enumerate(SEEDS):
        entries = advanced if seed_index == 0 else list(reversed(advanced))
        for entry_index, entry in enumerate(entries):
            fid = entry["formulation_id"]
            cell = cells[fid]
            variants = (
                VARIANTS
                if (seed_index + entry_index) % 2 == 0
                else tuple(reversed(VARIANTS))
            )
            for variant in variants:
                short = "full" if variant == "nextlat-full" else "zero"
                rows.append(
                    {
                        "run_id": f"nf2a-{fid.lower()}-{short}-seed{seed}",
                        "formulation_id": fid,
                        "stage1_rank": str(entry["selection_rank"]),
                        "formulation_slug": cell["slug"],
                        "seed": str(seed),
                        "variant": variant,
                        "pair_id": f"{fid.lower()}-seed{seed}",
                        "transition_head": cell["head"],
                        "latent_loss": cell["loss"],
                        "auxiliary_mask": cell["mask"],
                        "time_pairing": cell["pairing"],
                        "temperature": str(cell["temperature"]),
                        "decoder_weight": str(cell["decoder_weight"]),
                        "latent_weight": "0.1",
                        "learning_rate": "0.0006",
                        "beta1": "0.9",
                        "beta2": "0.98",
                        "weight_decay": "0.03",
                        "source": copied[(fid, variant)],
                        "manifest": manifests[seed],
                        "grid_order": str(len(rows)),
                    }
                )
    expected = Counter(
        {
            (fid, seed, variant): 1
            for fid in EXPECTED_IDS
            for seed in SEEDS
            for variant in VARIANTS
        }
    )
    if (
        len(rows) != 24
        or len({r["run_id"] for r in rows}) != 24
        or len({r["source"] for r in rows}) != 12
        or Counter((r["formulation_id"], int(r["seed"]), r["variant"]) for r in rows)
        != expected
    ):
        raise ValueError("exact 24-run coverage changed")
    tasks = root / "configs/stage2a-tasks.tsv"
    write_tsv(tasks, rows)
    graph2 = {
        "schema_version": 1,
        "campaign_id": spec["campaign_id"],
        "status": "prepared-not-launched",
        "stage": "formulation-stage2a",
        "seeds": list(SEEDS),
        "formulation_ids": list(EXPECTED_IDS),
        "task_count": 24,
        "pair_count": 12,
        "standalone_source_count": 12,
        "gpu_count": 8,
        "waves": 3,
        "maximum_concurrent_tasks": 8,
        "task_file_sha256": sha256(tasks),
        "source_attestation": source_attestation,
        "development_partition_attestation_sha256": sha256(
            root / "configs/development-partition-attestation.json"
        ),
        "predecessor_pins": pins,
        "gates": spec["gates"],
        "selection": spec["selection"],
        "muon_sensitivity_materialized": False,
        "muon_sensitivity_launched": False,
        "confirmation_files_materialized": 0,
        "ood_files_materialized": 0,
        "hosted_submission": False,
    }
    atomic_json(root / "configs/stage2a-graph.json", graph2)
    print(json.dumps(graph2, sort_keys=True, allow_nan=False))
    return graph2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--stage1-root", required=True)
    p.add_argument("--base-manifest", required=True)
    initialize(p.parse_args())


if __name__ == "__main__":
    main()
