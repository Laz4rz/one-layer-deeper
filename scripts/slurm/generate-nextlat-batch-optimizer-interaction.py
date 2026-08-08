#!/usr/bin/env python3
"""Materialize the prespecified 144-run small-batch/optimizer interaction screen."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

BASE_SHA = "884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f"
SEEDS = (881, 883)
BATCHES = (32, 64, 128, 256)
VARIANTS = ("nextlat-full", "nextlat-zero")
FAMILIES = (
    ("A", "fused_adamw", "fused_adamw", (0.0003, 0.0006, 0.001), 0),
    ("N", "capturable_nadam", "capturable_nadam", (0.0003, 0.0006, 0.001), 0),
    ("U", "native_muon", "native_muon", (0.0006, 0.001, 0.002), 3),
)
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def dump(path, obj):
    atomic(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one {old!r}, got {text.count(old)}")
    return text.replace(old, new)


def lr_label(lr):
    return {0.0003: "03", 0.0006: "06", 0.001: "10", 0.002: "20"}[lr]


def cells():
    return [
        (fid, family, kind, batch, lr, ns, f"{fid}-b{batch:03d}-lr{lr_label(lr)}")
        for fid, family, kind, lrs, ns in FAMILIES
        for batch in BATCHES
        for lr in lrs
    ]


def validate_spec(spec):
    if (
        spec.get("base_source_sha256") != BASE_SHA
        or tuple(spec.get("seeds", ())) != SEEDS
        or tuple(spec.get("batch_sizes", ())) != BATCHES
        or spec.get("kl_weight") != 0.1
    ):
        raise ValueError("fixed source/grid changed")
    if spec.get("expected") != {
        "family_count": 3,
        "batch_count": 4,
        "lr_count_per_family": 3,
        "cell_count": 36,
        "standalone_source_count": 72,
        "pair_count": 72,
        "task_count": 144,
        "gpu_count": 8,
        "maximum_concurrent_tasks": 8,
    }:
        raise ValueError("bounded size changed")
    if spec["dataloader_accounting"] != {
        "drop_last": True,
        "physical_train_examples": 600,
        "batches_per_cycle": {"32": 18, "64": 9, "128": 4, "256": 2},
        "examples_per_complete_cycle": {"32": 576, "64": 576, "128": 512, "256": 512},
        "require_multiple_cycles": True,
        "report_steps_per_second": True,
        "report_examples_per_second": True,
    }:
        raise ValueError("E1 cycling accounting changed")
    if len(cells()) != 36 or len({x[-1] for x in cells()}) != 36:
        raise ValueError("cell construction changed")


def transform(base, impl, kind, cell, batch, lr, ns, variant):
    weight = 0.1 if variant == "nextlat-full" else 0.0
    text = base
    for old, new in (
        ("TRAIN_BATCH_SIZE = 256", f"TRAIN_BATCH_SIZE = {batch}"),
        ("LEARNING_RATE = 0.0003", f"LEARNING_RATE = {lr!r}"),
        ("DECODER_KL_WEIGHT = 0.1", f"DECODER_KL_WEIGHT = {weight!r}"),
        ('OPTIMIZER_VARIANT = "adamw"', f'OPTIMIZER_VARIANT = "{cell}"'),
        ('LR_SCHEDULE = "cosine"', 'LR_SCHEDULE = "constant"'),
        ("SCHEDULER_TOTAL_STEPS = 555", "SCHEDULER_TOTAL_STEPS = 1000000"),
    ):
        text = once(text, old, new)
    constants = f'OPTIMIZER_KIND = "{kind}"\nOPTIMIZER_BETAS = (0.9, 0.98)\nOPTIMIZER_BETA3 = 0.9999\nOPTIMIZER_ALPHA = 0.0\nOPTIMIZER_WARMUP = 0\nMUON_NS_STEPS = {ns}\nPRECONDITION_FREQUENCY = 0\nMAX_PRECONDITIONER_DIM = 0\nADAFACTOR_BETA2_DECAY = -0.8\nNADAM_MOMENTUM_DECAY = 0.004\n'
    text = once(text, "OBJECTIVE_CALLS = 0", constants + "OBJECTIVE_CALLS = 0")
    start = text.index("def build_optimizer(model, spec: OptimizerSpec):")
    end = text.index("\n\nSUBMISSION = Submission(", start)
    text = text[:start] + impl.rstrip() + text[end:]
    required = (
        "LATENT_LOSS_WEIGHT = 0.0",
        'AUXILIARY_REMEDY = "R2"',
        'AUXILIARY_SCHEDULE = "linear_1_250"',
        "return min(max(call / 250, 0.0), 1.0)",
        "AUXILIARY_GRADIENT_SCALE = 1.0",
        'LR_SCHEDULE = "constant"',
        "WEIGHT_DECAY = 0.03",
    )
    if any(x not in text for x in required):
        raise ValueError("generated source lost fixed contract")
    ast.parse(text)
    if len(text.encode()) > 256 * 1024:
        raise ValueError("source too large")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--base-source", required=True)
    ap.add_argument("--implementations", required=True)
    ap.add_argument("--base-manifest", required=True)
    ap.add_argument("--frozen-development-root", required=True)
    a = ap.parse_args()
    root = Path(a.run_root).resolve()
    spec = json.loads(Path(a.spec).read_text())
    validate_spec(spec)
    if sha(a.base_source) != BASE_SHA:
        raise ValueError("base source hash changed")
    source_data = Path(a.frozen_development_root).resolve()
    expected = spec["frozen_development_partition"]["source_files_sha256"]
    files = sorted(p.name for p in source_data.iterdir() if p.is_file())
    if files != ["dataset_config.json", "test.jsonl", "train.jsonl"]:
        raise ValueError(f"development source files differ: {files}")
    for name, digest in expected.items():
        if sha(source_data / name) != digest:
            raise ValueError(f"frozen file changed: {name}")
    if (
        sum(1 for _ in (source_data / "train.jsonl").open()) != 600
        or sum(1 for _ in (source_data / "test.jsonl").open()) != 100
    ):
        raise ValueError("frozen counts changed")
    data = root / "data/development-id"
    data.mkdir(parents=True, exist_ok=True)
    for name in expected:
        shutil.copyfile(source_data / name, data / name)
    partition = {
        "schema_version": 1,
        "status": "frozen-reused",
        "outcomes_consulted_for_partition": False,
        "runtime_data_root": str(data),
        "runtime_data_root_files": files,
        "runtime_file_sha256": {n: sha(data / n) for n in files},
        "train_examples": 600,
        "development_examples": 100,
        "confirmation_files_present": 0,
        "ood_files_present": 0,
        "loaded_splits": ["train", "development_id"],
        "evaluated_splits": ["development_id"],
        "confirmation_access": "prohibited-not-materialized",
        "ood_access": "prohibited-not-materialized",
    }
    dump(root / "configs/development-partition-attestation.json", partition)
    base = Path(a.base_source).read_text()
    impl = Path(a.implementations).read_text()
    paths = {}
    hashes = {}
    for fid, family, kind, batch, lr, ns, cell in cells():
        made = {
            v: transform(base, impl, kind, cell, batch, lr, ns, v) for v in VARIANTS
        }
        diffs = [
            (x, y)
            for x, y in zip(
                made["nextlat-zero"].splitlines(),
                made["nextlat-full"].splitlines(),
                strict=True,
            )
            if x != y
        ]
        if diffs != [("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.1")]:
            raise ValueError(f"{cell}: pair differs beyond KL: {diffs}")
        hashes[cell] = {}
        for variant in VARIANTS:
            short = "full" if variant.endswith("full") else "zero"
            rel = f"submissions/batch-optimizer/{cell.lower()}-{short}.py"
            atomic(root / rel, made[variant])
            paths[(cell, variant)] = rel
            hashes[cell][variant] = sha(root / rel)
    manifest0 = json.loads(Path(a.base_manifest).read_text())
    if (
        float(manifest0["runtime"]["total_training_time_seconds"]) != 60
        or manifest0["runtime"]["device"] != "cuda:0"
    ):
        raise ValueError("official 60-second cuda manifest changed")
    for seed in SEEDS:
        m = json.loads(json.dumps(manifest0))
        m["name"] = f"nextlat-batch-optimizer-development-seed{seed}"
        m["data"]["data_root"] = str(data)
        m["runtime"]["seeds"] = [seed]
        dump(root / f"manifests/h100_easy_e1-development-seed{seed}.json", m)
    rows = []
    order = 0
    allcells = cells()
    for si, seed in enumerate(SEEDS):
        wave = allcells if si == 0 else list(reversed(allcells))
        for ci, (fid, family, kind, batch, lr, ns, cell) in enumerate(wave):
            variants = VARIANTS if (ci + si) % 2 == 0 else tuple(reversed(VARIANTS))
            for variant in variants:
                short = "full" if variant.endswith("full") else "zero"
                source_id = f"{cell}-{short}"
                rows.append(
                    {
                        "run_id": f"boi-{cell.lower()}-{short}-seed{seed}",
                        "cell_id": cell,
                        "source_id": source_id,
                        "config_id": cell,
                        "family": family,
                        "optimizer_kind": kind,
                        "batch_size": str(batch),
                        "seed": str(seed),
                        "variant": variant,
                        "pair_id": f"{cell.lower()}-seed{seed}",
                        "kl_weight": "0.1",
                        "learning_rate": repr(lr),
                        "beta1": "0.9",
                        "beta2": "0.98",
                        "weight_decay": "0.03",
                        "beta3": "0.9999",
                        "alpha": "0.0",
                        "optimizer_warmup": "0",
                        "ns_steps": str(ns),
                        "precondition_frequency": "0",
                        "max_preconditioner_dim": "0",
                        "beta2_decay": "-0.8",
                        "momentum_decay": "0.004",
                        "source": paths[(cell, variant)],
                        "manifest": f"manifests/h100_easy_e1-development-seed{seed}.json",
                        "grid_order": str(order),
                    }
                )
                order += 1
    if len(rows) != 144 or len({r["run_id"] for r in rows}) != 144:
        raise ValueError("task count differs")
    expected_cov = Counter(
        (cell, seed, v) for *_, cell in allcells for seed in SEEDS for v in VARIANTS
    )
    if (
        Counter((r["cell_id"], int(r["seed"]), r["variant"]) for r in rows)
        != expected_cov
    ):
        raise ValueError("coverage differs")
    task = root / "configs/batch-optimizer-tasks.tsv"
    task.parent.mkdir(parents=True, exist_ok=True)
    with task.open("w", newline="") as h:
        w = csv.DictWriter(h, FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    graph = {
        "schema_version": 1,
        "campaign_id": spec["campaign_id"],
        "status": "prepared-not-launched",
        "families": [x[1] for x in FAMILIES],
        "batches": list(BATCHES),
        "seeds": list(SEEDS),
        "cell_count": 36,
        "source_count": 72,
        "pair_count": 72,
        "task_count": 144,
        "gpu_count": 8,
        "common_draws": True,
        "fixed_250_call_ramp": True,
        "development_only": True,
        "confirmation_files_materialized": 0,
        "ood_files_materialized": 0,
        "automatic_successor_stages": False,
        "hosted_submission": False,
        "base_source_sha256": sha(a.base_source),
        "implementations_sha256": sha(a.implementations),
        "partition_attestation_sha256": sha(
            root / "configs/development-partition-attestation.json"
        ),
        "source_sha256": hashes,
        "task_file_sha256": sha(task),
    }
    dump(root / "configs/batch-optimizer-graph.json", graph)
    print(json.dumps(graph, sort_keys=True))


if __name__ == "__main__":
    main()
