#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed materializer for DLMS p1 Stage 0A and its inert Stage 0B."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from dlms_p1_campaign import (
    BATCHES,
    METHODS,
    OFFICIAL_COMMIT,
    SOURCE_SHA256,
    STAGE0A_SEEDS,
    STAGE0B_SEEDS,
    SourceConfiguration,
    atomic_json,
    atomic_text,
    sha256,
    task_fields,
    transform_source,
    validate_train_only_root,
    write_tsv,
)

RECIPES = (
    ("A-legacy", "adamw", 3e-4, "cosine", "legacy"),
    ("A-constant", "adamw", 3e-3, "constant", "frozen"),
    ("A-budget-cosine", "adamw", 3e-3, "cosine", "frozen"),
    ("A-budget-wsd", "adamw", 3e-3, "wsd", "frozen"),
    ("N-0006", "capturable_nadam", 6e-4, "constant", "frozen"),
    ("N-0010", "capturable_nadam", 1e-3, "constant", "frozen"),
    ("M-0006", "native_muon", 6e-4, "constant", "frozen"),
    ("M-0010", "native_muon", 1e-3, "constant", "frozen"),
)


def load_spec(path: Path) -> dict:
    spec = json.loads(path.read_text())
    required = {
        "schema_version": 1,
        "official_commit": OFFICIAL_COMMIT,
        "source_sha256": SOURCE_SHA256,
        "training_budget_seconds": 60,
        "stage0a_seeds": list(STAGE0A_SEEDS),
        "stage0b_seeds": list(STAGE0B_SEEDS),
        "batch_sizes": list(BATCHES),
    }
    for key, value in required.items():
        if spec.get(key) != value:
            raise ValueError(f"prespecification changed at {key}")
    if spec.get("expected") != {
        "stage0a_tasks": 16,
        "stage0a_unique_sources": 8,
        "stage0b_tasks": 96,
        "stage0b_unique_sources": 48,
        "maximum_campaign_training_runs": 324,
    }:
        raise ValueError("bounded run-count contract changed")
    return spec


def load_bases(root: Path) -> dict[str, str]:
    result = {}
    for method in METHODS:
        path = root / "inputs" / f"{method}-current.py"
        if sha256(path) != SOURCE_SHA256[method]:
            raise ValueError(f"snapshotted {method} base source hash changed")
        result[method] = path.read_text()
    return result


def load_manifest(root: Path) -> dict:
    path = root / "inputs/h100_easy_e1.pinned-official.json"
    manifest = json.loads(path.read_text())
    if (
        float(manifest["runtime"]["total_training_time_seconds"]) != 60.0
        or manifest["runtime"]["device"] != "cuda:0"
        or manifest["data"]["drop_last"] is not True
    ):
        raise ValueError("pinned official 60-second H100 manifest changed")
    return manifest


def write_manifests(
    root: Path, stage: str, seeds: tuple[int, ...], manifest0: dict
) -> dict[int, str]:
    runtime_data = (
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    paths = {}
    for seed in seeds:
        manifest = json.loads(json.dumps(manifest0))
        manifest["name"] = f"dlms-p1-{stage}-train-only-seed{seed}"
        manifest["data"]["data_root"] = str(runtime_data)
        manifest["runtime"]["seeds"] = [seed]
        rel = f"manifests/{stage}-seed{seed}.json"
        atomic_json(root / rel, manifest)
        paths[seed] = rel
    return paths


def write_source(
    root: Path,
    stage: str,
    config_id: str,
    base: str,
    configuration: SourceConfiguration,
) -> tuple[str, str]:
    text, attestation = transform_source(base, configuration)
    rel = f"submissions/{stage}/{config_id}.py"
    atomic_text(root / rel, text)
    digest = sha256(root / rel)
    if digest != attestation["generated_sha256"]:
        raise ValueError("written generated source differs from attestation")
    atomic_json(
        root / f"configs/source-attestations/{stage}-{config_id}.json", attestation
    )
    return rel, digest


def materialize_stage0a(root: Path, spec: dict) -> dict:
    bases = load_bases(root)
    manifest0 = load_manifest(root)
    data_policy = validate_train_only_root(
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    manifests = write_manifests(root, "stage0a", STAGE0A_SEEDS, manifest0)
    sources: dict[str, tuple[str, str, SourceConfiguration]] = {}
    for method in METHODS:
        for batch in BATCHES:
            config_id = f"{method}-d2w128-b{batch}"
            cfg = SourceConfiguration(
                method=method,
                depth=2,
                width=128,
                heads=4,
                batch_size=batch,
                pad_loss_weight=1.0,
                loophole_rate=0.9 if method == "loopholing" else 0.0,
                optimizer_kind="adamw",
                learning_rate=3e-4,
                schedule="cosine",
                schedule_horizon=100_000,
            )
            rel, digest = write_source(root, "stage0a", config_id, bases[method], cfg)
            sources[config_id] = (rel, digest, cfg)
        config_id = f"{method}-current-default-anchor"
        cfg = SourceConfiguration(
            method=method,
            depth=4,
            width=256,
            heads=4,
            batch_size=256,
            pad_loss_weight=1.0,
            loophole_rate=0.9 if method == "loopholing" else 0.0,
            optimizer_kind="adamw",
            learning_rate=3e-4,
            schedule="cosine",
            schedule_horizon=100_000,
            exact_anchor=True,
        )
        rel, digest = write_source(root, "stage0a", config_id, bases[method], cfg)
        if digest != SOURCE_SHA256[method]:
            raise ValueError("current-default anchor is not byte-exact")
        sources[config_id] = (rel, digest, cfg)

    rows = []
    order = 0
    for seed_index, seed in enumerate(STAGE0A_SEEDS):
        batches = BATCHES if seed_index == 0 else tuple(reversed(BATCHES))
        for batch_index, batch in enumerate(batches):
            methods = (
                METHODS
                if (batch_index + seed_index) % 2 == 0
                else tuple(reversed(METHODS))
            )
            for method in methods:
                config_id = f"{method}-d2w128-b{batch}"
                rel, digest, cfg = sources[config_id]
                rows.append(
                    task_row(
                        run_id=f"0a-{method}-d2w128-b{batch}-seed{seed}",
                        stage="stage0a",
                        config_id=config_id,
                        pair_id=f"0a-d2w128-b{batch}-seed{seed}",
                        method=method,
                        role="horizon-loader-calibration",
                        seed=seed,
                        cfg=cfg,
                        source=rel,
                        source_sha=digest,
                        manifest=manifests[seed],
                        order=order,
                    )
                )
                order += 1
        methods = METHODS if seed_index == 0 else tuple(reversed(METHODS))
        for method in methods:
            config_id = f"{method}-current-default-anchor"
            rel, digest, cfg = sources[config_id]
            rows.append(
                task_row(
                    run_id=f"0a-{method}-current-default-anchor-seed{seed}",
                    stage="stage0a",
                    config_id=config_id,
                    pair_id=f"0a-current-default-anchor-seed{seed}",
                    method=method,
                    role="byte-exact-current-default-anchor",
                    seed=seed,
                    cfg=cfg,
                    source=rel,
                    source_sha=digest,
                    manifest=manifests[seed],
                    order=order,
                )
            )
            order += 1
    if len(rows) != 16 or len({row["run_id"] for row in rows}) != 16:
        raise ValueError("Stage 0A task count changed")
    if Counter(row["method"] for row in rows) != Counter({"plain": 8, "loopholing": 8}):
        raise ValueError("Stage 0A method balance changed")
    write_tsv(root / "configs/stage0a-tasks.tsv", task_fields(), rows)
    graph = {
        "schema_version": 1,
        "stage": "stage0a",
        "status": "materialized-not-run",
        "training_runs": 16,
        "unique_sources": 8,
        "seeds": list(STAGE0A_SEEDS),
        "calibration_architecture": {"depth": 2, "width": 128, "heads": 4},
        "batches": list(BATCHES),
        "anchors": {method: SOURCE_SHA256[method] for method in METHODS},
        "source_sha256": {key: value[1] for key, value in sources.items()},
        "task_file_sha256": sha256(root / "configs/stage0a-tasks.tsv"),
        "data_policy": data_policy,
        "successor_policy": "Stage 0B may only be materialized after every operational gate passes; it is never automatically submitted.",
    }
    atomic_json(root / "configs/stage0a-graph.json", graph)
    return graph


def task_row(
    *,
    run_id,
    stage,
    config_id,
    pair_id,
    method,
    role,
    seed,
    cfg,
    source,
    source_sha,
    manifest,
    order,
):
    return {
        "run_id": run_id,
        "stage": stage,
        "config_id": config_id,
        "pair_id": pair_id,
        "method": method,
        "role": role,
        "seed": seed,
        "depth": cfg.depth,
        "width": cfg.width,
        "heads": cfg.heads,
        "batch_size": cfg.batch_size,
        "pad_loss_weight": cfg.pad_loss_weight,
        "loophole_rate": cfg.loophole_rate,
        "optimizer_kind": cfg.optimizer_kind,
        "learning_rate": cfg.learning_rate,
        "schedule": cfg.schedule,
        "schedule_horizon": cfg.schedule_horizon,
        "source": source,
        "source_sha256": source_sha,
        "manifest": manifest,
        "grid_order": order,
    }


def materialize_stage0b(root: Path, spec: dict, horizons_path: Path) -> dict:
    if (root / "status/stage0b.execution-state.txt").exists():
        raise ValueError(
            "Stage 0B has already been materialized or assigned a lifecycle state"
        )
    analysis_path = root / "analysis/stage0a-operational-summary.json"
    analysis = json.loads(analysis_path.read_text())
    if (
        analysis.get("status") != "passed"
        or analysis.get("launch_eligible_stage0b") is not True
    ):
        raise ValueError("Stage 0A did not pass every operational gate")
    horizons_payload = json.loads(horizons_path.read_text())
    if horizons_payload.get("stage0a_summary_sha256") != sha256(analysis_path):
        raise ValueError("horizon freeze is not bound to the Stage 0A analysis")
    horizons = horizons_payload.get("horizons")
    expected_keys = {f"{method}:b{batch}" for method in METHODS for batch in BATCHES}
    if not isinstance(horizons, dict) or set(horizons) != expected_keys:
        raise ValueError("frozen horizon coverage changed")
    bases = load_bases(root)
    manifest0 = load_manifest(root)
    validate_train_only_root(
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    manifests = write_manifests(root, "stage0b", STAGE0B_SEEDS, manifest0)
    sources = {}
    for method in METHODS:
        for batch in BATCHES:
            for recipe_id, kind, lr, schedule, horizon_mode in RECIPES:
                horizon = (
                    100_000
                    if horizon_mode == "legacy"
                    else int(horizons[f"{method}:b{batch}"])
                )
                config_id = f"{method}-d2w128-b{batch}-{recipe_id.lower()}"
                cfg = SourceConfiguration(
                    method=method,
                    depth=2,
                    width=128,
                    heads=4,
                    batch_size=batch,
                    pad_loss_weight=1.0,
                    loophole_rate=0.9 if method == "loopholing" else 0.0,
                    optimizer_kind=kind,
                    learning_rate=lr,
                    schedule=schedule,
                    schedule_horizon=horizon,
                )
                rel, digest = write_source(
                    root, "stage0b", config_id, bases[method], cfg
                )
                sources[config_id] = (rel, digest, cfg, recipe_id)
    if len(sources) != 48:
        raise ValueError("Stage 0B unique source count changed")
    rows = []
    order = 0
    for seed_index, seed in enumerate(STAGE0B_SEEDS):
        batches = BATCHES if seed_index == 0 else tuple(reversed(BATCHES))
        recipes = RECIPES if seed_index == 0 else tuple(reversed(RECIPES))
        for batch in batches:
            for recipe_index, recipe in enumerate(recipes):
                recipe_id = recipe[0]
                methods = (
                    METHODS
                    if (recipe_index + seed_index) % 2 == 0
                    else tuple(reversed(METHODS))
                )
                for method in methods:
                    config_id = f"{method}-d2w128-b{batch}-{recipe_id.lower()}"
                    rel, digest, cfg, _ = sources[config_id]
                    rows.append(
                        task_row(
                            run_id=f"0b-{method}-b{batch}-{recipe_id.lower()}-seed{seed}",
                            stage="stage0b",
                            config_id=config_id,
                            pair_id=f"0b-b{batch}-{recipe_id.lower()}-seed{seed}",
                            method=method,
                            role="train-only-system-screen",
                            seed=seed,
                            cfg=cfg,
                            source=rel,
                            source_sha=digest,
                            manifest=manifests[seed],
                            order=order,
                        )
                    )
                    order += 1
    if len(rows) != 96 or len({row["run_id"] for row in rows}) != 96:
        raise ValueError("Stage 0B task count changed")
    write_tsv(root / "configs/stage0b-tasks.tsv", task_fields(), rows)
    graph = {
        "schema_version": 1,
        "stage": "stage0b",
        "status": "materialized-not-submitted",
        "training_runs": 96,
        "unique_sources": 48,
        "seeds": list(STAGE0B_SEEDS),
        "recipes": [
            {
                "id": rid,
                "optimizer_kind": kind,
                "learning_rate": lr,
                "schedule": schedule,
                "horizon_mode": mode,
            }
            for rid, kind, lr, schedule, mode in RECIPES
        ],
        "frozen_horizons_sha256": sha256(horizons_path),
        "stage0a_summary_sha256": sha256(analysis_path),
        "task_file_sha256": sha256(root / "configs/stage0b-tasks.tsv"),
        "source_sha256": {key: value[1] for key, value in sources.items()},
        "automatic_submission": False,
    }
    atomic_json(root / "configs/stage0b-graph.json", graph)
    atomic_text(
        root / "status/stage0b.execution-state.txt", "materialized:not-submitted\n"
    )
    return graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("stage0a", "stage0b"))
    parser.add_argument("--horizons", type=Path)
    args = parser.parse_args()
    root = args.run_root.resolve()
    spec = load_spec(args.spec)
    if args.phase == "stage0a":
        if args.horizons is not None:
            raise ValueError("Stage 0A does not accept horizons")
        result = materialize_stage0a(root, spec)
    else:
        if args.horizons is None:
            raise ValueError("Stage 0B requires frozen horizons")
        result = materialize_stage0b(root, spec, args.horizons.resolve())
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
