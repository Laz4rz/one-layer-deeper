#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Materialize, but never launch, the train-only architecture screen from Stage 0B selections."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from dlms_p1_campaign_stage0b import (
    METHODS,
    OFFICIAL_COMMIT,
    SOURCE_SHA256,
    SourceConfiguration,
    atomic_json,
    atomic_text,
    read_tsv,
    sha256,
    task_fields,
    transform_source,
    validate_train_only_root,
    write_tsv,
)

STAGE1_SEEDS = (1031, 1033)
ARCHITECTURES = (
    (2, 128, 4),
    (2, 256, 4),
    (2, 512, 4),
    (4, 128, 4),
    (4, 256, 4),
    (4, 512, 4),
)
FAMILY_CAPS = {"adamw": 2, "capturable_nadam": 1, "native_muon": 1}


def write_manifest(root: Path, seed: int, manifest0: dict) -> str:
    manifest = json.loads(json.dumps(manifest0))
    manifest["name"] = f"dlms-p1-stage1-train-only-seed{seed}"
    manifest["runtime"]["seeds"] = [seed]
    manifest["data"]["data_root"] = str(
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    rel = f"manifests/stage1-seed{seed}.json"
    atomic_json(root / rel, manifest)
    return rel


def task_row(
    *,
    run_id,
    config_id,
    pair_id,
    method,
    seed,
    cfg,
    source,
    source_sha,
    manifest,
    order,
):
    return {
        "run_id": run_id,
        "stage": "stage1",
        "config_id": config_id,
        "pair_id": pair_id,
        "method": method,
        "role": "selected-system-train-only-architecture-screen",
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


def materialize(root: Path, selection_path: Path, policy_path: Path) -> dict:
    state_path = root / "status/stage1.execution-state.txt"
    if state_path.exists() or (root / "configs/stage1-tasks.tsv").exists():
        raise ValueError("Stage 1 already has a lifecycle or task state")
    policy = json.loads(policy_path.read_text())
    stage1_policy = policy.get("stage1_materialization", {})
    if not (
        tuple(stage1_policy.get("seeds", [])) == STAGE1_SEEDS
        and [
            (item["depth"], item["width"], item["heads"])
            for item in stage1_policy.get("architecture_grid", [])
        ]
        == list(ARCHITECTURES)
        and int(stage1_policy.get("maximum_selected_systems", 0)) == 4
        and int(stage1_policy.get("maximum_tasks", 0)) == 96
        and float(stage1_policy.get("pad_loss_weight")) == 1.0
        and float(stage1_policy.get("loopholing_rate")) == 0.9
    ):
        raise ValueError("Stage 1 prespecified materialization policy changed")
    selection = json.loads(selection_path.read_text())
    summary_path = root / "analysis/stage0b-train-only-summary.json"
    if not (
        selection.get("status") == "selected-from-passed-train-only-stage0b"
        and selection.get("stage0b_summary_sha256") == sha256(summary_path)
        and selection.get("selection_policy_sha256") == sha256(policy_path)
        and selection.get("stage0b_task_file_sha256")
        == sha256(root / "configs/stage0b-tasks.tsv")
        and selection.get("stage0b_graph_sha256")
        == sha256(root / "configs/stage0b-graph.json")
        and selection.get("frozen_horizons_sha256")
        == sha256(root / "configs/stage0a-frozen-horizons.json")
        and selection.get("development_metrics_used") is False
        and selection.get("confirmation_metrics_used") is False
        and selection.get("ood_metrics_used") is False
    ):
        raise ValueError("Stage 0B selection binding changed")
    summary = json.loads(summary_path.read_text())
    if (
        summary.get("status") != "passed"
        or summary.get("stage1_materialization_eligible") is not True
    ):
        raise ValueError("Stage 0B analysis is not Stage-1 eligible")
    selected = selection.get("selected_systems", [])
    if not 1 <= len(selected) <= 4 or int(
        selection.get("selected_system_count", -1)
    ) != len(selected):
        raise ValueError("selected-system count lies outside the cap")
    counts = Counter(item["optimizer_kind"] for item in selected)
    if any(counts[kind] > cap for kind, cap in FAMILY_CAPS.items()) or set(
        counts
    ) - set(FAMILY_CAPS):
        raise ValueError("selected systems violate optimizer family caps")
    if len({item["system_id"] for item in selected}) != len(selected):
        raise ValueError("duplicate selected system")

    runtime_data = (
        root
        / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
    )
    data_policy = validate_train_only_root(runtime_data)
    manifest0 = json.loads(
        (root / "inputs/h100_easy_e1.pinned-official.json").read_text()
    )
    if not (
        float(manifest0["runtime"]["total_training_time_seconds"]) == 60.0
        and manifest0["runtime"]["device"] == "cuda:0"
        and manifest0["data"]["drop_last"] is True
        and (root / "evaluator/.official-contract-commit").read_text().strip()
        == OFFICIAL_COMMIT
    ):
        raise ValueError("pinned official manifest/evaluator changed")
    manifests = {seed: write_manifest(root, seed, manifest0) for seed in STAGE1_SEEDS}
    bases = {}
    for method in METHODS:
        base_path = root / f"inputs/{method}-current.py"
        if sha256(base_path) != SOURCE_SHA256[method]:
            raise ValueError(f"snapshotted {method} source changed")
        bases[method] = base_path.read_text()

    stage0b_tasks = read_tsv(root / "configs/stage0b-tasks.tsv")
    representative = {}
    for item in selected:
        sid = item["system_id"]
        batch = int(item["batch_size"])
        recipe = item["recipe_id"].lower()
        for method in METHODS:
            matches = [
                task
                for task in stage0b_tasks
                if task["method"] == method
                and int(task["batch_size"]) == batch
                and task["config_id"].endswith(f"-{recipe}")
            ]
            if len(matches) != 2:
                raise ValueError(f"selected Stage 0B evidence differs: {sid}/{method}")
            invariant_keys = (
                "optimizer_kind",
                "learning_rate",
                "schedule",
                "schedule_horizon",
                "batch_size",
                "pad_loss_weight",
                "loophole_rate",
            )
            if any(
                matches[0][key] != row[key]
                for row in matches[1:]
                for key in invariant_keys
            ):
                raise ValueError(f"selected system varies by seed: {sid}/{method}")
            if (
                matches[0]["optimizer_kind"] != item["optimizer_kind"]
                or int(matches[0]["batch_size"]) != batch
            ):
                raise ValueError(f"selected system identity differs: {sid}/{method}")
            representative[(sid, method)] = matches[0]

    sources = {}
    for item in selected:
        sid = item["system_id"]
        for depth, width, heads in ARCHITECTURES:
            arch = f"d{depth}w{width}h{heads}"
            for method in METHODS:
                predecessor = representative[(sid, method)]
                cfg = SourceConfiguration(
                    method=method,
                    depth=depth,
                    width=width,
                    heads=heads,
                    batch_size=int(predecessor["batch_size"]),
                    pad_loss_weight=1.0,
                    loophole_rate=0.9 if method == "loopholing" else 0.0,
                    optimizer_kind=predecessor["optimizer_kind"],
                    learning_rate=float(predecessor["learning_rate"]),
                    schedule=predecessor["schedule"],
                    schedule_horizon=int(predecessor["schedule_horizon"]),
                )
                config_id = f"{method}-{arch}-{sid}"
                text, attestation = transform_source(bases[method], cfg)
                rel = f"submissions/stage1/{config_id}.py"
                atomic_text(root / rel, text)
                digest = sha256(root / rel)
                if digest != attestation.get("generated_sha256"):
                    raise ValueError(f"written Stage 1 source differs: {config_id}")
                attestation.update(
                    {
                        "predecessor_stage": "stage0b",
                        "selected_system_id": sid,
                        "stage0b_selection_sha256": sha256(selection_path),
                    }
                )
                atomic_json(
                    root / f"configs/source-attestations/stage1-{config_id}.json",
                    attestation,
                )
                sources[(sid, depth, width, heads, method)] = (
                    config_id,
                    rel,
                    digest,
                    cfg,
                )
    expected_sources = len(selected) * len(ARCHITECTURES) * len(METHODS)
    if len(sources) != expected_sources or expected_sources > 48:
        raise ValueError("Stage 1 source count changed or exceeded its cap")

    rows = []
    order = 0
    for seed_index, seed in enumerate(STAGE1_SEEDS):
        systems = selected if seed_index == 0 else list(reversed(selected))
        architectures = (
            ARCHITECTURES if seed_index == 0 else tuple(reversed(ARCHITECTURES))
        )
        for item in systems:
            sid = item["system_id"]
            for arch_index, (depth, width, heads) in enumerate(architectures):
                methods = (
                    METHODS
                    if (arch_index + seed_index) % 2 == 0
                    else tuple(reversed(METHODS))
                )
                for method in methods:
                    config_id, rel, digest, cfg = sources[
                        (sid, depth, width, heads, method)
                    ]
                    rows.append(
                        task_row(
                            run_id=f"s1-{method}-d{depth}w{width}h{heads}-{sid}-seed{seed}",
                            config_id=config_id,
                            pair_id=f"s1-d{depth}w{width}h{heads}-{sid}-seed{seed}",
                            method=method,
                            seed=seed,
                            cfg=cfg,
                            source=rel,
                            source_sha=digest,
                            manifest=manifests[seed],
                            order=order,
                        )
                    )
                    order += 1
    expected_tasks = expected_sources * len(STAGE1_SEEDS)
    if (
        len(rows) != expected_tasks
        or expected_tasks > 96
        or len({row["run_id"] for row in rows}) != expected_tasks
    ):
        raise ValueError("Stage 1 task count changed or exceeded its cap")
    if 16 + 96 + expected_tasks > 324:
        raise ValueError("campaign-wide training-run cap would be exceeded")
    task_path = root / "configs/stage1-tasks.tsv"
    write_tsv(task_path, task_fields(), rows)
    graph = {
        "schema_version": 1,
        "stage": "stage1",
        "status": "materialized-not-submitted",
        "role": "selected-system-train-only-architecture-screen",
        "training_runs": expected_tasks,
        "unique_sources": expected_sources,
        "seeds": list(STAGE1_SEEDS),
        "architectures": [
            {"depth": depth, "width": width, "heads": heads}
            for depth, width, heads in ARCHITECTURES
        ],
        "selected_systems": selected,
        "selection_sha256": sha256(selection_path),
        "stage0b_summary_sha256": sha256(summary_path),
        "selection_policy_sha256": sha256(policy_path),
        "task_file_sha256": sha256(task_path),
        "source_sha256": {value[0]: value[2] for value in sources.values()},
        "data_policy": data_policy,
        "development_present": False,
        "confirmation_present": False,
        "ood_present": False,
        "automatic_submission": False,
        "campaign_training_runs_if_launched_through_stage1": 16 + 96 + expected_tasks,
        "campaign_training_run_cap": 324,
    }
    atomic_json(root / "configs/stage1-graph.json", graph)
    atomic_text(state_path, "materialized:pending-cpu-validation:not-submitted\n")
    return graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    args = parser.parse_args()
    result = materialize(
        args.run_root.resolve(), args.selection.resolve(), args.policy.resolve()
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
