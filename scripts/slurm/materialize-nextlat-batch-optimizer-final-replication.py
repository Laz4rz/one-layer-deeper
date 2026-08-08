#!/usr/bin/env python3
"""Conditionally materialize, but never launch, the prespecified six-seed replication."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

SEEDS = (929, 937, 941, 947, 953, 967)
VARIANTS = ("nextlat-full", "nextlat-zero")
SOURCE_HASHES = {
    "nextlat-full": "d40f14807b35d823c88a882f83969830aaac3befad8ab345eca117e43040cd13",
    "nextlat-zero": "b9cd88d66af2c3ff566788ec6b4d198ab819d4adf95747ad98b114b158b55753",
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


def atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def dump(path: Path, payload: object) -> None:
    atomic(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmation-root", required=True)
    args = parser.parse_args()
    root = Path(args.confirmation_root).resolve()
    final = root / "final-replication"
    if final.exists():
        raise FileExistsError(f"final replication already exists: {final}")

    spec_path = root / "configs/prespecification.json"
    graph_path = root / "configs/batch-optimizer-confirmation-graph.json"
    analysis_path = root / "analysis/batch-optimizer-confirmation.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    if not (
        tuple(spec.get("final_replication", {}).get("seeds", ())) == SEEDS
        and spec["final_replication"].get("task_count") == 12
        and spec["final_replication"].get("pair_count") == 6
        and spec["final_replication"].get("materialize_only_if_confirmation_passes")
        is True
        and spec["final_replication"].get("launch") is False
        and spec["final_replication"].get("hosted") is False
        and graph.get("final_replication_prespecification") == spec["final_replication"]
        and graph.get("final_replication_materialized") is False
        and graph.get("final_replication_launched") is False
        and analysis.get("status") == "completed"
        and analysis.get("confirmation_status") == "passed"
        and analysis.get("passed") is True
        and analysis.get("final_replication_eligible") is True
        and analysis.get("failed_gates") == []
        and all(analysis.get("gate_results", {}).values())
        and analysis.get("task_coverage") == "8/8"
        and analysis.get("pair_coverage") == "4/4"
        and analysis.get("development_examples_accessed") == 0
        and analysis.get("ood_examples_accessed") == 0
    ):
        raise ValueError(
            "confirmation did not authorize final replication materialization"
        )

    source_data = root / "data/confirmation-id"
    if sorted(path.name for path in source_data.iterdir()) != [
        "dataset_config.json",
        "test.jsonl",
        "train.jsonl",
    ]:
        raise ValueError("confirmation data projection changed")
    data = final / "data/confirmation-id"
    data.mkdir(parents=True)
    for name in ("dataset_config.json", "test.jsonl", "train.jsonl"):
        shutil.copyfile(source_data / name, data / name)
    if (
        sha256(data / "test.jsonl")
        != "89649df26784a6573e3992707d7eab1f9f1f2ec249e6f6ece19681fe34fba609"
        or sha256(data / "train.jsonl")
        != "d64fae6d2077b40db4dd962624dfa9575a072e8fa4950470aeeff081b0cd3146"
        or sum(1 for _ in (data / "test.jsonl").open()) != 50
        or sum(1 for _ in (data / "train.jsonl").open()) != 600
    ):
        raise ValueError("final replication data hashes/coverage changed")

    source_paths: dict[str, str] = {}
    for variant, expected_hash in SOURCE_HASHES.items():
        short = "full" if variant.endswith("full") else "zero"
        source = root / f"submissions/confirmation/u-b128-lr06-{short}.py"
        destination = final / f"submissions/u-b128-lr06-{short}.py"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if sha256(source) != expected_hash:
            raise ValueError(f"confirmation {variant} source hash changed")
        shutil.copyfile(source, destination)
        if sha256(destination) != expected_hash:
            raise ValueError(f"final {variant} source copy changed")
        source_paths[variant] = str(destination.relative_to(final))

    base_manifest_path = root / "inputs/h100_easy_e1.pinned-official.json"
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    if not (
        float(base_manifest["runtime"]["total_training_time_seconds"]) == 60.0
        and base_manifest["runtime"]["device"] == "cuda:0"
    ):
        raise ValueError("official final replication manifest contract changed")
    manifest_paths: dict[int, str] = {}
    for seed in SEEDS:
        manifest = json.loads(json.dumps(base_manifest))
        manifest["name"] = f"nextlat-batch-optimizer-final-replication-seed{seed}"
        manifest["data"]["data_root"] = str(data)
        manifest["runtime"]["seeds"] = [seed]
        path = final / f"manifests/h100_easy_e1-final-replication-seed{seed}.json"
        dump(path, manifest)
        manifest_paths[seed] = str(path.relative_to(final))

    rows: list[dict[str, str]] = []
    for index, seed in enumerate(SEEDS):
        variants = VARIANTS if index % 2 == 0 else tuple(reversed(VARIANTS))
        for variant in variants:
            short = "full" if variant.endswith("full") else "zero"
            rows.append(
                {
                    "run_id": f"bofr-u-b128-lr06-{short}-seed{seed}",
                    "cell_id": "U-b128-lr06",
                    "source_id": f"U-b128-lr06-{short}",
                    "config_id": "U-b128-lr06",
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
    if (
        len(rows) != 12
        or len({row["run_id"] for row in rows}) != 12
        or Counter((int(row["seed"]), row["variant"]) for row in rows)
        != Counter((seed, variant) for seed in SEEDS for variant in VARIANTS)
    ):
        raise ValueError("six-seed final task coverage changed")
    task_path = final / "configs/final-replication-tasks.tsv"
    task_path.parent.mkdir(parents=True, exist_ok=True)
    with task_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    final_spec = {
        "schema_version": 1,
        "campaign_id": "nextlat-batch-optimizer-p1-final-replication-20260808",
        "source_confirmation_root": str(root),
        "source_confirmation_spec_sha256": sha256(spec_path),
        "source_confirmation_graph_sha256": sha256(graph_path),
        "source_confirmation_analysis_sha256": sha256(analysis_path),
        "materialization_authorized_by_confirmation_pass": True,
        "cell_id": "U-b128-lr06",
        "family": "native_muon",
        "optimizer_kind": "native_muon",
        "batch_size": 128,
        "learning_rate": 0.0006,
        "kl_weight": 0.1,
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "pair_count": 6,
        "task_count": 12,
        "evaluation_partition": "frozen 50-example confirmation ID only",
        "development_access": False,
        "ood_access": False,
        "launch": False,
        "hosted": False,
    }
    final_spec_path = final / "configs/prespecification.json"
    dump(final_spec_path, final_spec)
    final_graph = {
        **final_spec,
        "status": "materialized-not-launched",
        "task_file_sha256": sha256(task_path),
        "prespecification_sha256": sha256(final_spec_path),
        "data_sha256": {
            name: sha256(data / name)
            for name in ("dataset_config.json", "test.jsonl", "train.jsonl")
        },
        "source_sha256": SOURCE_HASHES,
        "manifest_sha256": {
            str(seed): sha256(final / manifest_paths[seed]) for seed in SEEDS
        },
        "execution_tooling_materialized": False,
        "slurm_job_created": False,
        "slurm_job_launched": False,
        "hosted_submission_created": False,
    }
    graph_output = final / "configs/final-replication-graph.json"
    dump(graph_output, final_graph)
    atomic(final / "status/execution-state.txt", "materialized:not-launched\n")
    atomic(final / "status/slurm-job-id.txt", "not-submitted\n")
    atomic(final / "status/hosted.execution-state.txt", "not-created:not-launched\n")

    immutable = final / "env/immutable-sha256.txt"
    immutable.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(
        path
        for directory in (
            final / "configs",
            final / "data",
            final / "manifests",
            final / "submissions",
        )
        for path in directory.rglob("*")
        if path.is_file()
    )
    atomic(
        immutable,
        "".join(f"{sha256(path)}  {path}\n" for path in files),
    )
    verification = []
    for path in files:
        expected = next(
            line.split()[0]
            for line in immutable.read_text().splitlines()
            if line.endswith(f"  {path}")
        )
        verification.append(f"{path}: {'OK' if sha256(path) == expected else 'FAILED'}")
    if any(line.endswith("FAILED") for line in verification):
        raise ValueError("final replication immutable verification failed")
    atomic(final / "status/immutable-verify.txt", "\n".join(verification) + "\n")
    dump(
        final / "status/materialization.json",
        {
            "schema_version": 1,
            "status": "materialized-not-launched",
            "pair_count": 6,
            "task_count": 12,
            "seeds": list(SEEDS),
            "confirmation_analysis_sha256": sha256(analysis_path),
            "graph_sha256": sha256(graph_output),
            "tasks_sha256": sha256(task_path),
            "immutable_manifest_sha256": sha256(immutable),
            "immutable_file_count": len(files),
            "immutable_verification": "passed",
            "development_access": False,
            "ood_access": False,
            "slurm_job_created": False,
            "slurm_job_launched": False,
            "hosted_submission_created": False,
        },
    )
    print(json.dumps(final_graph, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
