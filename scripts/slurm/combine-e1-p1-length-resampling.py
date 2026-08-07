#!/usr/bin/env python3
"""Pool paired p1 mild-minus-natural effects across two blocked seed waves."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any


CORE = (
    "heldout_strict_exact_accuracy",
    "test_strict_exact_accuracy",
    "ood_strict_exact_accuracy",
    "heldout_length_exact_accuracy",
    "heldout_normalized_edit_accuracy",
    "train_strict_exact_accuracy",
    "optimizer_steps",
    "training_examples_processed",
)
REUSE = (
    "test_nonreuse_strict_exact_accuracy",
    "test_reuse_strict_exact_accuracy",
    "ood_nonreuse_strict_exact_accuracy",
    "ood_reuse_strict_exact_accuracy",
    "test_correct_fraction_from_reuse_subset",
    "ood_correct_fraction_from_reuse_subset",
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def mean_sem(values: list[float]) -> dict[str, Any]:
    std = statistics.stdev(values)
    return {
        "n": len(values), "mean": statistics.fmean(values),
        "seed_std": std, "seed_sem": std / math.sqrt(len(values)), "values": values,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", action="append", required=True, type=Path)
    parser.add_argument("--training-wave", action="append", required=True, type=Path)
    parser.add_argument("--workers-per-node", action="append", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if not (len(args.wave) == len(args.training_wave) == len(args.workers_per_node) == 2):
        raise ValueError("two evaluation waves, training waves, and worker counts are required")

    output_rows: list[dict[str, Any]] = []
    submission_hashes: set[str] = set()
    seeds_seen: set[int] = set()
    for wave_index, (wave, training, workers) in enumerate(
        zip(args.wave, args.training_wave, args.workers_per_node, strict=True), start=1
    ):
        summary = read_tsv(wave / "results/summary.tsv")
        reuse = read_tsv(wave / "results/input-pair-target-reuse.tsv")
        summary_by = {(row["condition"], int(row["seed"])): row for row in summary}
        reuse_by = {(row["condition"], int(row["seed"])): row for row in reuse}
        seeds = sorted({int(row["seed"]) for row in summary})
        if seeds_seen & set(seeds):
            raise ValueError("training seeds overlap across waves")
        seeds_seen.update(seeds)
        for seed in seeds:
            mild = summary_by[("mild", seed)]
            natural = summary_by[("natural", seed)]
            mild_reuse = reuse_by[("mild", seed)]
            natural_reuse = reuse_by[("natural", seed)]
            row: dict[str, Any] = {
                "wave": wave_index,
                "workers_per_node": workers,
                "seed": seed,
            }
            for metric in CORE:
                row[metric] = float(mild[metric]) - float(natural[metric])
            for metric in REUSE:
                row[metric] = float(mild_reuse[metric]) - float(natural_reuse[metric])
            output_rows.append(row)
            for condition in ("natural", "mild"):
                run_id = f"p1-{condition}-seed{seed}-e1"
                submission_hashes.add(
                    sha256(training / "submissions" / run_id / "submission.py")
                )

    if len(output_rows) != 8 or len(submission_hashes) != 1:
        raise ValueError(
            f"expected 8 paired seeds and one submission hash; found {len(output_rows)}/{len(submission_hashes)}"
        )
    metrics = CORE + REUSE
    groups = {
        group: {
            metric: mean_sem([
                float(row[metric]) for row in output_rows
                if group == "pooled-eight-seed" or row["wave"] == int(group[-1])
            ])
            for metric in metrics
        }
        for group in ("wave-1", "wave-2", "pooled-eight-seed")
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_tsv = args.output_dir / "combined-eight-seed-treatment-effect.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(output_rows)
    payload = {
        "status": "completed",
        "treatment": "p1 mild answer-length tempering minus natural physicalization",
        "training_seeds": sorted(seeds_seen),
        "wave_companion_workloads_differ": True,
        "workers_per_node": args.workers_per_node,
        "within_wave_seed_pairing_preserved": True,
        "unique_public_train_rows": 600,
        "physical_train_rows": 1536,
        "submission_sha256": next(iter(submission_hashes)),
        "groups": groups,
        "rows_tsv": str(output_tsv),
    }
    output_json = args.output_dir / "combined-eight-seed-treatment-effect.json"
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
