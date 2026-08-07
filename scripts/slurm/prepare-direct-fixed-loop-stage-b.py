#!/usr/bin/env python3
"""Expand selected Stage A direct-loop bases into the Stage B refinement grid."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


BATCH_SIZES = (128, 512, 1024)
SCHEDULES = (
    ("constant", 0.0, 1.0),
    ("cosine_w000", 0.0, 0.1),
    ("cosine_w005", 0.05, 0.1),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bases", required=True, type=Path)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--tasks", required=True, type=Path)
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    bases = read_tsv(args.bases)
    if not bases:
        raise ValueError("Stage B requires at least one selected base")

    task_budget = {task: 60 if task.startswith("e") else 600 for task in {row["task_id"] for row in bases}}
    task_rows = [
        {
            "task_id": task,
            "manifest": f"benchmark/manifests/h100_{'easy' if task.startswith('e') else 'medium'}_{task}.json",
            "time_seconds": task_budget[task],
        }
        for task in sorted(task_budget)
    ]

    rows = []
    seen_bases: set[tuple[str, str]] = set()
    for base in bases:
        base_key = (base["task_id"], base["run_id"])
        if base_key in seen_bases:
            continue
        seen_bases.add(base_key)
        for batch_size in BATCH_SIZES:
            for schedule_label, warmup_fraction, lr_min_factor in SCHEDULES:
                schedule = "constant" if schedule_label == "constant" else "cosine"
                rows.append(
                    {
                        "run_id": f"b_{base['task_id']}_{base['run_id'].removeprefix('a_' + base['task_id'] + '_')}_bs{batch_size}_{schedule_label}",
                        "task_id": base["task_id"],
                        "base_run_id": base["run_id"],
                        "profile": base["profile"],
                        "width": base["width"],
                        "physical_blocks": base["physical_blocks"],
                        "recurrence": base["train_recurrence"],
                        "heads": base["heads"],
                        "batch_size": batch_size,
                        "learning_rate": base["learning_rate"],
                        "schedule": schedule,
                        "warmup_fraction": warmup_fraction,
                        "lr_min_factor": lr_min_factor,
                        "time_seconds": task_budget[base["task_id"]],
                    }
                )

    write_tsv(args.tasks, ["task_id", "manifest", "time_seconds"], task_rows)
    write_tsv(args.grid, list(rows[0]), rows)
    print(f"bases={len(seen_bases)} runs={len(rows)} tasks={len(task_rows)}")


if __name__ == "__main__":
    main()
