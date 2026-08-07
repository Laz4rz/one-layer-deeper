#!/usr/bin/env python3
"""Expand one selected finalist per task into the three-seed Stage C grid."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


SEEDS = (17, 31, 53)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalists", required=True, type=Path)
    parser.add_argument("--grid", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.finalists.open(encoding="utf-8", newline="") as handle:
        finalists = list(csv.DictReader(handle, delimiter="\t"))
    if len(finalists) != 10:
        raise ValueError(f"expected 10 task finalists, got {len(finalists)}")

    by_task = {row["task_id"]: row for row in finalists}
    rows = []
    for seed in SEEDS:
        for task_id in sorted(by_task):
            base = by_task[task_id]
            rows.append(
                {
                    "run_id": f"c_{task_id}_{base['run_id']}_seed{seed}",
                    "task_id": task_id,
                    "base_run_id": base["run_id"],
                    "profile": base["profile"],
                    "width": base["width"],
                    "physical_blocks": base["physical_blocks"],
                    "recurrence": base["train_recurrence"],
                    "heads": base["heads"],
                    "batch_size": base["batch_size"],
                    "learning_rate": base["learning_rate"],
                    "schedule": base["schedule"],
                    "warmup_fraction": base["warmup_fraction"],
                    "lr_min_factor": base["lr_min_factor"],
                    "time_seconds": 60 if task_id.startswith("e") else 600,
                    "seed": seed,
                }
            )
    args.grid.parent.mkdir(parents=True, exist_ok=True)
    with args.grid.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"runs={len(rows)} seeds={len(SEEDS)} tasks={len(finalists)}")


if __name__ == "__main__":
    main()
