#!/usr/bin/env python3
"""Generate the confirmed all-task direct fixed-loop architecture/LR screen."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


TASKS = (
    ("e1", "benchmark/manifests/h100_easy_e1.json", 60),
    ("e2", "benchmark/manifests/h100_easy_e2.json", 60),
    ("e3", "benchmark/manifests/h100_easy_e3.json", 60),
    ("e4", "benchmark/manifests/h100_easy_e4.json", 60),
    ("e5", "benchmark/manifests/h100_easy_e5.json", 60),
    ("m1", "benchmark/manifests/h100_medium_m1.json", 600),
    ("m2", "benchmark/manifests/h100_medium_m2.json", 600),
    ("m3", "benchmark/manifests/h100_medium_m3.json", 600),
    ("m4", "benchmark/manifests/h100_medium_m4.json", 600),
    ("m5", "benchmark/manifests/h100_medium_m5.json", 600),
)

# B is physical block count; R is the number of tied applications per forward.
PROFILES = (
    ("s128_b1_r1", 128, 1, 1, 2),
    ("s128_b1_r4", 128, 1, 4, 2),
    ("m256_b2_r1_h4", 256, 2, 1, 4),
    ("m256_b2_r2_h4", 256, 2, 2, 4),
    ("m256_b2_r4_h4", 256, 2, 4, 4),
    ("m256_b2_r4_h8", 256, 2, 4, 8),
    ("m256_b2_r8_h4", 256, 2, 8, 4),
    ("l512_b4_r1", 512, 4, 1, 8),
    ("l512_b4_r2", 512, 4, 2, 8),
    ("l512_b4_r4", 512, 4, 4, 8),
)
LEARNING_RATES = (1e-4, 3e-4, 1e-3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--tasks", required=True, type=Path)
    return parser.parse_args()


def lr_label(value: float) -> str:
    return f"{value:.0e}".replace("-", "m")


def write_tsv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    task_rows = [
        {"task_id": task, "manifest": manifest, "time_seconds": budget}
        for task, manifest, budget in TASKS
    ]
    rows = []
    for task, manifest, budget in TASKS:
        for profile, width, blocks, recurrence, heads in PROFILES:
            for learning_rate in LEARNING_RATES:
                rows.append(
                    {
                        "run_id": f"a_{task}_{profile}_lr{lr_label(learning_rate)}",
                        "task_id": task,
                        "manifest": manifest,
                        "time_seconds": budget,
                        "profile": profile,
                        "width": width,
                        "physical_blocks": blocks,
                        "recurrence": recurrence,
                        "heads": heads,
                        "batch_size": 512,
                        "learning_rate": learning_rate,
                        "schedule": "cosine",
                        "warmup_fraction": 0.02,
                        "lr_min_factor": 0.1,
                    }
                )
    if len(rows) != 300:
        raise AssertionError(f"expected 300 cells, got {len(rows)}")
    write_tsv(args.tasks, ["task_id", "manifest", "time_seconds"], task_rows)
    write_tsv(args.grid, list(rows[0]), rows)


if __name__ == "__main__":
    main()
