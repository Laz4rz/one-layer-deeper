#!/usr/bin/env python3
"""Select the six invalid E1 batch-1024 cells for replacement-sampling repair."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-grid", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.source_grid.open(encoding="utf-8", newline="") as handle:
        rows = [
            {**row, "train_sampling": "with_replacement"}
            for row in csv.DictReader(handle, delimiter="\t")
            if row["task_id"] == "e1" and int(row["batch_size"]) == 1024
        ]
    if len(rows) != 6:
        raise ValueError(f"expected six E1 batch-1024 repair cells, got {len(rows)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"runs={len(rows)} sampling=with_replacement batch_size=1024")


if __name__ == "__main__":
    main()
