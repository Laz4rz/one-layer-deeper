#!/usr/bin/env python3
"""Combine the valid Stage B screen with the six E1 replacement-sampling repairs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader.fieldnames or []), list(reader)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-screen", required=True, type=Path)
    parser.add_argument("--repair-screen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    args = parser.parse_args()

    main_fields, main_rows = read_tsv(args.main_screen)
    repair_fields, repair_rows = read_tsv(args.repair_screen)
    if main_fields != repair_fields:
        raise ValueError("main and repair checkpoint screens have different schemas")
    if len(main_rows) != 696:
        raise ValueError(f"expected 696 valid main rows (174 runs x 4), got {len(main_rows)}")
    if len(repair_rows) != 24:
        raise ValueError(f"expected 24 repair rows (6 runs x 4), got {len(repair_rows)}")
    main_ids = {row["run_id"] for row in main_rows}
    repair_ids = {row["run_id"] for row in repair_rows}
    if len(main_ids) != 174 or len(repair_ids) != 6 or main_ids & repair_ids:
        raise ValueError("unexpected run-ID cardinality or overlap")
    combined = sorted(main_rows + repair_rows, key=lambda row: (row["task_id"], row["run_id"], float(row["checkpoint_fraction"])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=main_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(combined)
    report = {
        "main_screen": str(args.main_screen),
        "repair_screen": str(args.repair_screen),
        "output": str(args.output),
        "main_runs": len(main_ids),
        "repair_runs": len(repair_ids),
        "combined_runs": len(main_ids | repair_ids),
        "combined_rows": len(combined),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.summary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
