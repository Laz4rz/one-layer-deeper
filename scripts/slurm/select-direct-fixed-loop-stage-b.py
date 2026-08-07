#!/usr/bin/env python3
"""Select fit and held-out Stage A direct-loop candidates for refinement."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--decision", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.screen.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    selected = []
    decisions = {}
    for task_id in sorted({row["task_id"] for row in rows}):
        task_rows = [row for row in rows if row["task_id"] == task_id]
        best_fit = max(
            task_rows,
            key=lambda row: (float(row["train_accuracy"]), float(row["heldout_mean_accuracy"])),
        )
        fit_floor = max(0.01, 0.8 * float(best_fit["train_accuracy"]))
        eligible = [row for row in task_rows if float(row["train_accuracy"]) >= fit_floor]
        best_heldout = max(
            eligible,
            key=lambda row: (float(row["heldout_mean_accuracy"]), float(row["train_accuracy"])),
        )
        candidates = [best_fit]
        if best_heldout["run_id"] != best_fit["run_id"]:
            candidates.append(best_heldout)
        else:
            alternatives = [row for row in eligible if row["run_id"] != best_fit["run_id"]]
            if alternatives:
                candidates.append(
                    max(alternatives, key=lambda row: (float(row["heldout_mean_accuracy"]), float(row["train_accuracy"])))
                )
        for rank, row in enumerate(candidates, start=1):
            selected.append({"selection_rank": rank, "selection_fit_floor": fit_floor, **row})
        decisions[task_id] = {
            "best_fit_run": best_fit["run_id"],
            "fit_floor": fit_floor,
            "best_heldout_fit_qualified_run": best_heldout["run_id"],
            "selected_run_ids": [row["run_id"] for row in candidates],
        }
    fields = ["selection_rank", "selection_fit_floor", *list(rows[0])]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(selected)
    args.decision.write_text(json.dumps(decisions, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
