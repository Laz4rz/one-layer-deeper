#!/usr/bin/env python3
"""Select one fit-qualified direct-loop finalist per task from Stage A and B."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--decision", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for screen in args.screen:
        with screen.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                rows.append({"source_screen": str(screen), **row})
    if not rows:
        raise ValueError("no checkpoint-screen rows supplied")

    selected = []
    decisions = {}
    for task_id in sorted({row["task_id"] for row in rows}):
        task_rows = [row for row in rows if row["task_id"] == task_id]
        best_fit = max(
            task_rows,
            key=lambda row: (float(row["train_accuracy"]), float(row["heldout_mean_accuracy"])),
        )
        desired_floor = max(0.01, 0.8 * float(best_fit["train_accuracy"]))
        eligible = [row for row in task_rows if float(row["train_accuracy"]) >= desired_floor]
        if eligible:
            finalist = max(
                eligible,
                key=lambda row: (float(row["heldout_mean_accuracy"]), float(row["train_accuracy"])),
            )
            status = "fit-qualified"
        else:
            finalist = best_fit
            status = "max-fit-below-1pct-floor"
        selected.append(
            {
                "selection_status": status,
                "selection_fit_floor": desired_floor,
                **finalist,
            }
        )
        decisions[task_id] = {
            "selection_status": status,
            "maximum_train_accuracy": float(best_fit["train_accuracy"]),
            "desired_fit_floor": desired_floor,
            "best_fit_run": best_fit["run_id"],
            "selected_run": finalist["run_id"],
            "selected_checkpoint": finalist["checkpoint_label"],
            "selected_train_accuracy": float(finalist["train_accuracy"]),
            "selected_test_accuracy": float(finalist["test_accuracy"]),
            "selected_ood_accuracy": float(finalist["ood_accuracy"]),
            "selected_heldout_mean_accuracy": float(finalist["heldout_mean_accuracy"]),
            "source_screen": finalist["source_screen"],
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(selected)
    args.decision.write_text(json.dumps(decisions, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
