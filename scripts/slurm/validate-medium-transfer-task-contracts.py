#!/usr/bin/env python3
"""Validate medium-task canvas and reuse contracts before submission."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", required=True, type=Path)
    parser.add_argument("--data-workdir", required=True, type=Path)
    parser.add_argument("--task-config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    with args.task_config.open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    if [row["task"] for row in tasks] != ["m2", "m3", "m4", "m5"]:
        raise ValueError("expected exactly M2--M5 in task order")

    audited: list[dict[str, Any]] = []
    for task in tasks:
        manifest_path = args.repo_dir / task["manifest"]
        manifest = json.loads(manifest_path.read_text())
        if int(manifest["runtime"]["total_training_time_seconds"]) != 600:
            raise ValueError(f"{task['task']} is not a 600-second medium manifest")
        dataset_root = args.data_workdir / manifest["data"]["data_root"]
        canvas_length = int(task["canvas_length"])
        train_rows = load_jsonl(dataset_root / "train.jsonl")
        train_by_input: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)
        max_digits = 0
        for row in train_rows:
            target = tuple(int(token) for token in row["labels"])
            max_digits = max(max_digits, len(target))
            train_by_input[(int(row["modulus"]), int(row["x"]))].add(target)

        splits: dict[str, Any] = {}
        for split in ("train", "test", "ood"):
            rows = train_rows if split == "train" else load_jsonl(dataset_root / f"{split}.jsonl")
            modes: Counter[tuple[int, ...]] = Counter()
            same_input = 0
            reuse = 0
            for row in rows:
                target = tuple(int(token) for token in row["labels"])
                key = (int(row["modulus"]), int(row["x"]))
                max_digits = max(max_digits, len(target))
                modes[target] += 1
                if split != "train":
                    same_input += int(key in train_by_input)
                    reuse += int(target in train_by_input.get(key, set()))
            mode_count = max(modes.values())
            splits[split] = {
                "example_count": len(rows),
                "same_input_count": same_input,
                "same_input_target_reuse_count": reuse,
                "constant_answer_count": mode_count,
                "constant_answer_accuracy": mode_count / len(rows),
            }
        if max_digits + 1 != canvas_length:
            raise ValueError(
                f"{task['task']} requires canvas {max_digits + 1}, configured {canvas_length}"
            )
        audited.append(
            {
                "task": task["task"],
                "manifest": str(manifest_path),
                "manifest_name": manifest["name"],
                "dataset_root": str(dataset_root),
                "training_budget_seconds": 600,
                "max_answer_digits": max_digits,
                "canvas_length": canvas_length,
                "unique_train_inputs": len(train_by_input),
                "splits": splits,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"status": "validated", "tasks": audited}, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
