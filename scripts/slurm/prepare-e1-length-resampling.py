#!/usr/bin/env python3
"""Build E1 train sets with tempered answer-length frequencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any


CONDITIONS = {
    "natural": 0.0,
    "mild": 0.25,
    "mild-cycle-aware": 0.25,
    "sqrt": 0.5,
    "balanced": 1.0,
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def target_counts(source_counts: dict[int, int], alpha: float, total: int) -> dict[int, int]:
    weights = {length: count ** (1.0 - alpha) for length, count in source_counts.items()}
    raw = {length: total * weight / sum(weights.values()) for length, weight in weights.items()}
    targets = {length: math.floor(value) for length, value in raw.items()}
    for length, _ in sorted(raw.items(), key=lambda item: (-(item[1] % 1), item[0])):
        if sum(targets.values()) == total:
            break
        targets[length] += 1
    if any(targets[length] < source_counts[length] for length in targets):
        raise ValueError(f"target would omit unique rows: {targets} vs {source_counts}")
    return targets


def repeat_balanced(rows: list[dict[str, Any]], target: int, salt: str) -> list[dict[str, Any]]:
    ranked = sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{salt}:{json.dumps(row, sort_keys=True, separators=(',', ':'))}".encode()
        ).hexdigest(),
    )
    base, extra = divmod(target, len(ranked))
    return [row for index, row in enumerate(ranked) for _ in range(base + (index < extra))]


def cyclic_rows(rows: list[dict[str, Any]]) -> set[tuple[int, int, int]]:
    by_input: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in rows:
        by_input.setdefault((int(row["modulus"]), int(row["x"])), []).append(row)
    return {
        (int(row["modulus"]), int(row["x"]), int(row["time_steps"]))
        for input_rows in by_input.values()
        for row in input_rows
        if sum(other["result"] == row["result"] for other in input_rows) > 1
    }


def repeat_without_cycle_oversampling(
    rows: list[dict[str, Any]], target: int, salt: str, cycles: set[tuple[int, int, int]]
) -> list[dict[str, Any]]:
    cycle = [
        row for row in rows
        if (int(row["modulus"]), int(row["x"]), int(row["time_steps"])) in cycles
    ]
    noncycle = [row for row in rows if row not in cycle]
    if target < len(rows) or not noncycle:
        raise ValueError("cycle-aware target must retain all unique rows and have noncycles")
    return cycle + repeat_balanced(noncycle, target - len(cycle), salt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--physical-size", default=1536, type=int)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(args.output_root)

    train_rows = load_jsonl(args.source_root / "train.jsonl")
    by_length = {
        length: [row for row in train_rows if len(row["labels"]) == length]
        for length in sorted({len(row["labels"]) for row in train_rows})
    }
    if set(by_length) != {1, 2, 3}:
        raise ValueError(f"expected E1 answer lengths 1,2,3; found {sorted(by_length)}")
    source_counts = {length: len(rows) for length, rows in by_length.items()}
    cycles = cyclic_rows(train_rows)
    source_config = json.loads((args.source_root / "dataset_config.json").read_text())

    args.output_root.mkdir(parents=True)
    audit: dict[str, Any] = {
        "source_root": str(args.source_root),
        "source_unique_rows": len(train_rows),
        "source_length_counts": source_counts,
        "physical_train_size": args.physical_size,
        "all_conditions_retain_every_unique_training_row": True,
        "conditions": {},
    }
    for condition, alpha in CONDITIONS.items():
        output = args.output_root / condition
        output.mkdir()
        for path in sorted(args.source_root.iterdir()):
            if path.name not in {"train.jsonl", "dataset_config.json"} and path.is_file():
                shutil.copy2(path, output / path.name)
        targets = target_counts(source_counts, alpha, args.physical_size)
        physical_rows = []
        for length, rows in by_length.items():
            if condition == "mild-cycle-aware":
                repeated = repeat_without_cycle_oversampling(
                    rows, targets[length], f"e1-length-{condition}-{length}", cycles
                )
            else:
                repeated = repeat_balanced(
                    rows, targets[length], f"e1-length-{condition}-{length}"
                )
            physical_rows.extend(repeated)
        if len(physical_rows) != args.physical_size:
            raise ValueError(f"wrong physical size for {condition}: {len(physical_rows)}")
        with (output / "train.jsonl").open("w", encoding="utf-8") as handle:
            for row in physical_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        condition_audit = {
            "condition": condition,
            "tempering_alpha": alpha,
            "target_length_counts": targets,
            "target_length_fractions": {
                length: count / args.physical_size for length, count in targets.items()
            },
            "cyclic_unique_rows": sum(
                (int(row["modulus"]), int(row["x"]), int(row["time_steps"])) in cycles
                for row in train_rows
            ),
            "cyclic_physical_rows": sum(
                (int(row["modulus"]), int(row["x"]), int(row["time_steps"])) in cycles
                for row in physical_rows
            ),
        }
        config = dict(source_config)
        config["split_counts"] = dict(source_config["split_counts"])
        prior_train = int(config["split_counts"]["train"])
        config["split_counts"]["train"] = args.physical_size
        config["num_examples"] = int(config["num_examples"]) - prior_train + args.physical_size
        config["diagnostic_answer_length_resampling"] = condition_audit
        (output / "dataset_config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n"
        )
        (output / "resampling.json").write_text(
            json.dumps(condition_audit, indent=2, sort_keys=True) + "\n"
        )
        audit["conditions"][condition] = condition_audit

    (args.output_root / "resampling-audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
