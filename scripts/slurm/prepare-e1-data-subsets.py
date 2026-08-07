#!/usr/bin/env python3
"""Create nested E1 supports, balanced-repeated to a fixed physical row count."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any


T_TOKEN_ID = 4
DIGIT_OFFSET = 7
NUM_DIGITS = 10


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--sizes", required=True, nargs="+", type=int)
    parser.add_argument("--physical-train-size", required=True, type=int)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected object in {path}")
    return payload


def _time_steps(prompt: list[int]) -> int:
    positions = [index for index, token in enumerate(prompt) if token == T_TOKEN_ID]
    if len(positions) != 1:
        raise ValueError(f"expected one T token, found {len(positions)}")
    digits = prompt[positions[0] + 1 :]
    if not digits or any(
        token < DIGIT_OFFSET or token >= DIGIT_OFFSET + NUM_DIGITS
        for token in digits
    ):
        raise ValueError(f"invalid time-step digits: {digits}")
    value = 0
    for token in digits:
        value = 10 * value + token - DIGIT_OFFSET
    return value


def _prompt_hash(record: dict[str, Any]) -> str:
    serialized = json.dumps(
        record["input_ids"], separators=(",", ":"), ensure_ascii=True
    ).encode()
    return hashlib.sha256(serialized).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = _parse_args()
    sizes = sorted(set(args.sizes))
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError("--sizes must be positive")
    if args.output_root.exists():
        raise FileExistsError(f"output root already exists: {args.output_root}")

    train_path = args.source_root / "train.jsonl"
    config_path = args.source_root / "dataset_config.json"
    if not train_path.is_file() or not config_path.is_file():
        raise FileNotFoundError("source root is missing train.jsonl or dataset_config.json")

    records: list[dict[str, Any]] = []
    with train_path.open(encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            record["_source_index"] = source_index
            records.append(record)
    groups: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(_time_steps(record["input_ids"]), []).append(record)
    for group in groups.values():
        group.sort(key=lambda record: (_prompt_hash(record), record["_source_index"]))

    group_count = len(groups)
    if group_count == 0:
        raise ValueError("training split is empty")
    if any(size % group_count for size in sizes):
        raise ValueError(f"sizes must be divisible by {group_count} time-step groups")
    if max(sizes) > len(records):
        raise ValueError("requested subset exceeds source training split")
    if args.physical_train_size <= 0 or any(
        args.physical_train_size % size for size in sizes
    ):
        raise ValueError("physical train size must be positive and divisible by every support size")

    source_config = _load_json(config_path)
    args.output_root.mkdir(parents=True)
    for size in sizes:
        per_group = size // group_count
        selected = [
            record
            for time_step in sorted(groups)
            for record in groups[time_step][:per_group]
        ]
        if len(selected) != size:
            raise AssertionError("subset construction produced the wrong size")
        selected.sort(key=lambda record: int(record["_source_index"]))
        repeat_factor = args.physical_train_size // size
        physical_records = [
            record for record in selected for _ in range(repeat_factor)
        ]

        subset_root = args.output_root / f"train-{size}"
        subset_root.mkdir()
        for source_path in sorted(args.source_root.glob("*.jsonl")):
            if source_path.name != "train.jsonl":
                shutil.copy2(source_path, subset_root / source_path.name)

        with (subset_root / "train.jsonl").open("w", encoding="utf-8") as handle:
            for record in physical_records:
                output_record = {
                    key: value for key, value in record.items() if key != "_source_index"
                }
                handle.write(json.dumps(output_record, sort_keys=True))
                handle.write("\n")

        config = json.loads(json.dumps(source_config))
        prior_train_count = int(config["split_counts"]["train"])
        config["split_counts"]["train"] = args.physical_train_size
        config["num_examples"] = (
            int(config["num_examples"])
            - prior_train_count
            + args.physical_train_size
        )
        with (subset_root / "dataset_config.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
            handle.write("\n")

        selection = {
            "selection_basis": (
                "nested SHA-256 ordering of input_ids within each time-step group; "
                "labels are not used for selection"
            ),
            "source_root": str(args.source_root.resolve()),
            "source_train_sha256": _file_sha256(train_path),
            "unique_train_size": size,
            "physical_train_size": args.physical_train_size,
            "repeat_factor": repeat_factor,
            "time_step_counts": {
                str(time_step): per_group for time_step in sorted(groups)
            },
            "selected": [
                {
                    "source_index": int(record["_source_index"]),
                    "prompt_sha256": _prompt_hash(record),
                    "time_steps": _time_steps(record["input_ids"]),
                }
                for record in selected
            ],
        }
        with (subset_root / "selection.json").open("w", encoding="utf-8") as handle:
            json.dump(selection, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(
            f"Prepared {subset_root} with {size} unique examples, "
            f"repeated {repeat_factor}x to {args.physical_train_size} rows"
        )


if __name__ == "__main__":
    main()
