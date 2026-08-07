#!/usr/bin/env python3
"""Build E1 train sets augmented with nested, label-free E2-train supports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1-root", required=True, type=Path)
    parser.add_argument("--e2-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--added-sizes", required=True, nargs="+", type=int)
    parser.add_argument(
        "--physical-train-size",
        type=int,
        help="Repeat each combined support to this fixed physical row count",
    )
    return parser.parse_args()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _prompt_hash(record: dict[str, Any]) -> str:
    encoded = json.dumps(
        record["input_ids"], separators=(",", ":"), ensure_ascii=True
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected object in {path}")
    return payload


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            record["_source_index"] = source_index
            records.append(record)
    return records


def main() -> None:
    args = _parse_args()
    sizes = sorted(set(args.added_sizes))
    if not sizes or any(size < 0 for size in sizes):
        raise ValueError("--added-sizes must be non-negative")
    if args.output_root.exists():
        raise FileExistsError(f"output root already exists: {args.output_root}")

    e1_train_path = args.e1_root / "train.jsonl"
    e2_train_path = args.e2_root / "train.jsonl"
    e1_config_path = args.e1_root / "dataset_config.json"
    for required in (e1_train_path, e2_train_path, e1_config_path):
        if not required.is_file():
            raise FileNotFoundError(f"missing source artifact: {required}")

    e1_train = _load_jsonl(e1_train_path)
    e2_train = _load_jsonl(e2_train_path)
    e1_eval_hashes: set[str] = set()
    for split_path in args.e1_root.glob("*.jsonl"):
        if split_path.name == "train.jsonl":
            continue
        e1_eval_hashes.update(_prompt_hash(record) for record in _load_jsonl(split_path))
    excluded_e2 = [
        record for record in e2_train if _prompt_hash(record) in e1_eval_hashes
    ]
    clean_e2_train = [
        record for record in e2_train if _prompt_hash(record) not in e1_eval_hashes
    ]
    groups: dict[int, list[dict[str, Any]]] = {}
    for record in clean_e2_train:
        groups.setdefault(int(record["time_steps"]), []).append(record)
    for group in groups.values():
        group.sort(key=lambda record: (_prompt_hash(record), record["_source_index"]))

    group_count = len(groups)
    if group_count == 0:
        raise ValueError("E2 training split is empty")
    if any(size % group_count for size in sizes):
        raise ValueError(f"added sizes must be divisible by {group_count} E2 time groups")
    if max(sizes) > len(clean_e2_train):
        raise ValueError("requested E2 support exceeds its training split")
    if args.physical_train_size is not None and args.physical_train_size <= 0:
        raise ValueError("--physical-train-size must be positive")

    source_config = _load_json(e1_config_path)
    base_train_size = len(e1_train)
    args.output_root.mkdir(parents=True)
    for added_size in sizes:
        per_group = added_size // group_count
        selected = [
            record
            for time_step in sorted(groups)
            for record in groups[time_step][:per_group]
        ]
        selected.sort(key=lambda record: int(record["_source_index"]))
        selected_hashes = {_prompt_hash(record) for record in selected}
        overlap = selected_hashes & e1_eval_hashes
        if overlap:
            raise ValueError(f"E2 additions overlap {len(overlap)} E1 evaluation prompts")

        output_dir = args.output_root / f"e2-add-{added_size}"
        output_dir.mkdir()
        for source_path in sorted(args.e1_root.glob("*.jsonl")):
            if source_path.name != "train.jsonl":
                shutil.copy2(source_path, output_dir / source_path.name)

        total_unique_train_size = base_train_size + added_size
        physical_train_size = args.physical_train_size or total_unique_train_size
        if physical_train_size % total_unique_train_size:
            raise ValueError(
                f"physical train size {physical_train_size} is not divisible by "
                f"combined support {total_unique_train_size}"
            )
        repeat_factor = physical_train_size // total_unique_train_size
        output_records = [
            {key: value for key, value in record.items() if key != "_source_index"}
            for record in e1_train
        ]
        for record in selected:
            output_record = {
                key: value for key, value in record.items() if key != "_source_index"
            }
            output_record["instance_id"] = f"cross_e2_{output_record['instance_id']}"
            output_records.append(output_record)
        with (output_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
            for _ in range(repeat_factor):
                for output_record in output_records:
                    handle.write(json.dumps(output_record, sort_keys=True))
                    handle.write("\n")

        config = json.loads(json.dumps(source_config))
        prior_train_count = int(config["split_counts"]["train"])
        config["split_counts"]["train"] = physical_train_size
        config["num_examples"] = (
            int(config["num_examples"]) - prior_train_count + physical_train_size
        )
        config["diagnostic_cross_task_augmentation"] = {
            "base_task": "e1",
            "source_task": "e2",
            "base_train_size": base_train_size,
            "added_train_size": added_size,
            "total_unique_train_size": total_unique_train_size,
            "physical_train_size": physical_train_size,
            "repeat_factor": repeat_factor,
            "competition_compatible": False,
        }
        with (output_dir / "dataset_config.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
            handle.write("\n")

        selection = {
            "selection_basis": (
                "nested SHA-256 ordering of E2 train input_ids within each "
                "time-step group; labels are not used for selection"
            ),
            "competition_compatible": False,
            "base_e1_train_size": base_train_size,
            "e2_added_train_size": added_size,
            "total_train_size": total_unique_train_size,
            "total_unique_train_size": total_unique_train_size,
            "physical_train_size": physical_train_size,
            "repeat_factor": repeat_factor,
            "e1_train_sha256": _file_sha256(e1_train_path),
            "e2_train_sha256": _file_sha256(e2_train_path),
            "e2_train_prompts_excluded_for_e1_evaluation_overlap": len(excluded_e2),
            "e1_evaluation_prompt_overlap": 0,
            "e2_time_step_counts": {
                str(time_step): per_group for time_step in sorted(groups)
            },
            "selected_e2": [
                {
                    "source_index": int(record["_source_index"]),
                    "prompt_sha256": _prompt_hash(record),
                    "time_steps": int(record["time_steps"]),
                }
                for record in selected
            ],
        }
        with (output_dir / "selection.json").open("w", encoding="utf-8") as handle:
            json.dump(selection, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(
            f"Prepared {output_dir} with {base_train_size} E1 + "
            f"{added_size} E2 unique prompts, repeated {repeat_factor}x to "
            f"{physical_train_size} rows"
        )


if __name__ == "__main__":
    main()
