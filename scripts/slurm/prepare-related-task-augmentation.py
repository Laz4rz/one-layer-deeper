#!/usr/bin/env python3
"""Build label-free related-task train augmentations with eval-overlap filtering."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--added-sizes", required=True, nargs="+", type=int)
    parser.add_argument("--base-task", required=True)
    parser.add_argument("--source-task", required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def prompt_hash(record: dict[str, Any]) -> str:
    encoded = json.dumps(
        record["input_ids"], separators=(",", ":"), ensure_ascii=True
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    sizes = sorted(set(args.added_sizes))
    if not sizes or any(size < 0 for size in sizes):
        raise ValueError("--added-sizes must be non-negative")
    if args.output_root.exists():
        raise FileExistsError(f"output root already exists: {args.output_root}")
    base_train_path = args.base_root / "train.jsonl"
    source_train_path = args.source_root / "train.jsonl"
    base_config_path = args.base_root / "dataset_config.json"
    for required in (base_train_path, source_train_path, base_config_path):
        if not required.is_file():
            raise FileNotFoundError(f"missing source artifact: {required}")

    base_train = load_jsonl(base_train_path)
    source_train = load_jsonl(source_train_path)
    base_eval_hashes = {
        prompt_hash(record)
        for split_path in args.base_root.glob("*.jsonl")
        if split_path.name != "train.jsonl"
        for record in load_jsonl(split_path)
    }
    excluded = [
        record for record in source_train if prompt_hash(record) in base_eval_hashes
    ]
    clean_source = [
        (index, record)
        for index, record in enumerate(source_train)
        if prompt_hash(record) not in base_eval_hashes
    ]
    groups: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for index, record in clean_source:
        groups.setdefault(int(record["time_steps"]), []).append((index, record))
    for group in groups.values():
        group.sort(key=lambda item: (prompt_hash(item[1]), item[0]))
    if not groups:
        raise ValueError("clean source training split is empty")
    if any(size % len(groups) for size in sizes):
        raise ValueError("added sizes must be divisible by source time-step groups")
    if max(sizes) > len(clean_source):
        raise ValueError("requested support exceeds clean source training data")

    source_config = json.loads(base_config_path.read_text())
    args.output_root.mkdir(parents=True)
    for added_size in sizes:
        per_group = added_size // len(groups)
        selected = [
            item
            for time_step in sorted(groups)
            for item in groups[time_step][:per_group]
        ]
        selected.sort(key=lambda item: item[0])
        if {prompt_hash(record) for _, record in selected} & base_eval_hashes:
            raise ValueError("selected source prompts overlap base evaluation prompts")
        output_dir = args.output_root / f"{args.source_task}-add-{added_size}"
        output_dir.mkdir()
        for source_path in sorted(args.base_root.glob("*.jsonl")):
            if source_path.name != "train.jsonl":
                shutil.copy2(source_path, output_dir / source_path.name)
        with (output_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
            for record in base_train:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            for _, record in selected:
                output_record = dict(record)
                output_record["instance_id"] = (
                    f"cross_{args.source_task}_{output_record['instance_id']}"
                )
                handle.write(json.dumps(output_record, sort_keys=True) + "\n")

        total_train_size = len(base_train) + added_size
        config = json.loads(json.dumps(source_config))
        prior_train_count = int(config["split_counts"]["train"])
        config["split_counts"]["train"] = total_train_size
        config["num_examples"] = (
            int(config["num_examples"]) - prior_train_count + total_train_size
        )
        config["diagnostic_related_task_augmentation"] = {
            "base_task": args.base_task,
            "source_task": args.source_task,
            "base_train_size": len(base_train),
            "added_train_size": added_size,
            "total_train_size": total_train_size,
            "competition_compatible": False,
        }
        (output_dir / "dataset_config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n"
        )
        selection = {
            "selection_basis": (
                "nested SHA-256 ordering of source train input_ids within each "
                "time-step group; labels are not used for selection"
            ),
            "competition_compatible": False,
            "base_task": args.base_task,
            "source_task": args.source_task,
            "base_train_size": len(base_train),
            "source_added_train_size": added_size,
            "total_train_size": total_train_size,
            "base_train_sha256": file_sha256(base_train_path),
            "source_train_sha256": file_sha256(source_train_path),
            "source_prompts_excluded_for_base_evaluation_overlap": len(excluded),
            "base_evaluation_prompt_overlap": 0,
            "source_time_step_counts": {
                str(time_step): per_group for time_step in sorted(groups)
            },
            "selected_source": [
                {
                    "source_index": index,
                    "prompt_sha256": prompt_hash(record),
                    "time_steps": int(record["time_steps"]),
                }
                for index, record in selected
            ],
        }
        (output_dir / "selection.json").write_text(
            json.dumps(selection, indent=2, sort_keys=True) + "\n"
        )
        print(
            f"Prepared {output_dir} with {len(base_train)} {args.base_task} + "
            f"{added_size} {args.source_task} train prompts"
        )


if __name__ == "__main__":
    main()
