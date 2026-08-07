#!/usr/bin/env python3
"""Build fixed-physical-size E1 support-diversity diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def prompt_hash(record: dict[str, Any]) -> str:
    encoded = json.dumps(record["input_ids"], separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def clean_ranked(
    source: str,
    rows: list[dict[str, Any]],
    excluded: set[str],
) -> tuple[list[dict[str, Any]], int]:
    clean = [row for row in rows if prompt_hash(row) not in excluded]
    clean.sort(
        key=lambda row: hashlib.sha256(
            f"support-breadth-v1:{source}:{prompt_hash(row)}".encode()
        ).hexdigest()
    )
    return clean, len(rows) - len(clean)


def write_dataset(
    *,
    output_dir: Path,
    e1_root: Path,
    e1_rows: list[dict[str, Any]],
    additions: list[tuple[str, dict[str, Any]]],
    repeat_factor: int,
    audit: dict[str, Any],
) -> None:
    output_dir.mkdir()
    for source_path in sorted(e1_root.glob("*.jsonl")):
        if source_path.name != "train.jsonl":
            shutil.copy2(source_path, output_dir / source_path.name)
    unique_records = list(e1_rows)
    for source, row in additions:
        item = dict(row)
        item["instance_id"] = f"breadth_{source}_{item['instance_id']}"
        unique_records.append(item)
    with (output_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
        for _ in range(repeat_factor):
            for row in unique_records:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
    config = json.loads((e1_root / "dataset_config.json").read_text())
    prior_train = int(config["split_counts"]["train"])
    physical_size = len(unique_records) * repeat_factor
    config["split_counts"]["train"] = physical_size
    config["num_examples"] = int(config["num_examples"]) - prior_train + physical_size
    config["diagnostic_support_breadth"] = audit
    (output_dir / "dataset_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )
    (output_dir / "selection.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1-root", required=True, type=Path)
    parser.add_argument("--e2-root", required=True, type=Path)
    parser.add_argument("--e3-root", required=True, type=Path)
    parser.add_argument("--e5-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(args.output_root)

    e1_rows = load_jsonl(args.e1_root / "train.jsonl")
    e1_eval_hashes = {
        prompt_hash(row)
        for path in args.e1_root.glob("*.jsonl")
        if path.name != "train.jsonl"
        for row in load_jsonl(path)
    }
    source_roots = {"e2": args.e2_root, "e3": args.e3_root, "e5": args.e5_root}
    ranked: dict[str, list[dict[str, Any]]] = {}
    excluded_counts: dict[str, int] = {}
    for source, root in source_roots.items():
        ranked[source], excluded_counts[source] = clean_ranked(
            source, load_jsonl(root / "train.jsonl"), e1_eval_hashes
        )

    narrow = [("e2", row) for row in ranked["e2"][:1800]]
    if len(narrow) != 1800:
        raise ValueError("not enough clean E2 prompts")

    used = {prompt_hash(row) for row in e1_rows}
    broad: list[tuple[str, dict[str, Any]]] = []
    broad_counts: dict[str, int] = {}
    for source in ("e2", "e3", "e5"):
        selected: list[dict[str, Any]] = []
        for row in ranked[source]:
            key = prompt_hash(row)
            if key in used:
                continue
            selected.append(row)
            used.add(key)
            if len(selected) == 1400:
                break
        if len(selected) != 1400:
            raise ValueError(f"not enough globally unique clean {source} prompts")
        broad.extend((source, row) for row in selected)
        broad_counts[source] = len(selected)

    args.output_root.mkdir(parents=True)
    common = {
        "selection_basis": "SHA-256 ordering of input_ids only; labels are not used",
        "competition_compatible": False,
        "e1_evaluation_prompt_overlap": 0,
        "source_prompts_excluded_for_e1_evaluation_overlap": excluded_counts,
    }
    write_dataset(
        output_dir=args.output_root / "e1-repeat-4800",
        e1_root=args.e1_root,
        e1_rows=e1_rows,
        additions=[],
        repeat_factor=8,
        audit=common
        | {
            "condition": "e1-repeat",
            "unique_train_size": 600,
            "physical_train_size": 4800,
            "repeat_factor": 8,
        },
    )
    write_dataset(
        output_dir=args.output_root / "e2-narrow-4800",
        e1_root=args.e1_root,
        e1_rows=e1_rows,
        additions=narrow,
        repeat_factor=2,
        audit=common
        | {
            "condition": "e2-narrow",
            "source_counts": {"e2": 1800},
            "unique_train_size": 2400,
            "physical_train_size": 4800,
            "repeat_factor": 2,
        },
    )
    write_dataset(
        output_dir=args.output_root / "broad-4800",
        e1_root=args.e1_root,
        e1_rows=e1_rows,
        additions=broad,
        repeat_factor=1,
        audit=common
        | {
            "condition": "broad",
            "source_counts": broad_counts,
            "unique_train_size": 4800,
            "physical_train_size": 4800,
            "repeat_factor": 1,
        },
    )
    print("Prepared E1 repeat, E2-narrow, and E2/E3/E5-broad 4,800-row datasets")


if __name__ == "__main__":
    main()
