#!/usr/bin/env python3
"""Build fixed-E1-exposure E1 support-source diagnostics."""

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


def select(
    source: str,
    rows: list[dict[str, Any]],
    count: int,
    excluded_prompts: set[str],
    excluded_input_pairs: set[tuple[int, int]],
    used_prompts: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    ranked = sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"support-source-isolation-v1:{source}:{prompt_hash(row)}".encode()
        ).hexdigest(),
    )
    selected: list[dict[str, Any]] = []
    audit = {"evaluation_prompt": 0, "evaluation_input_pair": 0, "duplicate": 0}
    used = used_prompts if used_prompts is not None else set()
    for row in ranked:
        key = prompt_hash(row)
        if key in excluded_prompts:
            audit["evaluation_prompt"] += 1
            continue
        if (row["modulus"], row["x"]) in excluded_input_pairs:
            audit["evaluation_input_pair"] += 1
            continue
        if key in used:
            audit["duplicate"] += 1
            continue
        selected.append(row)
        used.add(key)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"not enough clean unique {source} prompts")
    return selected, audit


def write_dataset(
    output_dir: Path,
    e1_root: Path,
    e1_rows: list[dict[str, Any]],
    e1_repeats: int,
    additions: list[tuple[str, dict[str, Any], int]],
    audit: dict[str, Any],
) -> None:
    output_dir.mkdir()
    for source_path in sorted(e1_root.glob("*.jsonl")):
        if source_path.name != "train.jsonl":
            shutil.copy2(source_path, output_dir / source_path.name)
    with (output_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
        for _ in range(e1_repeats):
            for row in e1_rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        for source, row, repeats in additions:
            item = dict(row)
            item["instance_id"] = f"source_isolation_{source}_{item['instance_id']}"
            for _ in range(repeats):
                handle.write(json.dumps(item, sort_keys=True) + "\n")
    physical_size = len(e1_rows) * e1_repeats + sum(
        repeats for _, _, repeats in additions
    )
    if physical_size != 4800:
        raise ValueError(f"expected 4,800 physical rows, found {physical_size}")
    config = json.loads((e1_root / "dataset_config.json").read_text())
    prior_train = int(config["split_counts"]["train"])
    config["split_counts"]["train"] = physical_size
    config["num_examples"] = int(config["num_examples"]) - prior_train + physical_size
    config["diagnostic_support_source_isolation"] = audit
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
    eval_rows = [
        row
        for path in args.e1_root.glob("*.jsonl")
        if path.name != "train.jsonl"
        for row in load_jsonl(path)
    ]
    excluded_prompts = {prompt_hash(row) for row in eval_rows}
    excluded_input_pairs = {(row["modulus"], row["x"]) for row in eval_rows}
    source_rows = {
        "e2": load_jsonl(args.e2_root / "train.jsonl"),
        "e3": load_jsonl(args.e3_root / "train.jsonl"),
        "e5": load_jsonl(args.e5_root / "train.jsonl"),
    }
    args.output_root.mkdir(parents=True)
    common = {
        "selection_basis": "SHA-256 ordering of input_ids only; labels are not used",
        "competition_compatible": False,
        "physical_train_size": 4800,
        "e1_physical_rows": 1200,
        "e1_physical_fraction": 0.25,
        "source_input_pairs_overlapping_any_e1_evaluation_row": 0,
    }

    for source in ("e3", "e5"):
        rows, exclusions = select(
            source,
            source_rows[source],
            1800,
            excluded_prompts,
            excluded_input_pairs,
        )
        audit = common | {
            "condition": f"{source}-narrow",
            "unique_train_size": 2400,
            "source_counts": {source: 1800},
            "repeat_factors": {"e1": 2, source: 2},
            "selection_exclusions": {source: exclusions},
        }
        write_dataset(
            args.output_root / f"{source}-narrow-4800",
            args.e1_root,
            e1_rows,
            2,
            [(source, row, 2) for row in rows],
            audit,
        )

    used = {prompt_hash(row) for row in e1_rows}
    broad: list[tuple[str, dict[str, Any], int]] = []
    broad_exclusions: dict[str, dict[str, int]] = {}
    for source in ("e2", "e3", "e5"):
        rows, exclusions = select(
            source,
            source_rows[source],
            1200,
            excluded_prompts,
            excluded_input_pairs,
            used,
        )
        broad.extend((source, row, 1) for row in rows)
        broad_exclusions[source] = exclusions
    write_dataset(
        args.output_root / "broad-quarter-e1-4800",
        args.e1_root,
        e1_rows,
        2,
        broad,
        common
        | {
            "condition": "broad-quarter-e1",
            "unique_train_size": 4200,
            "source_counts": {"e2": 1200, "e3": 1200, "e5": 1200},
            "repeat_factors": {"e1": 2, "e2": 1, "e3": 1, "e5": 1},
            "selection_exclusions": broad_exclusions,
        },
    )
    print("Prepared E3-narrow, E5-narrow, and broad-quarter-E1 datasets")


if __name__ == "__main__":
    main()
