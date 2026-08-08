#!/usr/bin/env python3
"""Materialize an immutable development-only NextLat inference-use campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
from pathlib import Path
from typing import Any

OFFICIAL_COMMIT = "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f"
DRAW_SEEDS = [
    1731001,
    1835730,
    1940459,
    2045188,
    2149917,
    2254646,
    2359375,
    2464104,
    2568833,
    2673562,
    2778291,
    2883020,
    2987749,
    3092478,
    3197207,
    3301936,
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument(
        "--script-dir", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument(
        "--input-manifest",
        required=True,
        type=Path,
        help="hashed retained input descriptor",
    )
    args = parser.parse_args()
    root = args.run_root.resolve()
    if root.exists():
        raise FileExistsError(f"refusing to reuse campaign root {root}")
    for directory in (
        "configs",
        "data/development-id",
        "env",
        "evaluator",
        "inputs/sources",
        "logs/workers",
        "results/workers",
        "scripts",
        "status/workers",
        "telemetry",
    ):
        (root / directory).mkdir(parents=True, exist_ok=False)

    inputs = json.loads(args.input_manifest.read_text())
    if (
        inputs.get("schema_version") != 1
        or inputs.get("official_commit") != OFFICIAL_COMMIT
    ):
        raise ValueError("inference input manifest contract changed")
    rows = inputs.get("checkpoints")
    if not isinstance(rows, list) or len(rows) != 8:
        raise ValueError("inference campaign requires exactly eight checkpoint rows")
    if (
        len({row["id"] for row in rows}) != 8
        or len({row["family"] for row in rows}) != 2
    ):
        raise ValueError("inference checkpoint identity/family coverage changed")
    evaluator_root = Path(inputs["evaluator_root"]).resolve()
    development_root = Path(inputs["development_root"]).resolve()
    expected = {
        Path(row["checkpoint_path"]): row["checkpoint_sha256"] for row in rows
    } | {Path(row["manifest_path"]): row["manifest_sha256"] for row in rows}
    for path, expected_sha in expected.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256(path)
        if actual != expected_sha:
            raise AssertionError(
                f"retained input SHA mismatch for {path}: {actual} != {expected_sha}"
            )
    for source, expected_sha in {
        Path(row["source_original"]): row["source_sha256"] for row in rows
    }.items():
        if sha256(source) != expected_sha:
            raise AssertionError(f"source SHA mismatch for {source}")

    copied_sources: dict[Path, str] = {}
    for row in rows:
        target = root / row["source"]
        source = Path(row["source_original"])
        prior = copied_sources.setdefault(target, row["source_sha256"])
        if prior != row["source_sha256"]:
            raise ValueError(f"conflicting source hashes for {target}")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    shutil.copy2(
        development_root / "test.jsonl", root / "data/development-id/test.jsonl"
    )
    shutil.copy2(
        development_root / "dataset_config.json",
        root / "data/development-id/dataset_config.json",
    )
    for package in ("benchmark", "data"):
        shutil.copytree(
            evaluator_root / package,
            root / "evaluator" / package,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "generated"),
            dirs_exist_ok=True,
        )
    scripts = (
        "nextlat-inference-use-worker.py",
        "analyze-nextlat-inference-use.py",
        "run-nextlat-inference-use-worker.sh",
        "nextlat-inference-use.sbatch",
    )
    for name in scripts:
        shutil.copy2(args.script_dir / name, root / "scripts" / name)
        (root / "scripts" / name).chmod(
            (root / "scripts" / name).stat().st_mode | stat.S_IXUSR
        )

    development_sha = sha256(root / "data/development-id/test.jsonl")
    development_config_sha = sha256(root / "data/development-id/dataset_config.json")
    if development_sha != inputs.get("development_sha256"):
        raise AssertionError("frozen development SHA changed")
    if development_config_sha != inputs.get("development_config_sha256"):
        raise AssertionError("frozen development config SHA changed")
    config = {
        "campaign": "nextlat-inference-use-development",
        "scope": "frozen development ID only; no training, confirmation, OOD, or official materialization",
        "official_commit": OFFICIAL_COMMIT,
        "development_split": "data/development-id/test.jsonl",
        "development_sha256": development_sha,
        "development_config_sha256": development_config_sha,
        "development_examples": 100,
        "development_draw_seeds": DRAW_SEEDS,
        "warmup_seed": 8675309,
        "expected_model_state_elements": 15500084,
        "samplers": [
            "baseline",
            "midpoint",
            "alternating",
            "blend-025",
            "blend-050",
            "carry-2",
        ],
        "call_schedules": {
            "baseline": {"full": 18, "transition": 0},
            "midpoint": {"full": 17, "transition": 1},
            "alternating": {"full": 9, "transition": 9},
            "blend-025": {"full": 18, "transition": 17, "alpha": 0.25},
            "blend-050": {"full": 18, "transition": 17, "alpha": 0.5},
            "carry-2": {"full": 6, "transition": 12},
        },
        "speed_thresholds": {
            "midpoint": 1.03,
            "alternating": 1.50,
            "blend-025": 0.90,
            "blend-050": 0.90,
            "carry-2": 2.00,
        },
        "checkpoints": rows,
    }
    write_json(root / "configs/prespecification.json", config)
    with (root / "configs/tasks.tsv").open("w", encoding="utf-8") as handle:
        handle.write("checkpoint_id\tfamily\tseed\n")
        for row in rows:
            handle.write(f"{row['id']}\t{row['family']}\t{row['seed']}\n")

    external_manifest = root / "env/external-input-sha256.txt"
    with external_manifest.open("w", encoding="utf-8") as handle:
        for path, expected_sha in sorted(
            expected.items(), key=lambda pair: str(pair[0])
        ):
            handle.write(f"{expected_sha}  {path}\n")
    immutable_files = sorted(
        path
        for parent in (
            root / "configs",
            root / "data",
            root / "evaluator",
            root / "inputs",
            root / "scripts",
        )
        for path in parent.rglob("*")
        if path.is_file()
    )
    with (root / "env/immutable-sha256.txt").open("w", encoding="utf-8") as handle:
        for path in immutable_files:
            handle.write(f"{sha256(path)}  {path}\n")
    (root / "status/materialization-state.txt").write_text("completed:not-launched\n")
    print(root)


if __name__ == "__main__":
    main()
