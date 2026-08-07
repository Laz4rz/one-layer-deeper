#!/usr/bin/env python3
"""Build a checksum-backed index of the final 16 E1 reference checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_ROOT = Path("/fsx/mikolaj/runs/one-layer-deeper")
WAVES = (
    (
        "e1-final-competition-validation-20260805-125624",
        "e1-final-competition-validation-eval-20260805-125902",
    ),
    (
        "e1-final-competition-confirmation-20260805-130132",
        "e1-final-competition-confirmation-eval-20260805-130304",
    ),
)


def checksums(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        values[name.lstrip("*")] = digest
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    for training_name, evaluation_name in WAVES:
        training = args.run_root / training_name
        evaluation = args.run_root / evaluation_name
        training_sums = checksums(training / "SHA256SUMS")
        evaluation_sums = checksums(evaluation / "SHA256SUMS")
        with (evaluation / "results" / "summary.tsv").open(newline="") as handle:
            results = list(csv.DictReader(handle, delimiter="\t"))
        for result in results:
            run_id = result["run_id"]
            seed = int(result["seed"])
            checkpoint = (
                evaluation
                / "inputs"
                / "checkpoints"
                / f"{run_id}-seed-{seed}.pt"
            )
            source = training / "submissions" / run_id / "submission.py"
            config = training / "configs" / "runs" / f"{run_id}.env"
            status = training / "status" / "runs" / f"{run_id}.exit-code"
            assert checkpoint.is_file() and source.is_file() and config.is_file()
            assert status.read_text().strip() == "0"
            rows.append(
                {
                    "endpoint": result["endpoint"],
                    "seed": seed,
                    "training_root": str(training),
                    "evaluation_root": str(evaluation),
                    "checkpoint_snapshot": str(checkpoint),
                    "checkpoint_sha256": evaluation_sums[str(checkpoint)],
                    "submission_snapshot": str(source),
                    "submission_sha256": training_sums[str(source)],
                    "config_snapshot": str(config),
                    "worker_exit_status": 0,
                    "optimizer_steps": int(result["optimizer_steps"]),
                    "train_strict_percent": 100
                    * float(result["train_strict_exact_accuracy"]),
                    "heldout_strict_percent": 100
                    * float(result["heldout_strict_exact_accuracy"]),
                    "test_strict_percent": 100
                    * float(result["test_strict_exact_accuracy"]),
                    "ood_strict_percent": 100
                    * float(result["ood_strict_exact_accuracy"]),
                    "heldout_gidd_loss": float(result["heldout_gidd_loss"]),
                }
            )

    assert len(rows) == 16
    source_hashes: dict[str, list[str]] = {}
    for endpoint in sorted({str(row["endpoint"]) for row in rows}):
        source_hashes[endpoint] = sorted(
            {str(row["submission_sha256"]) for row in rows if row["endpoint"] == endpoint}
        )
        assert len(source_hashes[endpoint]) == 1

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output_prefix.with_suffix(".json")
    tsv_path = args.output_prefix.with_suffix(".tsv")
    json_path.write_text(
        json.dumps(
            {
                "competition_compatible": True,
                "checkpoint_count": len(rows),
                "source_sha256_by_endpoint": source_hashes,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    with tsv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"json": str(json_path), "tsv": str(tsv_path)}, indent=2))


if __name__ == "__main__":
    main()
