#!/usr/bin/env python3
"""Inventory and integrity-audit the selected immutable campaign roots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re


FSX_ROOT = Path("/fsx/mikolaj/runs/one-layer-deeper")


def selected_roots(summary: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    in_table = False
    for line in summary.read_text().splitlines():
        if line == "## Selected immutable artifacts":
            in_table = True
            continue
        if in_table and line.startswith("## "):
            break
        if not in_table or not line.startswith("|") or "---" in line:
            continue
        cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        if cells[0] == "question":
            continue
        for role, root in (("training", cells[1]), ("evaluation", cells[2])):
            if root != "—":
                rows.append((cells[0], role, root))
    return rows


def journal_roots(journal: Path) -> list[tuple[str, str, str]]:
    pattern = re.compile(r"/fsx/mikolaj/runs/one-layer-deeper/([A-Za-z0-9._-]+)")
    heading = "journal preamble"
    rows: dict[str, tuple[str, str, str]] = {}
    for line in journal.read_text().splitlines():
        if line.startswith("## "):
            heading = line.removeprefix("## ")
        for name in pattern.findall(line):
            rows.setdefault(name, (heading, "journal", name))
    return list(rows.values())


def inspect(question: str, role: str, name: str) -> dict[str, object]:
    root = FSX_ROOT / name
    status_files = sorted((root / "status").rglob("*.exit-code")) if root.exists() else []
    bad_statuses: list[str] = []
    for path in status_files:
        try:
            if int(path.read_text().strip()) != 0:
                bad_statuses.append(path.name)
        except (OSError, ValueError):
            bad_statuses.append(path.name)
    array_statuses = [path for path in status_files if path.name.startswith("array-")]
    worker_statuses = [path for path in status_files if not path.name.startswith("array-")]
    bad_array_statuses = [path for path in bad_statuses if path.startswith("array-")]
    bad_worker_statuses = [path for path in bad_statuses if not path.startswith("array-")]

    checksum_file = root / "SHA256SUMS"
    checksum_entries = 0
    checksum_missing = 0
    if checksum_file.is_file():
        for line in checksum_file.read_text().splitlines():
            if not line.strip():
                continue
            checksum_entries += 1
            try:
                referenced = line.split(maxsplit=1)[1].lstrip("*")
            except IndexError:
                checksum_missing += 1
                continue
            if not Path(referenced).is_file():
                checksum_missing += 1

    job_file = root / "slurm-job-id.txt"
    checkpoint_paths: set[Path] = set()
    for directory in (root / "checkpoints", root / "inputs" / "checkpoints"):
        if directory.is_dir():
            checkpoint_paths.update(
                path
                for pattern in ("*.pt", "*.pth", "*.ckpt")
                for path in directory.rglob(pattern)
                if path.is_file()
            )
    results_dir = root / "results"
    logs_dir = root / "logs"
    result_json_paths = (
        list(results_dir.rglob("*.json")) if results_dir.is_dir() else []
    )
    offline_run_paths: set[Path] = set()
    for directory in (root / "wandb", root / "wandb" / "wandb"):
        if directory.is_dir():
            offline_run_paths.update(
                path for path in directory.glob("offline-run-*") if path.is_dir()
            )
    log_paths = list(logs_dir.rglob("*")) if logs_dir.is_dir() else []
    substantive_status_ok = bool(
        status_files
        and (
            not bad_worker_statuses
            if worker_statuses
            else not bad_array_statuses
        )
    )
    wrapper_warning = bool(worker_statuses and not bad_worker_statuses and bad_array_statuses)
    return {
        "question": question,
        "role": role,
        "root": name,
        "exists": root.is_dir(),
        "slurm_job_id": job_file.read_text().strip() if job_file.is_file() else "",
        "array_exit_status_files": len(array_statuses),
        "array_nonzero_or_invalid": len(bad_array_statuses),
        "worker_exit_status_files": len(worker_statuses),
        "worker_nonzero_or_invalid": len(bad_worker_statuses),
        "wrapper_status_warning": wrapper_warning,
        "checkpoint_files": len(checkpoint_paths),
        "result_json_files": len(result_json_paths),
        "offline_wandb_runs": len(offline_run_paths),
        "log_files": sum(path.is_file() for path in log_paths),
        "checksum_entries": checksum_entries,
        "checksum_missing_paths": checksum_missing,
        "audit_ok": bool(
            root.is_dir()
            and substantive_status_ok
            and checksum_file.is_file()
            and checksum_entries
            and not checksum_missing
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--summary", type=Path)
    sources.add_argument("--journal", type=Path)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    source_rows = (
        selected_roots(args.summary)
        if args.summary is not None
        else journal_roots(args.journal)
    )
    rows = [inspect(*item) for item in source_rows]
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output_prefix.with_suffix(".json")
    tsv_path = args.output_prefix.with_suffix(".tsv")
    json_path.write_text(json.dumps({"roots": rows}, indent=2) + "\n")
    with tsv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    failed = [row["root"] for row in rows if not row["audit_ok"]]
    warnings = [row["root"] for row in rows if row["wrapper_status_warning"]]
    print(
        json.dumps(
            {
                "audited_roots": len(rows),
                "audit_ok": len(rows) - len(failed),
                "audit_failed": failed,
                "wrapper_status_warnings": warnings,
                "json": str(json_path),
                "tsv": str(tsv_path),
            },
            indent=2,
        )
    )
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
