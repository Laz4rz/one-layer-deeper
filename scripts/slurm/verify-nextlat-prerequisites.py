#!/usr/bin/env python3
"""Fail closed unless prerequisite NextLat campaigns and manifests are intact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(path: Path) -> dict:
    entries = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            expected, raw_path = line.split(maxsplit=1)
        except ValueError as error:
            raise ValueError(
                f"malformed SHA-256 manifest line {path}:{line_number}"
            ) from error
        artifact = Path(raw_path.strip())
        if not artifact.is_file():
            raise FileNotFoundError(f"manifest artifact is missing: {artifact}")
        actual = sha256(artifact)
        if actual != expected:
            raise ValueError(
                f"manifest hash mismatch for {artifact}: {actual} != {expected}"
            )
        entries.append(str(artifact))
    if not entries:
        raise ValueError(f"SHA-256 manifest is empty: {path}")
    return {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "entries_verified": len(entries),
    }


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def verify(sanity_root: Path, p1_root: Path) -> dict:
    sanity_summary_path = sanity_root / "results" / "sanity-summary.json"
    sanity_verification_path = sanity_root / "status" / "post-run-verification.json"
    p1_summary_path = p1_root / "results" / "campaign-summary.json"
    p1_records_path = p1_root / "results" / "run-records.json"
    p1_selection_path = p1_root / "results" / "selection.json"
    p1_verification_path = p1_root / "status" / "post-run-verification.json"
    required = (
        sanity_summary_path,
        sanity_verification_path,
        p1_summary_path,
        p1_records_path,
        p1_selection_path,
        p1_verification_path,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing prerequisite records: {missing}")

    sanity_summary = load_json(sanity_summary_path)
    sanity_verification = load_json(sanity_verification_path)
    p1_summary = load_json(p1_summary_path)
    p1_selection = load_json(p1_selection_path)
    p1_verification = load_json(p1_verification_path)
    if sanity_summary.get("status") != "passed":
        raise ValueError("p0 sanity summary did not pass")
    if sanity_verification.get("sanity_status") != "passed":
        raise ValueError("p0 sanity post-run verification did not pass")
    if p1_summary.get("operational_status") != "passed":
        raise ValueError("p1 campaign summary did not pass operationally")
    if not (
        p1_verification.get("campaign_verification_passed") is True
        or p1_verification.get("status") == "passed"
    ):
        raise ValueError("p1 post-run campaign verification did not pass")
    if p1_summary.get("selection") != p1_selection:
        raise ValueError("p1 campaign summary selection differs from selection.json")
    replication_path = p1_root / "results" / "replication-tasks.tsv"
    if p1_selection.get("replication_tasks_sha256") != sha256(replication_path):
        raise ValueError("p1 replication task hash differs from selection record")

    manifests = {
        "p0_sanity_immutable": verify_manifest(
            sanity_root / "env" / "immutable-sha256.txt"
        ),
        "p0_sanity_final": verify_manifest(
            sanity_root / "env" / "final-output-sha256.txt"
        ),
        "p1_sweep_immutable": verify_manifest(p1_root / "env" / "immutable-sha256.txt"),
        "p1_sweep_final": verify_manifest(p1_root / "env" / "final-output-sha256.txt"),
    }
    return {
        "status": "passed",
        "p0_sanity_root": str(sanity_root.resolve()),
        "p1_campaign_root": str(p1_root.resolve()),
        "manifests": manifests,
        "snapshot_sha256": {
            "p0_sanity_summary": sha256(sanity_summary_path),
            "p0_sanity_verification": sha256(sanity_verification_path),
            "p1_campaign_summary": sha256(p1_summary_path),
            "p1_run_records": sha256(p1_records_path),
            "p1_selection": sha256(p1_selection_path),
            "p1_verification": sha256(p1_verification_path),
        },
        "p1_selected_pair": p1_selection["selected_pair"]["pair_id"],
        "p1_efficacy_conclusion": p1_summary["efficacy"]["conclusion"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p0-sanity-root", required=True, type=Path)
    parser.add_argument("--p1-campaign-root", required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.p0_sanity_root, args.p1_campaign_root),
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
