#!/usr/bin/env python3
"""Conditionally materialize (never launch) the conflict-method successor handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def materialize(root: Path) -> dict:
    analysis_path = root / "analysis/stage2-confirmation.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    if not (
        analysis.get("status") == "completed"
        and analysis.get("confirmation_status") == "pass"
        and analysis.get("branch_decision")
        == "materialize-conflict-method-stage-not-launch"
        and analysis.get("conflict_method_stage_materialization_eligible") is True
        and analysis.get("conflict_method_stage_launched") is False
        and analysis.get("hosted_submission_created") is False
        and analysis.get("hosted_submission_launched") is False
        and all(analysis.get("confirmation_gates", {}).values())
    ):
        raise ValueError("Stage-2 confirmation did not authorize materialization")
    successor = root / "successors/conflict-method-stage"
    if successor.exists():
        raise FileExistsError(f"successor already exists: {successor}")
    (successor / "sources").mkdir(parents=True)
    sources = {
        "nextlat-full": root / "submissions/stage2/l1-lion-full.py",
        "nextlat-zero": root / "submissions/stage2/l1-lion-zero.py",
    }
    copied = {}
    for variant, source in sources.items():
        destination = successor / "sources" / source.name
        shutil.copyfile(source, destination)
        if sha256(source) != sha256(destination):
            raise ValueError(f"successor source copy changed: {variant}")
        copied[variant] = {
            "path": str(destination.relative_to(successor)),
            "sha256": sha256(destination),
        }
    payload = {
        "schema_version": 1,
        "stage": "conflict-method-successor",
        "materialization_status": "materialized-not-launched",
        "launch_authorized": False,
        "launch_command_present": False,
        "hosted_submission": False,
        "predecessor_stage2_analysis": str(analysis_path),
        "predecessor_stage2_analysis_sha256": sha256(analysis_path),
        "selected_configuration": {
            "config_id": "L1",
            "family": "lion",
            "optimizer_kind": "lion",
            "learning_rate": 0.0001,
            "latent_loss_weight": 0.0,
            "decoder_kl_weight": 0.1,
            "auxiliary_schedule": "linear_1_250",
            "ramp_full_objective_call": 250,
        },
        "matched_sources": copied,
        "confirmation_seeds": [619, 631, 641, 643],
        "method_grid": "not-defined-in-this-bounded-confirmation-action",
        "task_graph": "not-created",
        "next_required_action": "Prespecify and implement conflict methods and fresh seeds before any task graph or launch is authorized.",
    }
    atomic_json(successor / "materialization.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    root = Path(parser.parse_args().run_root).resolve()
    print(json.dumps(materialize(root), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
