#!/usr/bin/env python3
"""Append decoded-accuracy diagnostics to an existing proper-eval W&B run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _add_group_metrics(
    output: dict[str, int | float],
    prefix: str,
    metrics: dict[str, Any],
) -> None:
    for key in (
        "strict_exact_accuracy",
        "length_exact_accuracy",
        "normalized_edit_accuracy",
        "mean_edit_distance",
        "digit_accuracy_given_correct_length",
    ):
        value = metrics[key]
        if value is not None:
            output[f"{prefix}/{key}"] = value
    output[f"{prefix}/example_count"] = metrics["example_count"]
    output[f"{prefix}/strict_correct"] = metrics["strict_correct"]
    output[f"{prefix}/length_correct"] = metrics["length_correct"]


def main() -> None:
    args = _parse_args()
    mode = os.environ.get("WANDB_MODE", "disabled")
    if mode == "disabled":
        print("W&B update disabled")
        return

    import wandb

    result = _load_json(args.result)
    run_id = str(result["run_id"])
    group = os.environ["WANDB_RUN_GROUP"]
    project = os.environ.get("WANDB_PROJECT", "one-layer-deeper")
    entity = os.environ.get("WANDB_ENTITY") or None
    wandb_id = hashlib.sha256(f"{group}:{run_id}".encode()).hexdigest()[:8]
    metrics: dict[str, int | float] = {
        "accuracy/official_mean_exact_accuracy": result["score"][
            "official_exact_accuracy"
        ],
        "accuracy/strict_mean_exact_accuracy": result["score"][
            "strict_exact_accuracy"
        ],
        "accuracy/length_mean_exact_accuracy": result["score"][
            "length_exact_accuracy"
        ],
        "accuracy/normalized_edit_mean_accuracy": result["score"][
            "normalized_edit_accuracy"
        ],
    }
    for split, split_result in result["splits"].items():
        _add_group_metrics(metrics, f"accuracy/{split}", split_result["metrics"])
        for length, group_metrics in split_result["by_target_length"].items():
            _add_group_metrics(
                metrics,
                f"accuracy/{split}/target_length_{length}",
                group_metrics,
            )
        for time_steps, group_metrics in split_result["by_time_steps"].items():
            _add_group_metrics(
                metrics,
                f"accuracy/{split}/time_{time_steps}",
                group_metrics,
            )

    with wandb.init(
        project=project,
        entity=entity,
        group=group,
        id=wandb_id,
        resume="must",
        mode=mode,
        dir=os.environ.get("WANDB_DIR"),
    ) as run:
        if run is None:
            raise RuntimeError("wandb.init did not return a run")
        run.log(metrics)
        for key, value in metrics.items():
            run.summary[key] = value
        run.summary["accuracy/per_example_artifact"] = str(args.result.resolve())
        result["wandb_url"] = run.url
        _write_json(args.result, result)
        run.save(
            str(args.result.resolve()),
            base_path=str(args.result.resolve().parent),
            policy="now",
        )
        run.save(
            str(args.log.resolve()),
            base_path=str(args.log.resolve().parent),
            policy="now",
        )
        print(f"Updated W&B run: {run.url}", flush=True)


if __name__ == "__main__":
    main()
