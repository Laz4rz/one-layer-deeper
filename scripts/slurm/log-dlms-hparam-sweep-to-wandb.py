#!/usr/bin/env python3
"""Replay one completed DLMS sweep result to W&B outside timed training."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--submission", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mode = os.environ.get("WANDB_MODE", "offline")
    if mode == "disabled":
        return

    import wandb

    result = json.loads(args.result.read_text(encoding="utf-8"))
    config = result["config"]
    group = os.environ.get("WANDB_RUN_GROUP", "dlms-hparam-sweep")
    run_id = hashlib.sha256(f"{group}:{args.run_id}".encode()).hexdigest()[:8]
    tags = [
        config["task"],
        config["endpoint"],
        "dlms-hparam-sweep",
        config["implementation"],
    ]

    with wandb.init(
        project=os.environ.get("WANDB_PROJECT", "one-layer-deeper"),
        entity=os.environ.get("WANDB_ENTITY") or None,
        group=group,
        name=f"{group}-{args.run_id}",
        id=run_id,
        resume="allow",
        job_type="dlms-hparam-sweep",
        tags=tags,
        config=config,
        mode=mode,
        dir=os.environ.get("WANDB_DIR"),
    ) as run:
        if run is None:
            raise RuntimeError("wandb.init did not return a run")

        run.define_metric("train/step")
        for key in result["training_trace"][0]:
            if key != "step":
                run.define_metric(f"train/{key}", step_metric="train/step")
        for row in result["training_trace"]:
            payload = {"train/step": row["step"]}
            payload.update(
                {
                    f"train/{key}": value
                    for key, value in row.items()
                    if key != "step" and value is not None
                }
            )
            run.log(payload)

        final_metrics = {
            "train/completed_steps": result["completed_training_steps"],
            "train/examples_processed": result["training_examples_processed"],
            "train/training_seconds": result["training_seconds"],
            "train/final_loss": result["final_train_loss"],
        }
        for evaluation in result["evaluations"]:
            prefix = f"eval/{evaluation['sampler']}/{evaluation['split']}"
            final_metrics[f"{prefix}/strict_exact_accuracy"] = evaluation[
                "strict_exact_accuracy"
            ]
            final_metrics[f"{prefix}/correct"] = evaluation["correct"]
            final_metrics[f"{prefix}/total"] = evaluation["total"]
            final_metrics[f"{prefix}/denoiser_calls"] = evaluation[
                "denoiser_calls"
            ]
            final_metrics[f"{prefix}/seconds"] = evaluation["seconds"]
        for key, value in final_metrics.items():
            run.summary[key] = value
        run.log(final_metrics)

        artifact = wandb.Artifact(
            name=f"{args.run_id}-artifacts",
            type="dlms-sweep-run",
            metadata={
                "implementation": config["implementation"],
                "run_id": args.run_id,
            },
        )
        artifact.add_file(str(args.result), name="result.json")
        artifact.add_file(str(args.log), name="run.log")
        artifact.add_file(str(args.config), name="run.env")
        artifact.add_file(str(args.submission), name="submission.py")
        run.log_artifact(artifact)


if __name__ == "__main__":
    main()
