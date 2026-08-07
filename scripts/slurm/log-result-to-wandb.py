#!/usr/bin/env python3
"""Replay completed evaluator metrics to W&B outside the timed benchmark."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--submission", required=True, type=Path)
    parser.add_argument("--wandb-run-id")
    parser.add_argument("--final-history-only", action="store_true")
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return payload


def _set_summary(run, key: str, value: Any) -> None:
    if value is not None:
        run.summary[key] = value


def main() -> None:
    args = _parse_args()
    mode = os.environ.get("WANDB_MODE", "disabled")
    if mode == "disabled":
        print("W&B replay disabled")
        return

    result = _load_json(args.result)
    manifest = _load_json(args.manifest)
    structured_metrics = result.get("structured_metrics")
    if not isinstance(structured_metrics, list):
        raise ValueError("result JSON does not contain structured_metrics")

    import wandb

    manifest_name = str(result["manifest"])
    difficulty = (
        "easy"
        if "-easy-" in manifest_name
        else "medium"
        if "-medium-" in manifest_name
        else "unknown"
    )
    run_dir = Path(os.environ.get("RUN_DIR", args.result.parent.parent))
    group = os.environ.get("WANDB_RUN_GROUP", run_dir.name)
    project = os.environ.get("WANDB_PROJECT", "one-layer-deeper")
    entity = os.environ.get("WANDB_ENTITY") or None
    submission_name = args.submission.parent.name
    config = {
        "run_id": args.run_id,
        "manifest_name": manifest_name,
        "manifest": manifest,
        "submission": submission_name,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_node_list": os.environ.get("SLURM_JOB_NODELIST"),
    }
    sweep_config = {
        "sweep_name": os.environ.get("SWEEP_NAME"),
        "model_size": os.environ.get("MODEL_SIZE"),
        "model_layers": int(os.environ["NUM_BLOCKS"])
        if "NUM_BLOCKS" in os.environ
        else None,
        "model_width": int(os.environ["D_MODEL"])
        if "D_MODEL" in os.environ
        else None,
        "model_heads": int(os.environ["NUM_HEADS"])
        if "NUM_HEADS" in os.environ
        else None,
        "model_parameters_planned": int(os.environ["MODEL_PARAMETERS"])
        if "MODEL_PARAMETERS" in os.environ
        else None,
        "model_parameters_actual": result["seeds"][0]["model_state_elements"]
        if result.get("seeds")
        else None,
        "learning_rate": float(os.environ["LEARNING_RATE"])
        if "LEARNING_RATE" in os.environ
        else None,
        "lr_schedule": os.environ.get("LR_SCHEDULE"),
        "physical_training_batch_size": int(os.environ["PHYSICAL_BATCH_SIZE"])
        if "PHYSICAL_BATCH_SIZE" in os.environ
        else None,
        "effective_training_batch_size": int(os.environ["EFFECTIVE_BATCH_SIZE"])
        if "EFFECTIVE_BATCH_SIZE" in os.environ
        else None,
        "gradient_accumulation_steps": int(os.environ["GRADIENT_ACCUMULATION_STEPS"])
        if "GRADIENT_ACCUMULATION_STEPS" in os.environ
        else None,
    }
    config.update(
        {key: value for key, value in sweep_config.items() if value is not None}
    )
    tags = [submission_name, difficulty]
    if sweep_config["sweep_name"] is not None:
        diffusion_endpoint = os.environ.get("DIFFUSION_ENDPOINT", "masked-p0")
        tags.extend(
            [
                str(sweep_config["sweep_name"]),
                diffusion_endpoint,
                f"size-{str(sweep_config['model_size']).lower()}",
            ]
        )

    with wandb.init(
        project=project,
        entity=entity,
        group=group,
        name=f"{group}-{args.run_id}",
        id=args.wandb_run_id,
        resume="must" if args.wandb_run_id else None,
        job_type="public-baseline",
        tags=tags,
        config=config,
        mode=mode,
        dir=os.environ.get("WANDB_DIR"),
    ) as run:
        if run is None:
            raise RuntimeError("wandb.init did not return a run")

        final_history: dict[str, int | float | bool] = {}
        if not args.final_history_only:
            run.define_metric("train/step")
            for metric_name in ("loss", "exact_accuracy", "elapsed_seconds"):
                run.define_metric(
                    f"train/{metric_name}",
                    step_metric="train/step",
                )

        for record in structured_metrics:
            record_type = record.get("type")
            if record_type == "train" and not args.final_history_only:
                run.log(
                    {
                        "train/step": record["step"],
                        "train/loss": record["loss"],
                        "train/exact_accuracy": record["exact_accuracy"],
                        "train/elapsed_seconds": record["elapsed_seconds"],
                        "train/seed": record["seed"],
                    }
                )
            elif record_type == "evaluation":
                split = record["split"]
                loss_key = f"eval/{split}_loss"
                accuracy_key = f"eval/{split}_exact_accuracy"
                _set_summary(run, loss_key, record["loss"])
                _set_summary(
                    run,
                    accuracy_key,
                    record["exact_accuracy"],
                )
                final_history[loss_key] = record["loss"]
                final_history[accuracy_key] = record["exact_accuracy"]
            elif record_type == "summary":
                for key in (
                    "completed_steps",
                    "training_seconds",
                    "mean_exact_accuracy",
                ):
                    metric_key = f"train/{key}"
                    value = record.get(key)
                    _set_summary(run, metric_key, value)
                    if isinstance(value, (int, float)):
                        final_history[metric_key] = value

        for key, value in result["score"].items():
            metric_key = f"score/{key}"
            _set_summary(run, metric_key, value)
            if isinstance(value, (int, float)):
                final_history[metric_key] = value

        if result.get("seeds"):
            seed_result = result["seeds"][0]
            for key in (
                "completed_training_steps",
                "completed_training_microbatches",
                "training_examples_processed",
                "physical_training_batch_size",
                "effective_training_batch_size",
                "gradient_accumulation_steps",
            ):
                value = seed_result.get(key)
                metric_key = f"train/{key}"
                _set_summary(run, metric_key, value)
                if isinstance(value, (int, float)):
                    final_history[metric_key] = value

        depth_profile = result.get("depth_profile", {})
        if depth_profile:
            certified = depth_profile.get("max_certified_time_steps")
            ood_n_certified = depth_profile.get(
                "ood_n_max_certified_time_steps"
            )
            _set_summary(run, "depth/certified", certified is not None)
            final_history["depth/certified"] = certified is not None
            _set_summary(
                run,
                "depth/max_certified_time_steps",
                certified or 0,
            )
            final_history["depth/max_certified_time_steps"] = certified or 0
            _set_summary(
                run,
                "depth/ood_n_certified",
                ood_n_certified is not None,
            )
            final_history["depth/ood_n_certified"] = (
                ood_n_certified is not None
            )
            _set_summary(
                run,
                "depth/ood_n_max_certified_time_steps",
                ood_n_certified or 0,
            )
            final_history["depth/ood_n_max_certified_time_steps"] = (
                ood_n_certified or 0
            )
            _set_summary(
                run,
                "depth/depth_factor",
                depth_profile.get("depth_factor"),
            )
            depth_factor = depth_profile.get("depth_factor")
            if isinstance(depth_factor, (int, float)):
                final_history["depth/depth_factor"] = depth_factor

        run.log(final_history)
        if not args.final_history_only:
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
        print(f"W&B run: {run.url}")


if __name__ == "__main__":
    main()
