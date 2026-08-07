#!/usr/bin/env python3
"""Evaluate one saved adaptive-sampler checkpoint across inference step counts."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import torch

from benchmark.runner import (
    _configure_seed,
    _deny_dataset_file_access,
    _evaluate,
    _load_submission_file,
    _make_model_spec,
    _resolve_batch_sizes,
    _resolve_device,
    _scoring_split_names,
    _validate_model_interface,
    _with_batch_size,
)
from benchmark.manifest import load_manifest
from benchmark.validation import validate_model_state, validate_submission
from data import make_dataloaders


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--submission-file", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sampler", required=True, choices=("masked_p0", "uniform_p1"))
    parser.add_argument("--run-label")
    parser.add_argument("--steps", required=True, type=int, nargs="+")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--budget-seconds", default=30.0, type=float)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _log_to_wandb(args: argparse.Namespace, result: dict) -> str | None:
    mode = os.environ.get("WANDB_MODE", "disabled")
    if mode == "disabled":
        return None

    import wandb

    run_dir = Path(os.environ.get("RUN_DIR", args.output.parent.parent))
    group = os.environ.get("WANDB_RUN_GROUP", run_dir.name)
    project = os.environ.get("WANDB_PROJECT", "one-layer-deeper")
    entity = os.environ.get("WANDB_ENTITY") or None
    metric_names = (
        "score/test_exact_accuracy",
        "score/ood_exact_accuracy",
        "score/mean_exact_accuracy",
        "runtime/evaluation_seconds",
    )

    with wandb.init(
        project=project,
        entity=entity,
        group=group,
        name=f"{group}-{args.run_label or args.sampler}",
        job_type="checkpoint-sampler-sweep",
        tags=[
            args.sampler,
            args.run_label or args.sampler,
            "adaptive",
            "step-sweep",
            "e1",
        ],
        config={
            "sampler": args.sampler,
            "run_label": args.run_label,
            "sampling_steps": args.steps,
            "seed": args.seed,
            "evaluation_budget_seconds": args.budget_seconds,
            "checkpoint_sha256": result["checkpoint_sha256"],
            "manifest": result["manifest"],
            "single_seed": True,
        },
        mode=mode,
        dir=os.environ.get("WANDB_DIR"),
    ) as run:
        if run is None:
            raise RuntimeError("wandb.init did not return a run")
        run.define_metric("sampling_steps")
        for metric_name in metric_names:
            run.define_metric(metric_name, step_metric="sampling_steps")

        for point in result["points"]:
            record: dict[str, int | float | str] = {
                "sampling_steps": point["sampling_steps"],
                "runtime/evaluation_seconds": point["evaluation_seconds"],
                "status": point["status"],
            }
            if point["status"] == "completed":
                record.update(
                    {
                        "score/test_exact_accuracy": point["test"][
                            "exact_accuracy"
                        ],
                        "score/ood_exact_accuracy": point["ood"][
                            "exact_accuracy"
                        ],
                        "score/mean_exact_accuracy": point[
                            "mean_exact_accuracy"
                        ],
                    }
                )
            run.log(record)

        completed = [
            point for point in result["points"] if point["status"] == "completed"
        ]
        if completed:
            best = max(completed, key=lambda point: point["mean_exact_accuracy"])
            run.summary["best/sampling_steps"] = best["sampling_steps"]
            run.summary["best/mean_exact_accuracy"] = best["mean_exact_accuracy"]
        run.summary["single_seed"] = True
        result["wandb_url"] = run.url
        _write_result(args.output, result)
        run.save(
            str(args.output.resolve()),
            base_path=str(args.output.resolve().parent),
            policy="now",
        )
        print(f"W&B run: {run.url}", flush=True)
        return run.url


def main() -> None:
    args = _parse_args()
    if args.budget_seconds <= 0:
        raise ValueError("--budget-seconds must be positive")
    if not args.steps or any(step <= 0 for step in args.steps):
        raise ValueError("--steps must contain positive integers")
    if args.steps != sorted(set(args.steps)):
        raise ValueError("--steps must be unique and increasing")

    manifest = load_manifest(args.manifest)
    device = _resolve_device(manifest)
    model_spec = _make_model_spec(manifest)
    dataloaders = make_dataloaders(
        replace(manifest.data, seed=args.seed),
        device=device,
    )
    if manifest.data.data_root is not None:
        _deny_dataset_file_access(manifest.data.data_root)

    submission = _load_submission_file(args.submission_file)
    validate_submission(submission)
    batch_size, eval_batch_size = _resolve_batch_sizes(submission, manifest)
    if (
        batch_size != manifest.data.batch_size
        or eval_batch_size
        != (manifest.data.eval_batch_size or manifest.data.batch_size)
    ):
        dataloaders = _with_batch_size(
            dataloaders,
            manifest,
            batch_size,
            eval_batch_size,
            args.seed,
        )

    _configure_seed(args.seed, device)
    model = submission.build_model(model_spec)
    model_dtype = (
        torch.float32
        if manifest.runtime.amp
        else getattr(torch, manifest.runtime.dtype)
    )
    model = model.to(device=device, dtype=model_dtype)
    _validate_model_interface(model, model_spec)
    validate_model_state(model, manifest.model_state, device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("seed") != args.seed:
        raise ValueError(
            f"checkpoint seed {checkpoint.get('seed')} does not match {args.seed}"
        )
    if checkpoint.get("model_spec") != asdict(model_spec):
        raise ValueError("checkpoint model spec does not match the manifest")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    canvas_length = int(getattr(model, "canvas_length"))
    if args.sampler == "masked_p0" and max(args.steps) > canvas_length:
        raise ValueError(
            "vanilla masked adaptive sampling cannot exceed the unresolved "
            f"canvas length ({canvas_length})"
        )

    split_names = _scoring_split_names(dataloaders)
    if split_names != ("test", "ood"):
        raise ValueError(f"expected E1 test/OOD splits, got {split_names}")

    result = {
        "status": "running",
        "sampler": args.sampler,
        "run_label": args.run_label,
        "manifest": manifest.name,
        "seed": args.seed,
        "single_seed": True,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "submission": str(args.submission_file.resolve()),
        "canvas_length": canvas_length,
        "time_conditioning": bool(getattr(model, "time_conditioning", False)),
        "evaluation_budget_seconds_per_point": args.budget_seconds,
        "points": [],
    }
    _write_result(args.output, result)

    for sampling_steps in args.steps:
        _configure_seed(args.seed, device)
        model.sampling_steps = sampling_steps
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started_at = time.monotonic()
        deadline = started_at + args.budget_seconds
        point = {
            "sampling_steps": sampling_steps,
            "status": "completed",
        }
        try:
            for split_name in split_names:
                point[split_name] = _evaluate(
                    model,
                    dataloaders[split_name],
                    manifest,
                    device,
                    deadline=deadline,
                    budget_seconds=args.budget_seconds,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            point["evaluation_seconds"] = time.monotonic() - started_at
            point["mean_exact_accuracy"] = statistics.fmean(
                point[split_name]["exact_accuracy"] for split_name in split_names
            )
        except TimeoutError as error:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            point["status"] = "timeout"
            point["evaluation_seconds"] = time.monotonic() - started_at
            point["error"] = str(error)

        result["points"].append(point)
        _write_result(args.output, result)
        print("SWEEP_POINT_JSON=" + json.dumps(point, sort_keys=True), flush=True)
        if point["status"] != "completed":
            break

    result["status"] = "completed"
    _write_result(args.output, result)
    _log_to_wandb(args, result)
    print("SWEEP_RESULT_JSON=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
