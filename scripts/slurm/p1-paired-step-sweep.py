#!/usr/bin/env python3
"""Evaluate a uniform-p1 checkpoint across paired adaptive-sampling budgets."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

from benchmark.manifest import load_manifest
from benchmark.runner import (
    _configure_seed,
    _deny_dataset_file_access,
    _load_submission_file,
    _make_model_spec,
    _resolve_batch_sizes,
    _resolve_device,
    _validate_model_interface,
    _with_batch_size,
)
from benchmark.validation import validate_model_state, validate_submission
from data import make_dataloaders


SPLIT_SEED_OFFSETS = {"test": 10_000, "ood": 20_000}
SPLIT_NAMES = ("test", "ood")
METRIC_NAMES = (
    "official_exact_accuracy",
    "strict_exact_accuracy",
    "length_exact_accuracy",
    "normalized_edit_accuracy",
    "digit_accuracy_given_correct_length",
)


def _load_helper(filename: str, module_name: str):
    path = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load helper module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


ACCURACY = _load_helper("accuracy-audit-checkpoint.py", "p1_step_accuracy_helper")
PAIRED = _load_helper("p1-paired-eval-checkpoint.py", "p1_step_paired_helper")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--submission-file", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--source-paired-eval", required=True, type=Path)
    parser.add_argument("--run-config", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--selection-label", required=True)
    parser.add_argument("--steps", required=True, type=int, nargs="+")
    parser.add_argument("--seed", default=74, type=int)
    parser.add_argument("--sampling-draws", default=8, type=int)
    parser.add_argument("--sampling-seed", default=1_117_403, type=int)
    parser.add_argument("--budget-seconds", default=30.0, type=float)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return payload


def _load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                raise ValueError(f"invalid config line in {path}: {raw_line!r}")
            key, value = line.split("=", 1)
            values[key] = value
    return values


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_result(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _cuda_synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _check_deadline(deadline: float, budget_seconds: float) -> None:
    if time.monotonic() > deadline:
        raise TimeoutError(
            f"paired sampling exceeded the {budget_seconds:g}-second point budget"
        )


def _sampling_validation(
    model,
    dataloader,
    manifest,
    device: torch.device,
    *,
    split: str,
    draws: int,
    sampling_seed: int,
    deadline: float,
    budget_seconds: float,
) -> dict[str, Any]:
    draw_results: list[dict[str, Any]] = []
    for draw in range(draws):
        _check_deadline(deadline, budget_seconds)
        draw_seed = sampling_seed + SPLIT_SEED_OFFSETS[split] + draw
        _configure_seed(draw_seed, device)
        draw_result = ACCURACY._evaluate_split(model, dataloader, manifest, device)
        _cuda_synchronize(device)
        _check_deadline(deadline, budget_seconds)
        draw_result["draw"] = draw
        draw_result["seed"] = draw_seed
        draw_results.append(draw_result)
    return PAIRED._summarize_sampling_draws(draw_results)


def _score_summary(split_results: dict[str, Any]) -> dict[str, Any]:
    score: dict[str, Any] = {}
    for metric in METRIC_NAMES:
        paired_values: list[float] = []
        for draw in range(split_results["test"]["draw_count"]):
            test_value = split_results["test"]["draws"][draw]["metrics"][metric]
            ood_value = split_results["ood"]["draws"][draw]["metrics"][metric]
            if test_value is not None and ood_value is not None:
                paired_values.append((float(test_value) + float(ood_value)) / 2)
        score[metric] = PAIRED._optional_mc_summary(paired_values)
    return score


def _log_to_wandb(args: argparse.Namespace, result: dict[str, Any]) -> None:
    mode = os.environ.get("WANDB_MODE", "disabled")
    if mode == "disabled":
        return

    import wandb

    run_dir = Path(os.environ.get("RUN_DIR", args.output.parent.parent))
    group = os.environ.get("WANDB_RUN_GROUP", run_dir.name)
    project = os.environ.get("WANDB_PROJECT", "one-layer-deeper")
    entity = os.environ.get("WANDB_ENTITY") or None
    wandb_id = hashlib.sha256(f"{group}:{args.run_id}".encode()).hexdigest()[:8]

    with wandb.init(
        project=project,
        entity=entity,
        group=group,
        name=f"{group}-{args.run_id}",
        id=wandb_id,
        resume="allow",
        job_type="p1-paired-inference-saturation",
        tags=[
            "uniform-p1",
            "adaptive",
            "paired-sampling",
            "inference-saturation",
            "e1",
            args.selection_label,
        ],
        config={
            "run_id": args.run_id,
            "selection_label": args.selection_label,
            "manifest": result["manifest"],
            "seed": args.seed,
            "sampling_steps": args.steps,
            "sampling_draws": args.sampling_draws,
            "sampling_seed": args.sampling_seed,
            "evaluation_budget_seconds_per_point": args.budget_seconds,
            "checkpoint_sha256": result["checkpoint_sha256"],
            "submission_sha256": result["submission_sha256"],
            **result["run_config"],
        },
        mode=mode,
        dir=os.environ.get("WANDB_DIR"),
    ) as run:
        if run is None:
            raise RuntimeError("wandb.init did not return a run")
        run.define_metric("sampling_steps")
        for point in result["points"]:
            record: dict[str, Any] = {
                "sampling_steps": point["sampling_steps"],
                "runtime/evaluation_seconds": point["evaluation_seconds"],
                "runtime/denoising_example_calls": point[
                    "denoising_example_calls"
                ],
            }
            if point["status"] == "completed":
                for metric in METRIC_NAMES:
                    summary = point["score"][metric]
                    if summary["mean"] is not None:
                        record[f"score/{metric}"] = summary["mean"]
                    if summary["mc_sem"] is not None:
                        record[f"score/{metric}_mc_sem"] = summary["mc_sem"]
                    for split in SPLIT_NAMES:
                        split_summary = point["splits"][split]["metrics"][metric]
                        if split_summary["mean"] is not None:
                            record[f"sampling/{split}_{metric}"] = split_summary["mean"]
                        if split_summary["mc_sem"] is not None:
                            record[f"sampling/{split}_{metric}_mc_sem"] = split_summary[
                                "mc_sem"
                            ]
            run.log(record)

        completed = [
            point for point in result["points"] if point["status"] == "completed"
        ]
        if completed:
            best = max(
                completed,
                key=lambda point: point["score"]["strict_exact_accuracy"]["mean"],
            )
            run.summary["best/sampling_steps"] = best["sampling_steps"]
            run.summary["best/strict_exact_accuracy"] = best["score"][
                "strict_exact_accuracy"
            ]["mean"]
        run.summary["completed_points"] = len(completed)
        run.summary["timed_out"] = any(
            point["status"] == "timeout" for point in result["points"]
        )
        result["wandb_url"] = run.url
        _write_result(args.output, result)
        run.save(
            str(args.output.resolve()),
            base_path=str(args.output.resolve().parent),
            policy="now",
        )


def main() -> None:
    args = _parse_args()
    if args.sampling_draws < 2:
        raise ValueError("at least two draws are required to estimate Monte Carlo error")
    if args.budget_seconds <= 0:
        raise ValueError("--budget-seconds must be positive")
    if args.steps != sorted(set(args.steps)) or any(step <= 0 for step in args.steps):
        raise ValueError("--steps must contain unique, increasing positive integers")

    manifest = load_manifest(args.manifest)
    device = _resolve_device(manifest)
    model_spec = _make_model_spec(manifest)
    dataloaders = dict(
        make_dataloaders(replace(manifest.data, seed=args.seed), device=device)
    )
    if manifest.data.data_root is not None:
        _deny_dataset_file_access(manifest.data.data_root)

    submission = _load_submission_file(args.submission_file)
    validate_submission(submission)
    batch_size, eval_batch_size = _resolve_batch_sizes(submission, manifest)
    if (
        batch_size != manifest.data.batch_size
        or eval_batch_size != (manifest.data.eval_batch_size or manifest.data.batch_size)
    ):
        dataloaders = _with_batch_size(
            dataloaders, manifest, batch_size, eval_batch_size, args.seed
        )

    _configure_seed(args.seed, device)
    model = submission.build_model(model_spec)
    model_dtype = (
        torch.float32 if manifest.runtime.amp else getattr(torch, manifest.runtime.dtype)
    )
    model = model.to(device=device, dtype=model_dtype)
    _validate_model_interface(model, model_spec)
    model_state_elements = validate_model_state(model, manifest.model_state, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("seed") != args.seed:
        raise ValueError(
            f"checkpoint seed {checkpoint.get('seed')} does not match {args.seed}"
        )
    if checkpoint.get("model_spec") != asdict(model_spec):
        raise ValueError("checkpoint model spec does not match manifest")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    if not bool(getattr(model, "time_conditioning", False)):
        raise AssertionError("expected time-conditioned p1 model")
    if int(model.canvas_length) != 4:
        raise AssertionError("expected four-token answer canvas")
    pi = model.pi.detach().float().cpu()
    if float(pi[model.mask_id]) != 0.0:
        raise AssertionError("uniform-p1 prior must assign zero probability to MASK")
    support = pi[: model.mask_id]
    if not torch.allclose(support, torch.full_like(support, support[0])):
        raise AssertionError("p1 prior is not uniform over non-MASK symbols")
    if not math.isclose(float(support.sum()), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise AssertionError("p1 prior support does not sum to one")

    checkpoint_sha256 = _sha256(args.checkpoint)
    submission_sha256 = _sha256(args.submission_file)
    source_paired_eval = _load_json(args.source_paired_eval)
    if source_paired_eval["run_id"] != args.run_id:
        raise AssertionError("source paired-eval run id does not match")
    if source_paired_eval["checkpoint_sha256"] != checkpoint_sha256:
        raise AssertionError("checkpoint hash differs from source paired eval")
    if source_paired_eval["submission_sha256"] != submission_sha256:
        raise AssertionError("submission hash differs from source paired eval")

    result: dict[str, Any] = {
        "status": "running",
        "run_id": args.run_id,
        "selection_label": args.selection_label,
        "seed": args.seed,
        "manifest": manifest.name,
        "submission": str(args.submission_file.resolve()),
        "submission_sha256": submission_sha256,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "model_state_elements": model_state_elements,
        "canvas_length": int(model.canvas_length),
        "time_conditioning": True,
        "diffusion_endpoint": "uniform-p1",
        "sampler": "adaptive-revisable-position",
        "sampling_steps": args.steps,
        "sampling_draws": args.sampling_draws,
        "sampling_seed": args.sampling_seed,
        "paired_sampling_contract": (
            "sampler RNG reset to identical split/draw seeds at every step point"
        ),
        "inference_budget_contract": (
            "sampling_steps equals denoiser calls per generated example; draws only "
            "estimate Monte Carlo variability"
        ),
        "evaluation_budget_seconds_per_point": args.budget_seconds,
        "run_config": _load_env(args.run_config),
        "source_paired_eval": str(args.source_paired_eval.resolve()),
        "source_paired_score": source_paired_eval["score"],
        "points": [],
    }
    _write_result(args.output, result)

    for sampling_steps in args.steps:
        model.sampling_steps = sampling_steps
        _cuda_synchronize(device)
        started_at = time.monotonic()
        deadline = started_at + args.budget_seconds
        point: dict[str, Any] = {
            "sampling_steps": sampling_steps,
            "status": "completed",
            "splits": {},
            "example_draw_count": args.sampling_draws * sum(
                len(dataloaders[split].dataset) for split in SPLIT_NAMES
            ),
        }
        point["denoising_example_calls"] = (
            sampling_steps * point["example_draw_count"]
        )
        try:
            for split in SPLIT_NAMES:
                point["splits"][split] = _sampling_validation(
                    model,
                    dataloaders[split],
                    manifest,
                    device,
                    split=split,
                    draws=args.sampling_draws,
                    sampling_seed=args.sampling_seed,
                    deadline=deadline,
                    budget_seconds=args.budget_seconds,
                )
            point["score"] = _score_summary(point["splits"])
        except TimeoutError as error:
            _cuda_synchronize(device)
            point["status"] = "timeout"
            point["error"] = str(error)
            point["splits"] = {}
        point["evaluation_seconds"] = time.monotonic() - started_at
        result["points"].append(point)
        _write_result(args.output, result)
        print("SWEEP_POINT_JSON=" + json.dumps(point, sort_keys=True), flush=True)
        if point["status"] != "completed":
            break

    result["status"] = (
        "completed"
        if len(result["points"]) == len(args.steps)
        and all(point["status"] == "completed" for point in result["points"])
        else "partial_timeout"
    )
    _write_result(args.output, result)
    _log_to_wandb(args, result)
    print("SWEEP_RESULT_JSON=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
