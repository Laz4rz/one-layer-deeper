#!/usr/bin/env python3
"""Evaluate one masked-p0 checkpoint and sampler across denoiser-call budgets."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from benchmark.manifest import load_manifest
from benchmark.runner import (
    _configure_seed,
    _deny_dataset_file_access,
    _evaluate,
    _load_submission_file,
    _make_model_spec,
    _resolve_batch_sizes,
    _resolve_device,
    _validate_model_interface,
    _with_batch_size,
)
from benchmark.validation import validate_model_state, validate_submission
from data import make_dataloaders


COMPLETE_SAMPLERS = frozenset(
    (
        "parallel_argmax",
        "left_to_right",
        "right_to_left",
        "adaptive",
        "ancestral",
    )
)
SUPPORTED_SAMPLERS = COMPLETE_SAMPLERS | {"legacy_adaptive"}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--sampler", required=True, choices=sorted(SUPPORTED_SAMPLERS))
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return payload


def _resolve_path(run_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else run_dir / path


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


def _full_train_loader(loader: DataLoader, batch_size: int) -> DataLoader:
    return DataLoader(
        loader.dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=loader.collate_fn,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        drop_last=False,
    )


def _commit_counts(canvas_length: int, budget: int) -> list[int]:
    if not 1 <= budget <= canvas_length:
        raise ValueError(
            "ordered/adaptive masked samplers require a denoiser-call budget "
            f"in [1, {canvas_length}], got {budget}"
        )
    counts = []
    resolved = 0
    for call_index in range(1, budget + 1):
        target = math.ceil(call_index * canvas_length / budget)
        counts.append(target - resolved)
        resolved = target
    if sum(counts) != canvas_length or any(count <= 0 for count in counts):
        raise AssertionError(f"invalid commitment schedule: {counts}")
    return counts


def _clean_probabilities(
    model,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
    canvas: torch.Tensor,
    time_value: torch.Tensor,
    counter: dict[str, int],
) -> torch.Tensor:
    counter["denoiser_calls"] += 1
    logits = model._forbid_mask(
        model._denoise(prompt, prompt_mask, canvas, time_value)
    )
    return logits.float().softmax(dim=-1)


def _assert_complete(model, canvas: torch.Tensor, sampler: str) -> None:
    if bool(canvas.eq(model.mask_id).any()):
        raise RuntimeError(f"{sampler} returned an incomplete masked canvas")


def _sample_categorical(probabilities: torch.Tensor) -> torch.Tensor:
    flat = probabilities.reshape(-1, probabilities.shape[-1])
    sampled = torch.multinomial(flat, num_samples=1)
    return sampled.reshape(probabilities.shape[:-1])


def _ancestral_step(
    model,
    canvas: torch.Tensor,
    clean_probabilities: torch.Tensor,
    time_t: torch.Tensor,
    time_s: torch.Tensor,
) -> torch.Tensor:
    """PDiff constant-pi posterior q(z_s | z_t, x_0), specialized to p0."""

    pi = model.pi.to(
        device=clean_probabilities.device,
        dtype=clean_probabilities.dtype,
    )
    t = time_t[:, None, None]
    s = time_s[:, None, None]
    q_s = clean_probabilities * (1 - s) + s * pi[None, None, :]
    q_t = clean_probabilities * (1 - t) + t * pi[None, None, :]
    q_zt = q_t.gather(-1, canvas.unsqueeze(-1)).clamp_min(
        torch.finfo(q_t.dtype).tiny
    )

    alpha_ts = (1 - time_t) / (1 - time_s)
    beta_ts = time_t - alpha_ts * time_s
    beta_pi_ts = beta_ts[:, None] * pi[None, :]
    beta_at_zt = beta_pi_ts.unsqueeze(1).expand(
        -1, canvas.shape[1], -1
    ).gather(-1, canvas.unsqueeze(-1))
    q_ts = (
        alpha_ts[:, None, None]
        * F.one_hot(canvas, num_classes=clean_probabilities.shape[-1]).to(
            clean_probabilities.dtype
        )
        + beta_at_zt
    )

    posterior = (q_ts * q_s / q_zt).clamp_min(0)
    denominator = posterior.sum(dim=-1, keepdim=True)
    if bool((denominator <= 0).any()):
        raise FloatingPointError("ancestral posterior has zero total probability")
    posterior = posterior / denominator
    return _sample_categorical(posterior)


def _build_sampler_method(
    sampler: str,
    budget: int,
    epsilon: float,
    counter: dict[str, int],
):
    if sampler == "parallel_argmax" and budget != 1:
        raise ValueError("parallel_argmax has exactly one denoiser call")

    def sample(model, prompt: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
        batch_size = prompt.shape[0]
        canvas_length = int(model.canvas_length)
        started_calls = counter["denoiser_calls"]
        canvas = torch.full(
            (batch_size, canvas_length),
            model.mask_id,
            device=prompt.device,
            dtype=torch.long,
        )

        if sampler == "parallel_argmax":
            time_t = torch.full(
                (batch_size,),
                1 - epsilon,
                device=prompt.device,
                dtype=torch.float32,
            )
            probabilities = _clean_probabilities(
                model, prompt, prompt_mask, canvas, time_t, counter
            )
            canvas = probabilities.argmax(dim=-1)

        elif sampler == "ancestral":
            if budget < 1:
                raise ValueError("ancestral budget must be positive")
            # End at s=0 so the final posterior has no residual MASK mass.
            timesteps = torch.linspace(
                1 - epsilon,
                0,
                budget + 1,
                device=prompt.device,
                dtype=torch.float32,
            )
            for call_index in range(budget):
                time_t = timesteps[call_index].expand(batch_size)
                time_s = timesteps[call_index + 1].expand(batch_size)
                probabilities = _clean_probabilities(
                    model, prompt, prompt_mask, canvas, time_t, counter
                )
                canvas = _ancestral_step(
                    model, canvas, probabilities, time_t, time_s
                )

        else:
            if sampler == "legacy_adaptive":
                if not 1 <= budget <= canvas_length:
                    raise ValueError(
                        f"legacy_adaptive budget must be in [1, {canvas_length}]"
                    )
                commit_counts = [1] * budget
            else:
                commit_counts = _commit_counts(canvas_length, budget)

            timesteps = torch.linspace(
                1 - epsilon,
                epsilon,
                budget + 1,
                device=prompt.device,
                dtype=torch.float32,
            )
            positions = torch.arange(canvas_length, device=prompt.device)[None, :]
            for call_index, commit_count in enumerate(commit_counts):
                time_t = timesteps[call_index].expand(batch_size)
                probabilities = _clean_probabilities(
                    model, prompt, prompt_mask, canvas, time_t, counter
                )
                predicted = probabilities.argmax(dim=-1)
                unresolved = canvas.eq(model.mask_id)

                if sampler in ("adaptive", "legacy_adaptive"):
                    confidence = probabilities.max(dim=-1).values.masked_fill(
                        ~unresolved, -torch.inf
                    )
                    selected_indices = confidence.topk(
                        commit_count, dim=-1
                    ).indices
                    selected = torch.zeros_like(unresolved)
                    selected.scatter_(1, selected_indices, True)
                else:
                    order = (
                        positions
                        if sampler == "left_to_right"
                        else positions.flip(-1)
                    ).expand(batch_size, -1)
                    unresolved_in_order = unresolved.gather(1, order)
                    ranks = unresolved_in_order.cumsum(dim=-1)
                    selected_in_order = unresolved_in_order & (
                        ranks <= commit_count
                    )
                    selected = torch.zeros_like(unresolved)
                    selected.scatter_(1, order, selected_in_order)

                canvas = torch.where(selected, predicted, canvas)

        actual_calls = counter["denoiser_calls"] - started_calls
        if actual_calls != budget:
            raise AssertionError(
                f"{sampler} requested {budget} calls but used {actual_calls}"
            )
        if sampler in COMPLETE_SAMPLERS:
            _assert_complete(model, canvas, sampler)
        return canvas

    return sample


def _find_checkpoint(config: dict[str, Any], checkpoint_id: str) -> dict[str, Any]:
    matches = [
        item for item in config.get("checkpoints", []) if item.get("id") == checkpoint_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one checkpoint with id={checkpoint_id!r}, found {len(matches)}"
        )
    return matches[0]


def _sampler_budgets(config: dict[str, Any], sampler: str) -> list[int]:
    sampler_config = config.get("samplers", {}).get(sampler)
    if not isinstance(sampler_config, dict):
        raise ValueError(f"missing sampler config for {sampler!r}")
    budgets = sampler_config.get("budgets")
    if (
        not isinstance(budgets, list)
        or not budgets
        or any(not isinstance(value, int) or value < 1 for value in budgets)
        or budgets != sorted(set(budgets))
    ):
        raise ValueError(f"invalid budgets for {sampler!r}: {budgets!r}")
    return budgets


def _log_to_wandb(
    args: argparse.Namespace,
    config: dict[str, Any],
    checkpoint_config: dict[str, Any],
    result: dict[str, Any],
) -> str | None:
    mode = os.environ.get("WANDB_MODE", "disabled")
    if mode == "disabled":
        return None

    import wandb

    project = os.environ.get("WANDB_PROJECT", "one-layer-deeper")
    entity = os.environ.get("WANDB_ENTITY") or None
    group = os.environ.get("WANDB_RUN_GROUP", args.run_dir.name)
    run_name = f"{group}-{args.checkpoint_id}-{args.sampler}"
    split_names = [
        split
        for group_config in config["split_groups"]
        for split in group_config["splits"]
    ]

    with wandb.init(
        project=project,
        entity=entity,
        group=group,
        name=run_name,
        job_type="masked-checkpoint-sampler-sweep",
        tags=["masked-p0", args.checkpoint_id, args.sampler, "sampler-sweep"],
        config={
            "checkpoint_id": args.checkpoint_id,
            "sampler": args.sampler,
            "budgets": result["budgets"],
            "budget_unit": "denoiser_calls_per_example",
            "seed": result["seed"],
            "checkpoint_sha256": result["checkpoint_sha256"],
            "manifest": result["manifest"],
            "model_state_elements": result["model_state_elements"],
            "split_groups": config["split_groups"],
            "checkpoint_metadata": checkpoint_config.get("metadata", {}),
            "single_seed": True,
        },
        mode=mode,
        dir=os.environ.get("WANDB_DIR"),
    ) as run:
        if run is None:
            raise RuntimeError("wandb.init did not return a run")
        run.define_metric("denoiser_calls")
        for split in split_names:
            run.define_metric(
                f"score/{split}_exact_accuracy", step_metric="denoiser_calls"
            )
        run.define_metric(
            "score/mean_exact_accuracy", step_metric="denoiser_calls"
        )
        run.define_metric(
            "runtime/evaluation_seconds", step_metric="denoiser_calls"
        )

        for point in result["points"]:
            record: dict[str, Any] = {
                "denoiser_calls": point["denoiser_calls"],
                "runtime/evaluation_seconds": point["evaluation_seconds"],
                "runtime/denoiser_calls_total": point["denoiser_calls_total"],
                "status": point["status"],
            }
            for split, metrics in point["splits"].items():
                record[f"score/{split}_exact_accuracy"] = metrics[
                    "exact_accuracy"
                ]
            if point.get("mean_exact_accuracy") is not None:
                record["score/mean_exact_accuracy"] = point[
                    "mean_exact_accuracy"
                ]
            run.log(record)

        completed = [
            point
            for point in result["points"]
            if point.get("mean_exact_accuracy") is not None
        ]
        if completed:
            best = max(completed, key=lambda point: point["mean_exact_accuracy"])
            run.summary["best/denoiser_calls"] = best["denoiser_calls"]
            run.summary["best/mean_exact_accuracy"] = best[
                "mean_exact_accuracy"
            ]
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
    args.run_dir = args.run_dir.resolve()
    config = _load_json(args.config)
    checkpoint_config = _find_checkpoint(config, args.checkpoint_id)
    if args.sampler not in checkpoint_config.get("samplers", []):
        raise ValueError(
            f"sampler {args.sampler!r} is not enabled for {args.checkpoint_id!r}"
        )
    budgets = _sampler_budgets(config, args.sampler)
    epsilon = float(config.get("epsilon", 1e-4))
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be in (0, 1)")
    seed = int(config["seed"])

    manifest_path = _resolve_path(args.run_dir, config["manifest"])
    submission_path = _resolve_path(
        args.run_dir, checkpoint_config["submission_file"]
    )
    checkpoint_path = _resolve_path(args.run_dir, checkpoint_config["checkpoint"])
    manifest = load_manifest(manifest_path)
    device = _resolve_device(manifest)
    model_spec = _make_model_spec(manifest)
    dataloaders = dict(
        make_dataloaders(replace(manifest.data, seed=seed), device=device)
    )
    if manifest.data.data_root is not None:
        _deny_dataset_file_access(manifest.data.data_root)

    submission = _load_submission_file(submission_path)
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
            seed,
        )
    dataloaders["train"] = _full_train_loader(
        dataloaders["train"], eval_batch_size
    )

    _configure_seed(seed, device)
    model = submission.build_model(model_spec)
    model_dtype = (
        torch.float32
        if manifest.runtime.amp
        else getattr(torch, manifest.runtime.dtype)
    )
    model = model.to(device=device, dtype=model_dtype)
    _validate_model_interface(model, model_spec)
    model_state_elements = validate_model_state(
        model, manifest.model_state, device
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("seed") != seed:
        raise ValueError(
            f"checkpoint seed {checkpoint.get('seed')} does not match {seed}"
        )
    if checkpoint.get("model_spec") != asdict(model_spec):
        raise ValueError("checkpoint model spec does not match the manifest")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    pi = model.pi.detach().float()
    expected_pi = torch.zeros_like(pi)
    expected_pi[int(model.mask_id)] = 1
    if not torch.equal(pi.cpu(), expected_pi.cpu()):
        raise ValueError("masked sampler harness requires the absorbing p0 prior")

    split_groups = config.get("split_groups")
    if not isinstance(split_groups, list) or not split_groups:
        raise ValueError("config requires non-empty split_groups")
    for group_config in split_groups:
        timeout = float(group_config["timeout_seconds"])
        if timeout <= 0:
            raise ValueError("split-group timeout_seconds must be positive")
        for split in group_config["splits"]:
            if split not in dataloaders:
                raise ValueError(f"unknown evaluation split {split!r}")

    score_splits = list(config.get("score_splits", ("test", "ood")))
    result: dict[str, Any] = {
        "status": "running",
        "checkpoint_id": args.checkpoint_id,
        "sampler": args.sampler,
        "budgets": budgets,
        "budget_unit": "denoiser_calls_per_example",
        "seed": seed,
        "single_seed": True,
        "manifest": manifest.name,
        "submission": str(submission_path.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "model_state_elements": model_state_elements,
        "canvas_length": int(model.canvas_length),
        "time_conditioning": bool(getattr(model, "time_conditioning", False)),
        "split_groups": split_groups,
        "score_splits": score_splits,
        "points": [],
    }
    _write_result(args.output, result)

    original_sampler = model._adaptive_sample
    stop_after_timeout = False
    for budget in budgets:
        if stop_after_timeout:
            result["points"].append(
                {
                    "denoiser_calls": budget,
                    "status": "skipped_after_timeout",
                    "splits": {},
                    "evaluation_seconds": 0.0,
                    "denoiser_calls_total": 0,
                }
            )
            _write_result(args.output, result)
            continue

        counter = {"denoiser_calls": 0}
        model._adaptive_sample = MethodType(
            _build_sampler_method(args.sampler, budget, epsilon, counter),
            model,
        )
        point: dict[str, Any] = {
            "denoiser_calls": budget,
            "status": "completed",
            "splits": {},
            "groups": {},
        }
        point_started_at = time.monotonic()

        for group_config in split_groups:
            group_name = str(group_config["name"])
            timeout = float(group_config["timeout_seconds"])
            _cuda_synchronize(device)
            group_started_at = time.monotonic()
            deadline = group_started_at + timeout
            group_result: dict[str, Any] = {
                "status": "completed",
                "timeout_seconds": timeout,
                "splits": list(group_config["splits"]),
            }
            try:
                for split in group_config["splits"]:
                    _configure_seed(seed, device)
                    calls_before = counter["denoiser_calls"]
                    metrics = _evaluate(
                        model,
                        dataloaders[split],
                        manifest,
                        device,
                        deadline=deadline,
                        budget_seconds=timeout,
                    )
                    expected_calls = budget * len(dataloaders[split])
                    actual_calls = counter["denoiser_calls"] - calls_before
                    if actual_calls != expected_calls:
                        raise AssertionError(
                            f"split {split!r} used {actual_calls} denoiser calls; "
                            f"expected {expected_calls}"
                        )
                    point["splits"][split] = metrics
            except TimeoutError as error:
                group_result["status"] = "timeout"
                group_result["error"] = str(error)
                point["status"] = "timeout"
                if bool(group_config.get("stop_sampler_on_timeout", False)):
                    stop_after_timeout = True
            _cuda_synchronize(device)
            group_result["evaluation_seconds"] = (
                time.monotonic() - group_started_at
            )
            point["groups"][group_name] = group_result

        point["evaluation_seconds"] = time.monotonic() - point_started_at
        point["denoiser_calls_total"] = counter["denoiser_calls"]
        if all(split in point["splits"] for split in score_splits):
            point["mean_exact_accuracy"] = statistics.fmean(
                point["splits"][split]["exact_accuracy"]
                for split in score_splits
            )
        result["points"].append(point)
        _write_result(args.output, result)
        print("SAMPLER_POINT_JSON=" + json.dumps(point, sort_keys=True), flush=True)

    model._adaptive_sample = original_sampler
    result["status"] = "completed"
    _write_result(args.output, result)
    try:
        _log_to_wandb(args, config, checkpoint_config, result)
    except Exception as error:
        result["wandb_error"] = f"{type(error).__name__}: {error}"
        _write_result(args.output, result)
        print(f"W&B logging failed: {error}", flush=True)
    print("SAMPLER_RESULT_JSON=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
