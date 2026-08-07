#!/usr/bin/env python3
"""Run paired stochastic sampling and uniform-p1 GIDD evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

from benchmark.batches import prepare_batch
from benchmark.manifest import load_manifest
from benchmark.runner import (
    _autocast,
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


SPLIT_SEED_OFFSETS = {"train": 0, "test": 10_000, "ood": 20_000}


def _load_helper(filename: str, module_name: str):
    path = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load helper module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


ACCURACY = _load_helper("accuracy-audit-checkpoint.py", "p1_accuracy_helper")
PROPER = _load_helper("proper-eval-checkpoint.py", "p1_proper_helper")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--submission-file", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--original-result", required=True, type=Path)
    parser.add_argument("--run-config", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", default=74, type=int)
    parser.add_argument("--sampling-draws", default=8, type=int)
    parser.add_argument("--sampling-seed", default=1_117_403, type=int)
    parser.add_argument("--corruption-draws", default=8, type=int)
    parser.add_argument("--corruption-seed", default=917_403, type=int)
    parser.add_argument("--expected-canvas-length", default=4, type=int)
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


def _cuda_synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _mc_summary(values: list[float]) -> dict[str, Any]:
    return PROPER._mc_summary(values)


def _optional_mc_summary(values: list[float | None]) -> dict[str, Any]:
    observed = [float(value) for value in values if value is not None]
    if not observed:
        return {"mean": None, "mc_std": None, "mc_sem": None, "draw_values": values}
    summary = _mc_summary(observed)
    summary["draw_values"] = values
    summary["observed_draw_count"] = len(observed)
    return summary


def _summarize_sampling_draws(draws: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = (
        "official_exact_accuracy",
        "strict_exact_accuracy",
        "length_exact_accuracy",
        "normalized_edit_accuracy",
        "mean_edit_distance",
        "digit_accuracy_given_correct_length",
    )
    metrics = {
        name: _optional_mc_summary(
            [draw["metrics"][name] for draw in draws]
        )
        for name in metric_names
    }
    pooled_digit_correct = sum(
        int(draw["metrics"]["length_matched_digit_correct"]) for draw in draws
    )
    pooled_digit_count = sum(
        int(draw["metrics"]["length_matched_digit_count"]) for draw in draws
    )
    return {
        "draw_count": len(draws),
        "metrics": metrics,
        "pooled": {
            "example_draw_count": sum(
                int(draw["metrics"]["example_count"]) for draw in draws
            ),
            "official_correct": sum(
                int(draw["metrics"]["official_correct"]) for draw in draws
            ),
            "strict_correct": sum(
                int(draw["metrics"]["strict_correct"]) for draw in draws
            ),
            "length_correct": sum(
                int(draw["metrics"]["length_correct"]) for draw in draws
            ),
            "length_matched_digit_correct": pooled_digit_correct,
            "length_matched_digit_count": pooled_digit_count,
            "digit_accuracy_given_correct_length": (
                pooled_digit_correct / pooled_digit_count
                if pooled_digit_count
                else None
            ),
        },
        "draws": draws,
    }


def _sampling_validation(
    model,
    dataloader,
    manifest,
    device: torch.device,
    *,
    split: str,
    draws: int,
    sampling_seed: int,
) -> dict[str, Any]:
    draw_results: list[dict[str, Any]] = []
    for draw in range(draws):
        draw_seed = sampling_seed + SPLIT_SEED_OFFSETS[split] + draw
        _configure_seed(draw_seed, device)
        result = ACCURACY._evaluate_split(model, dataloader, manifest, device)
        result["draw"] = draw
        result["seed"] = draw_seed
        draw_results.append(result)
    return _summarize_sampling_draws(draw_results)


def _uniform_gidd_validation(
    model,
    dataloader,
    manifest,
    device: torch.device,
    *,
    token_loss,
    split: str,
    draws: int,
    corruption_seed: int,
) -> dict[str, Any]:
    loss_globals = token_loss.__globals__
    sample_time = loss_globals.get("_sample_low_discrepancy_time")
    stable_loss = loss_globals.get("_stable_constant_pi_loss")
    if not callable(sample_time) or not callable(stable_loss):
        raise TypeError("submission does not expose the reproduced GIDD helpers")
    if not callable(getattr(model, "_sample_prior", None)):
        raise TypeError("uniform-p1 model does not expose _sample_prior")

    model.eval()
    draw_records: list[dict[str, Any]] = []
    split_offset = SPLIT_SEED_OFFSETS[split]
    _cuda_synchronize(device)
    started_at = time.monotonic()

    with torch.no_grad():
        for draw in range(draws):
            draw_seed = corruption_seed + split_offset + draw
            _configure_seed(draw_seed, device)
            gidd_weighted_sum = 0.0
            example_count = 0
            all_ce_sum = 0.0
            all_correct = 0
            all_token_count = 0
            selected_ce_sum = 0.0
            selected_correct = 0
            selected_token_count = 0
            changed_ce_sum = 0.0
            changed_correct = 0
            changed_token_count = 0

            for batch in dataloader:
                input_ids, labels, attention_mask, _ = prepare_batch(batch, device)
                valid = labels != -100
                clean = model._clean_canvas(labels, valid)
                batch_size = clean.shape[0]
                time_values = sample_time(batch_size, clean.device)
                replace_with_uniform = torch.rand(
                    clean.shape, device=clean.device, dtype=torch.float32
                ) < time_values[:, None]
                uniform_draw = model._sample_prior(clean.shape, device=clean.device)
                noisy = torch.where(replace_with_uniform, uniform_draw, clean)
                with _autocast(manifest, device):
                    denoise_logits = model._denoise(
                        input_ids, attention_mask, noisy, time_values
                    )
                gidd_loss = stable_loss(
                    model, denoise_logits, clean, noisy, time_values
                )
                if not bool(torch.isfinite(gidd_loss).item()):
                    raise FloatingPointError(
                        f"non-finite uniform-p1 GIDD loss for {split} draw {draw}"
                    )
                gidd_weighted_sum += float(gidd_loss.item()) * batch_size
                example_count += batch_size

                clean_logits = model._forbid_mask(denoise_logits).float()
                flat_logits = clean_logits.reshape(-1, clean_logits.shape[-1])
                flat_clean = clean.reshape(-1)
                all_ce_sum += float(
                    F.cross_entropy(flat_logits, flat_clean, reduction="sum").item()
                )
                predictions = clean_logits.argmax(dim=-1)
                all_correct += int(predictions.eq(clean).sum().item())
                all_token_count += clean.numel()

                if bool(replace_with_uniform.any().item()):
                    selected_logits = clean_logits[replace_with_uniform]
                    selected_clean = clean[replace_with_uniform]
                    selected_ce_sum += float(
                        F.cross_entropy(
                            selected_logits, selected_clean, reduction="sum"
                        ).item()
                    )
                    selected_correct += int(
                        selected_logits.argmax(dim=-1).eq(selected_clean).sum().item()
                    )
                    selected_token_count += selected_clean.numel()

                actually_changed = noisy.ne(clean)
                if bool(actually_changed.any().item()):
                    changed_logits = clean_logits[actually_changed]
                    changed_clean = clean[actually_changed]
                    changed_ce_sum += float(
                        F.cross_entropy(
                            changed_logits, changed_clean, reduction="sum"
                        ).item()
                    )
                    changed_correct += int(
                        changed_logits.argmax(dim=-1).eq(changed_clean).sum().item()
                    )
                    changed_token_count += changed_clean.numel()

            if min(example_count, all_token_count, selected_token_count) <= 0:
                raise ValueError(f"empty uniform-p1 metric denominator for {split}")
            draw_records.append(
                {
                    "draw": draw,
                    "seed": draw_seed,
                    "gidd_loss": gidd_weighted_sum / example_count,
                    "denoise_all_cross_entropy": all_ce_sum / all_token_count,
                    "denoise_all_token_accuracy": all_correct / all_token_count,
                    "denoise_replacement_selected_cross_entropy": (
                        selected_ce_sum / selected_token_count
                    ),
                    "denoise_replacement_selected_token_accuracy": (
                        selected_correct / selected_token_count
                    ),
                    "denoise_changed_cross_entropy": (
                        changed_ce_sum / changed_token_count
                        if changed_token_count
                        else None
                    ),
                    "denoise_changed_token_accuracy": (
                        changed_correct / changed_token_count
                        if changed_token_count
                        else None
                    ),
                    "replacement_selected_token_count": selected_token_count,
                    "actually_changed_token_count": changed_token_count,
                    "example_count": example_count,
                }
            )

    _cuda_synchronize(device)
    metric_names = (
        "gidd_loss",
        "denoise_all_cross_entropy",
        "denoise_all_token_accuracy",
        "denoise_replacement_selected_cross_entropy",
        "denoise_replacement_selected_token_accuracy",
        "denoise_changed_cross_entropy",
        "denoise_changed_token_accuracy",
    )
    return {
        "draw_count": draws,
        "draws": draw_records,
        "metrics": {
            metric: _optional_mc_summary(
                [record[metric] for record in draw_records]
            )
            for metric in metric_names
        },
        "evaluation_seconds": time.monotonic() - started_at,
    }


def main() -> None:
    args = _parse_args()
    if args.sampling_draws < 2 or args.corruption_draws < 2:
        raise ValueError("at least two draws are required to estimate Monte Carlo error")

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
    if submission.token_training_loss is None:
        raise ValueError("paired p1 evaluation requires token_training_loss")
    batch_size, eval_batch_size = _resolve_batch_sizes(submission, manifest)
    if (
        batch_size != manifest.data.batch_size
        or eval_batch_size != (manifest.data.eval_batch_size or manifest.data.batch_size)
    ):
        dataloaders = _with_batch_size(
            dataloaders, manifest, batch_size, eval_batch_size, args.seed
        )
    dataloaders["train"] = ACCURACY._full_loader(
        dataloaders["train"], eval_batch_size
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
    if args.expected_canvas_length <= 0:
        raise ValueError("--expected-canvas-length must be positive")
    if (
        int(model.canvas_length) != args.expected_canvas_length
        or int(model.sampling_steps) != args.expected_canvas_length
    ):
        raise AssertionError(
            f"expected {args.expected_canvas_length}-token canvas and matching "
            "sampling steps"
        )
    pi = model.pi.detach().float().cpu()
    if float(pi[model.mask_id]) != 0.0:
        raise AssertionError("uniform-p1 prior must assign zero probability to MASK")
    support = pi[: model.mask_id]
    if not torch.allclose(support, torch.full_like(support, support[0])):
        raise AssertionError("p1 prior is not uniform over non-MASK symbols")
    if not math.isclose(float(support.sum()), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise AssertionError("p1 prior support does not sum to one")

    original = _load_json(args.original_result)
    run_config = _load_env(args.run_config)
    result: dict[str, Any] = {
        "status": "completed",
        "run_id": args.run_id,
        "seed": args.seed,
        "manifest": manifest.name,
        "submission": str(args.submission_file.resolve()),
        "submission_sha256": _sha256(args.submission_file),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "model_state_elements": model_state_elements,
        "canvas_length": int(model.canvas_length),
        "sampling_steps": int(model.sampling_steps),
        "time_conditioning": True,
        "diffusion_endpoint": "uniform-p1",
        "sampling_draws": args.sampling_draws,
        "sampling_seed": args.sampling_seed,
        "corruption_draws": args.corruption_draws,
        "corruption_seed": args.corruption_seed,
        "paired_sampling_contract": (
            "sampler RNG reset to identical split/draw seeds for every checkpoint"
        ),
        "paired_corruption_contract": (
            "uniform corruption RNG reset to identical split/draw seeds for every checkpoint"
        ),
        "run_config": run_config,
        "original_training": original["seeds"][0],
        "original_official_score": original["score"],
        "splits": {},
    }

    for split in ("train", "test", "ood"):
        result["splits"][split] = {
            "sampling_validation": _sampling_validation(
                model,
                dataloaders[split],
                manifest,
                device,
                split=split,
                draws=args.sampling_draws,
                sampling_seed=args.sampling_seed,
            ),
            "diffusion_validation": _uniform_gidd_validation(
                model,
                dataloaders[split],
                manifest,
                device,
                token_loss=submission.token_training_loss,
                split=split,
                draws=args.corruption_draws,
                corruption_seed=args.corruption_seed,
            ),
        }

    result["score"] = {
        metric: sum(
            float(
                result["splits"][split]["sampling_validation"]["metrics"][metric][
                    "mean"
                ]
            )
            for split in ("test", "ood")
        )
        / 2
        for metric in (
            "official_exact_accuracy",
            "strict_exact_accuracy",
            "length_exact_accuracy",
            "normalized_edit_accuracy",
        )
    }
    result["score"]["heldout_gidd_loss"] = sum(
        float(
            result["splits"][split]["diffusion_validation"]["metrics"][
                "gidd_loss"
            ]["mean"]
        )
        for split in ("test", "ood")
    ) / 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
