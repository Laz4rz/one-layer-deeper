#!/usr/bin/env python3
"""Run deterministic diffusion and decoding evaluation for one checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--submission-file", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--original-result", type=Path)
    parser.add_argument("--run-config", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", default=74, type=int)
    parser.add_argument("--sampling-draws", default=1, type=int)
    parser.add_argument("--sampling-seed", default=1_117_403, type=int)
    parser.add_argument("--draws", default=8, type=int)
    parser.add_argument("--corruption-seed", default=917_403, type=int)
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


def _full_loader(loader: DataLoader, batch_size: int) -> DataLoader:
    return DataLoader(
        loader.dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=loader.collate_fn,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        drop_last=False,
    )


def _cuda_synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _frequencies(counter: Counter[tuple[int, ...]]) -> list[dict[str, Any]]:
    return [
        {"tokens": list(tokens), "count": count}
        for tokens, count in sorted(
            counter.items(), key=lambda item: (-item[1], item[0])
        )
    ]


def _levenshtein(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_token in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_token in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_token != right_token),
                )
            )
        previous = current
    return previous[-1]


def _sample_metrics(model, dataloader, manifest, device: torch.device) -> dict:
    model.eval()
    raw_outputs: Counter[tuple[int, ...]] = Counter()
    target_outputs: Counter[tuple[int, ...]] = Counter()
    eos_positions: Counter[str] = Counter()
    decoded_lengths: Counter[int] = Counter()
    target_lengths: Counter[int] = Counter()
    official_correct = 0
    strict_correct = 0
    suffix_only_correct = 0
    length_correct = 0
    edit_accuracy_sum = 0.0
    edit_distance_sum = 0
    length_matched_digit_correct = 0
    length_matched_digit_count = 0
    canvas_exact = 0
    canvas_token_correct = 0
    canvas_token_count = 0
    mask_tokens = 0
    invalid_before_eos = 0
    correct_written = 0
    wrong_written = 0
    unwritten = 0
    adapter_loss_sum = 0.0
    target_token_count = 0
    example_count = 0
    records: list[dict[str, Any]] = []

    _cuda_synchronize(device)
    started_at = time.monotonic()
    with torch.no_grad():
        for batch in dataloader:
            input_ids, labels, attention_mask, target_positions = prepare_batch(
                batch, device
            )
            if target_positions is None:
                raise ValueError("proper eval requires separate output fields")
            valid = labels != -100
            with _autocast(manifest, device):
                sampled, generation_mask = model._adaptive_sample(
                    input_ids, attention_mask
                )
                logits = model._sampled_tokens_to_logits(
                    sampled, generation_mask, input_ids, attention_mask
                )
            extracted = model.extract_answer_tokens(sampled, generation_mask)

            batch_indices = torch.arange(logits.shape[0], device=device)[:, None]
            token_logits = logits[
                batch_indices, target_positions.clamp_min(0)
            ].float()
            predictions = token_logits.argmax(dim=-1)
            exact_rows = ((predictions == labels) | ~valid).all(dim=1)
            selected_logits = token_logits[valid]
            selected_labels = labels[valid]
            adapter_loss_sum += float(
                F.cross_entropy(
                    selected_logits, selected_labels, reduction="sum"
                ).item()
            )
            target_token_count += int(valid.sum().item())

            written = token_logits.abs().sum(dim=-1).gt(0) & valid
            correct = predictions.eq(labels) & valid
            correct_written += int((written & correct).sum().item())
            wrong_written += int((written & ~correct).sum().item())
            unwritten += int((~written & valid).sum().item())

            clean_sequence, _, _, _ = model._clean_sequence(
                input_ids, attention_mask, labels, valid
            )
            canvas_exact += int(sampled.eq(clean_sequence).all(dim=1).sum().item())
            canvas_token_correct += int(
                (sampled.eq(clean_sequence) & generation_mask).sum().item()
            )
            canvas_token_count += int(generation_mask.sum().item())
            mask_tokens += int(
                (sampled.eq(model.mask_id) & generation_mask).sum().item()
            )

            for row in range(sampled.shape[0]):
                canvas = tuple(
                    int(token)
                    for token in sampled[row][generation_mask[row]].tolist()
                )
                eos_indices = [
                    index for index, token in enumerate(canvas) if token == model.eos_id
                ]
                first_eos = eos_indices[0] if eos_indices else len(canvas)
                eos_positions[str(first_eos) if eos_indices else "none"] += 1
                raw = tuple(extracted[row])
                decoded_lengths[len(raw)] += 1
                invalid = sum(
                    token < 0 or token >= model.external_vocab_size for token in raw
                )
                invalid_before_eos += invalid
                target = tuple(int(token) for token in labels[row][valid[row]].tolist())
                target_lengths[len(target)] += 1
                target_outputs[target] += 1
                raw_outputs[raw] += 1
                strict = invalid == 0 and raw == target
                same_length = len(raw) == len(target)
                edit_distance = _levenshtein(raw, target)
                edit_accuracy = 1 - edit_distance / max(len(raw), len(target))
                official = bool(exact_rows[row].item())
                official_correct += int(official)
                strict_correct += int(strict)
                suffix_only_correct += int(official and not strict)
                length_correct += int(same_length)
                edit_accuracy_sum += edit_accuracy
                edit_distance_sum += edit_distance
                if same_length:
                    length_matched_digit_correct += sum(
                        predicted == expected
                        for predicted, expected in zip(raw, target, strict=True)
                    )
                    length_matched_digit_count += len(target)
                records.append(
                    {
                        "index": example_count,
                        "target_tokens": list(target),
                        "prediction_tokens": list(raw),
                        "sampled_canvas": list(canvas),
                        "official_exact": official,
                        "strict_exact": strict,
                        "length_exact": same_length,
                        "edit_distance": edit_distance,
                        "normalized_edit_accuracy": edit_accuracy,
                        "invalid_tokens_before_eos": invalid,
                    }
                )
                example_count += 1

    _cuda_synchronize(device)
    elapsed = time.monotonic() - started_at
    if example_count == 0 or target_token_count == 0:
        raise ValueError("sampled split contains no labeled examples")
    return {
        "example_count": example_count,
        "target_token_count": target_token_count,
        "official_correct": official_correct,
        "official_exact_accuracy": official_correct / example_count,
        "strict_correct": strict_correct,
        "strict_exact_accuracy": strict_correct / example_count,
        "suffix_only_correct": suffix_only_correct,
        "length_correct": length_correct,
        "length_exact_accuracy": length_correct / example_count,
        "normalized_edit_accuracy": edit_accuracy_sum / example_count,
        "mean_edit_distance": edit_distance_sum / example_count,
        "length_matched_digit_correct": length_matched_digit_correct,
        "length_matched_digit_count": length_matched_digit_count,
        "digit_accuracy_given_correct_length": (
            length_matched_digit_correct / length_matched_digit_count
            if length_matched_digit_count
            else None
        ),
        "adapter_cross_entropy": adapter_loss_sum / target_token_count,
        "adapter_token_categories": {
            "correct_written": correct_written,
            "wrong_written": wrong_written,
            "unwritten": unwritten,
        },
        "canvas_exact": canvas_exact,
        "canvas_exact_accuracy": canvas_exact / example_count,
        "canvas_token_accuracy": canvas_token_correct / canvas_token_count,
        "mask_tokens_after_sampling": mask_tokens,
        "invalid_tokens_before_eos": invalid_before_eos,
        "unique_raw_outputs": len(raw_outputs),
        "raw_output_frequencies": _frequencies(raw_outputs),
        "target_frequencies": _frequencies(target_outputs),
        "records": records,
        "eos_position_counts": dict(sorted(eos_positions.items())),
        "decoded_length_counts": {
            str(length): count for length, count in sorted(decoded_lengths.items())
        },
        "target_length_counts": {
            str(length): count for length, count in sorted(target_lengths.items())
        },
        "sampling_seconds": elapsed,
    }


def _mc_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("cannot summarize an empty metric")
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "mean": statistics.fmean(values),
        "mc_std": std,
        "mc_sem": std / math.sqrt(len(values)),
        "draw_values": values,
    }


def _optional_mc_summary(values: list[float | None]) -> dict[str, Any]:
    observed = [float(value) for value in values if value is not None]
    if not observed:
        return {
            "mean": None,
            "mc_std": None,
            "mc_sem": None,
            "draw_values": values,
        }
    summary = _mc_summary(observed)
    summary["draw_values"] = values
    summary["observed_draw_count"] = len(observed)
    return summary


def _sampling_metrics(
    model,
    dataloader,
    manifest,
    device: torch.device,
    *,
    split: str,
    draws: int,
    sampling_seed: int,
) -> dict[str, Any]:
    draw_records: list[dict[str, Any]] = []
    for draw in range(draws):
        draw_seed = sampling_seed + SPLIT_SEED_OFFSETS[split] + draw
        _configure_seed(draw_seed, device)
        metrics = _sample_metrics(model, dataloader, manifest, device)
        metrics["draw"] = draw
        metrics["seed"] = draw_seed
        draw_records.append(metrics)

    metric_names = (
        "official_exact_accuracy",
        "strict_exact_accuracy",
        "length_exact_accuracy",
        "normalized_edit_accuracy",
        "mean_edit_distance",
        "digit_accuracy_given_correct_length",
    )
    return {
        "draw_count": draws,
        "metrics": {
            metric: _optional_mc_summary(
                [record[metric] for record in draw_records]
            )
            for metric in metric_names
        },
        "pooled": {
            "example_draw_count": sum(
                int(record["example_count"]) for record in draw_records
            ),
            "official_correct": sum(
                int(record["official_correct"]) for record in draw_records
            ),
            "strict_correct": sum(
                int(record["strict_correct"]) for record in draw_records
            ),
            "length_correct": sum(
                int(record["length_correct"]) for record in draw_records
            ),
        },
        "draws": draw_records,
    }


def _diffusion_metrics(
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
        raise TypeError(
            "submission token loss does not expose the reproduced GIDD helpers"
        )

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
            masked_ce_sum = 0.0
            masked_correct = 0
            masked_token_count = 0
            answer_eos_ce_sum = 0.0
            answer_eos_correct = 0
            answer_eos_token_count = 0
            pad_ce_sum = 0.0
            pad_correct = 0
            pad_token_count = 0
            corrupted_answer_eos_ce_sum = 0.0
            corrupted_answer_eos_correct = 0
            corrupted_answer_eos_token_count = 0
            corrupted_pad_ce_sum = 0.0
            corrupted_pad_correct = 0
            corrupted_pad_token_count = 0

            for batch in dataloader:
                input_ids, labels, attention_mask, _ = prepare_batch(batch, device)
                valid = labels != -100
                clean, packed_attention, generation_mask, loss_mask = (
                    model._clean_sequence(
                        input_ids,
                        attention_mask,
                        labels,
                        valid,
                    )
                )
                batch_size = clean.shape[0]
                time_values = sample_time(batch_size, clean.device)
                replace = generation_mask & (torch.rand(
                    clean.shape,
                    device=clean.device,
                    dtype=torch.float32,
                ) < time_values[:, None])
                if float(model.pi[model.mask_id].item()) == 1.0:
                    noisy = torch.where(replace, model.mask_id, clean)
                else:
                    noisy = torch.where(
                        replace,
                        model._sample_prior(clean.shape, clean.device),
                        clean,
                    )
                with _autocast(manifest, device):
                    denoise_logits = model._denoise_sequence(
                        noisy, packed_attention, time_values
                    )
                gidd_loss = stable_loss(
                    model,
                    denoise_logits,
                    clean,
                    noisy,
                    time_values,
                    loss_mask,
                )
                if not bool(torch.isfinite(gidd_loss).item()):
                    raise FloatingPointError(
                        f"non-finite GIDD validation loss for {split} draw {draw}"
                    )
                gidd_weighted_sum += float(gidd_loss.item()) * batch_size
                example_count += batch_size

                clean_logits = model._forbid_mask(denoise_logits).float()
                flat_logits = clean_logits[loss_mask]
                flat_clean = clean[loss_mask]
                all_ce_sum += float(
                    F.cross_entropy(
                        flat_logits, flat_clean, reduction="sum"
                    ).item()
                )
                predictions = flat_logits.argmax(dim=-1)
                all_correct += int(predictions.eq(flat_clean).sum().item())
                all_token_count += flat_clean.numel()

                answer_eos_targets = loss_mask & clean.ne(model.pad_id)
                answer_eos_logits = clean_logits[answer_eos_targets]
                answer_eos_clean = clean[answer_eos_targets]
                answer_eos_ce_sum += float(
                    F.cross_entropy(
                        answer_eos_logits,
                        answer_eos_clean,
                        reduction="sum",
                    ).item()
                )
                answer_eos_correct += int(
                    answer_eos_logits.argmax(dim=-1).eq(answer_eos_clean).sum().item()
                )
                answer_eos_token_count += answer_eos_clean.numel()

                pad_targets = loss_mask & clean.eq(model.pad_id)
                if bool(pad_targets.any().item()):
                    pad_logits = clean_logits[pad_targets]
                    pad_clean = clean[pad_targets]
                    pad_ce_sum += float(
                        F.cross_entropy(
                            pad_logits,
                            pad_clean,
                            reduction="sum",
                        ).item()
                    )
                    pad_correct += int(
                        pad_logits.argmax(dim=-1).eq(pad_clean).sum().item()
                    )
                    pad_token_count += pad_clean.numel()

                corrupted_targets = replace & loss_mask
                if bool(corrupted_targets.any().item()):
                    masked_logits = clean_logits[corrupted_targets]
                    masked_clean = clean[corrupted_targets]
                    masked_ce_sum += float(
                        F.cross_entropy(
                            masked_logits, masked_clean, reduction="sum"
                        ).item()
                    )
                    masked_correct += int(
                        masked_logits.argmax(dim=-1).eq(masked_clean).sum().item()
                    )
                    masked_token_count += masked_clean.numel()

                corrupted_answer_eos = replace & answer_eos_targets
                if bool(corrupted_answer_eos.any().item()):
                    category_logits = clean_logits[corrupted_answer_eos]
                    category_clean = clean[corrupted_answer_eos]
                    corrupted_answer_eos_ce_sum += float(
                        F.cross_entropy(
                            category_logits,
                            category_clean,
                            reduction="sum",
                        ).item()
                    )
                    corrupted_answer_eos_correct += int(
                        category_logits.argmax(dim=-1).eq(category_clean).sum().item()
                    )
                    corrupted_answer_eos_token_count += category_clean.numel()

                corrupted_pad = replace & pad_targets
                if bool(corrupted_pad.any().item()):
                    category_logits = clean_logits[corrupted_pad]
                    category_clean = clean[corrupted_pad]
                    corrupted_pad_ce_sum += float(
                        F.cross_entropy(
                            category_logits,
                            category_clean,
                            reduction="sum",
                        ).item()
                    )
                    corrupted_pad_correct += int(
                        category_logits.argmax(dim=-1).eq(category_clean).sum().item()
                    )
                    corrupted_pad_token_count += category_clean.numel()

            if (
                example_count == 0
                or all_token_count == 0
                or masked_token_count == 0
                or answer_eos_token_count == 0
                or pad_token_count == 0
                or corrupted_answer_eos_token_count == 0
                or corrupted_pad_token_count == 0
            ):
                raise ValueError(f"empty diffusion metric denominator for {split}")
            draw_records.append(
                {
                    "draw": draw,
                    "seed": draw_seed,
                    "gidd_loss": gidd_weighted_sum / example_count,
                    "denoise_all_cross_entropy": all_ce_sum / all_token_count,
                    "denoise_all_token_accuracy": all_correct / all_token_count,
                    "denoise_masked_cross_entropy": (
                        masked_ce_sum / masked_token_count
                    ),
                    "denoise_masked_token_accuracy": (
                        masked_correct / masked_token_count
                    ),
                    "masked_token_count": masked_token_count,
                    "denoise_answer_eos_cross_entropy": (
                        answer_eos_ce_sum / answer_eos_token_count
                    ),
                    "denoise_answer_eos_token_accuracy": (
                        answer_eos_correct / answer_eos_token_count
                    ),
                    "answer_eos_token_count": answer_eos_token_count,
                    "denoise_pad_cross_entropy": pad_ce_sum / pad_token_count,
                    "denoise_pad_token_accuracy": pad_correct / pad_token_count,
                    "pad_token_count": pad_token_count,
                    "denoise_corrupted_answer_eos_cross_entropy": (
                        corrupted_answer_eos_ce_sum
                        / corrupted_answer_eos_token_count
                    ),
                    "denoise_corrupted_answer_eos_token_accuracy": (
                        corrupted_answer_eos_correct
                        / corrupted_answer_eos_token_count
                    ),
                    "corrupted_answer_eos_token_count": (
                        corrupted_answer_eos_token_count
                    ),
                    "denoise_corrupted_pad_cross_entropy": (
                        corrupted_pad_ce_sum / corrupted_pad_token_count
                    ),
                    "denoise_corrupted_pad_token_accuracy": (
                        corrupted_pad_correct / corrupted_pad_token_count
                    ),
                    "corrupted_pad_token_count": corrupted_pad_token_count,
                    "example_count": example_count,
                }
            )

    _cuda_synchronize(device)
    elapsed = time.monotonic() - started_at
    metric_names = (
        "gidd_loss",
        "denoise_all_cross_entropy",
        "denoise_all_token_accuracy",
        "denoise_masked_cross_entropy",
        "denoise_masked_token_accuracy",
        "denoise_answer_eos_cross_entropy",
        "denoise_answer_eos_token_accuracy",
        "denoise_pad_cross_entropy",
        "denoise_pad_token_accuracy",
        "denoise_corrupted_answer_eos_cross_entropy",
        "denoise_corrupted_answer_eos_token_accuracy",
        "denoise_corrupted_pad_cross_entropy",
        "denoise_corrupted_pad_token_accuracy",
    )
    return {
        "draw_count": draws,
        "draws": draw_records,
        "metrics": {
            metric: _mc_summary(
                [float(record[metric]) for record in draw_records]
            )
            for metric in metric_names
        },
        "evaluation_seconds": elapsed,
    }


def _expected_official_counts(original: dict[str, Any]) -> dict[str, int | None]:
    seed_result = original["seeds"][0]
    train = seed_result.get("train_diagnostic")
    return {
        "train": train.get("correct_examples") if isinstance(train, dict) else None,
        "test": seed_result["evaluation"]["test"]["correct_examples"],
        "ood": seed_result["evaluation"]["ood"]["correct_examples"],
    }


def main() -> None:
    args = _parse_args()
    if args.sampling_draws < 1:
        raise ValueError("--sampling-draws must be positive")
    if args.draws < 2:
        raise ValueError("--draws must be at least two to estimate Monte Carlo error")

    manifest = load_manifest(args.manifest)
    device = _resolve_device(manifest)
    model_spec = _make_model_spec(manifest)
    dataloaders = dict(
        make_dataloaders(
            replace(manifest.data, seed=args.seed),
            device=device,
        )
    )
    if manifest.data.data_root is not None:
        _deny_dataset_file_access(manifest.data.data_root)

    submission = _load_submission_file(args.submission_file)
    validate_submission(submission)
    if submission.token_training_loss is None:
        raise ValueError("proper diffusion eval requires token_training_loss")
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
    dataloaders["train"] = _full_loader(dataloaders["train"], eval_batch_size)

    _configure_seed(args.seed, device)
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

    # These checkpoints are generated locally by the benchmark runner and may
    # include optimizer plus NumPy/Python RNG state for future resume work.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("seed") != args.seed:
        raise ValueError(
            f"checkpoint seed {checkpoint.get('seed')} does not match {args.seed}"
        )
    if checkpoint.get("model_spec") != asdict(model_spec):
        raise ValueError("checkpoint model spec does not match manifest")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    original = (
        _load_json(args.original_result)
        if args.original_result is not None
        else None
    )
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
        "model_length": int(model.model_length),
        "sampling_steps": int(model.sampling_steps),
        "sampling_draws": args.sampling_draws,
        "sampling_seed": args.sampling_seed,
        "validation_draws": args.draws,
        "corruption_seed": args.corruption_seed,
        "paired_corruption_contract": (
            "same split/draw seeds, batch order, and eval batch size across cells"
        ),
        "paired_sampling_contract": (
            "same split/draw seeds, batch order, and eval batch size across cells"
        ),
        "run_config": run_config,
        "original_training": (
            original["seeds"][0] if original is not None else None
        ),
        "splits": {},
    }

    expected_counts = (
        _expected_official_counts(original)
        if original is not None
        else {"train": None, "test": None, "ood": None}
    )
    for split in ("train", "test", "ood"):
        sampling_validation = _sampling_metrics(
            model,
            dataloaders[split],
            manifest,
            device,
            split=split,
            draws=args.sampling_draws,
            sampling_seed=args.sampling_seed,
        )
        sample_metrics = sampling_validation["draws"][0]
        expected = expected_counts[split]
        if expected is not None and sample_metrics["official_correct"] != expected:
            raise AssertionError(
                f"{split} official count changed: expected {expected}, "
                f"got {sample_metrics['official_correct']}"
            )
        result["splits"][split] = {
            "sample": sample_metrics,
            "sampling_validation": sampling_validation,
            "diffusion_validation": _diffusion_metrics(
                model,
                dataloaders[split],
                manifest,
                device,
                token_loss=submission.token_training_loss,
                split=split,
                draws=args.draws,
                corruption_seed=args.corruption_seed,
            ),
        }

    result["score"] = {
        "official_mean_exact_accuracy": statistics.fmean(
            result["splits"][split]["sampling_validation"]["metrics"]
            ["official_exact_accuracy"]["mean"]
            for split in ("test", "ood")
        ),
        "strict_mean_exact_accuracy": statistics.fmean(
            result["splits"][split]["sampling_validation"]["metrics"]
            ["strict_exact_accuracy"]["mean"]
            for split in ("test", "ood")
        ),
        "length_mean_exact_accuracy": statistics.fmean(
            result["splits"][split]["sampling_validation"]["metrics"]
            ["length_exact_accuracy"]["mean"]
            for split in ("test", "ood")
        ),
        "normalized_edit_mean_accuracy": statistics.fmean(
            result["splits"][split]["sampling_validation"]["metrics"]
            ["normalized_edit_accuracy"]["mean"]
            for split in ("test", "ood")
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
