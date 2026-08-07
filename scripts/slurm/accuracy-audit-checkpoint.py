#!/usr/bin/env python3
"""Run per-example decoded-accuracy diagnostics for one saved checkpoint."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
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


T_TOKEN_ID = 4
DIGIT_OFFSET = 7
NUM_DIGITS = 10


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--submission-file", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--proper-eval-result", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", default=74, type=int)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return payload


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


def _decode_time_steps(prompt: tuple[int, ...]) -> int:
    positions = [index for index, token in enumerate(prompt) if token == T_TOKEN_ID]
    if len(positions) != 1:
        raise ValueError(f"expected one T token in prompt, found {len(positions)}")
    digits = prompt[positions[0] + 1 :]
    if not digits or any(
        token < DIGIT_OFFSET or token >= DIGIT_OFFSET + NUM_DIGITS
        for token in digits
    ):
        raise ValueError(f"invalid time-step digits in prompt: {digits}")
    value = 0
    for token in digits:
        value = 10 * value + token - DIGIT_OFFSET
    return value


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


def _wilson_interval(correct: int, total: int, z: float = 1.95996398454) -> list[float]:
    if total <= 0:
        raise ValueError("Wilson interval requires a positive denominator")
    proportion = correct / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total + z * z / (4 * total * total)
        )
        / denominator
    )
    return [center - radius, center + radius]


def _new_accumulator() -> dict[str, int | float]:
    return {
        "example_count": 0,
        "official_correct": 0,
        "strict_correct": 0,
        "length_correct": 0,
        "edit_accuracy_sum": 0.0,
        "edit_distance_sum": 0,
        "length_matched_digit_correct": 0,
        "length_matched_digit_count": 0,
    }


def _add_example(
    accumulator: dict[str, int | float],
    *,
    official: bool,
    strict: bool,
    length_correct: bool,
    edit_distance: int,
    edit_accuracy: float,
    prediction: tuple[int, ...],
    target: tuple[int, ...],
) -> None:
    accumulator["example_count"] += 1
    accumulator["official_correct"] += int(official)
    accumulator["strict_correct"] += int(strict)
    accumulator["length_correct"] += int(length_correct)
    accumulator["edit_accuracy_sum"] += edit_accuracy
    accumulator["edit_distance_sum"] += edit_distance
    if length_correct:
        accumulator["length_matched_digit_correct"] += sum(
            predicted == expected
            for predicted, expected in zip(prediction, target, strict=True)
        )
        accumulator["length_matched_digit_count"] += len(target)


def _summarize(accumulator: dict[str, int | float]) -> dict[str, Any]:
    example_count = int(accumulator["example_count"])
    if example_count <= 0:
        raise ValueError("cannot summarize an empty accuracy group")
    official_correct = int(accumulator["official_correct"])
    strict_correct = int(accumulator["strict_correct"])
    length_correct = int(accumulator["length_correct"])
    digit_count = int(accumulator["length_matched_digit_count"])
    digit_correct = int(accumulator["length_matched_digit_correct"])
    return {
        "example_count": example_count,
        "official_correct": official_correct,
        "official_exact_accuracy": official_correct / example_count,
        "strict_correct": strict_correct,
        "strict_exact_accuracy": strict_correct / example_count,
        "strict_exact_wilson_95": _wilson_interval(strict_correct, example_count),
        "length_correct": length_correct,
        "length_exact_accuracy": length_correct / example_count,
        "length_exact_wilson_95": _wilson_interval(length_correct, example_count),
        "normalized_edit_accuracy": (
            float(accumulator["edit_accuracy_sum"]) / example_count
        ),
        "mean_edit_distance": float(accumulator["edit_distance_sum"]) / example_count,
        "length_matched_digit_correct": digit_correct,
        "length_matched_digit_count": digit_count,
        "digit_accuracy_given_correct_length": (
            digit_correct / digit_count if digit_count else None
        ),
        "suffix_only_correct": official_correct - strict_correct,
    }


def _evaluate_split(model, dataloader, manifest, device: torch.device) -> dict:
    model.eval()
    aggregate = _new_accumulator()
    by_target_length: dict[int, dict[str, int | float]] = {}
    by_time_steps: dict[int, dict[str, int | float]] = {}
    records: list[dict[str, Any]] = []
    invalid_before_eos = 0
    no_eos = 0
    mask_tokens = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids, labels, attention_mask, target_positions = prepare_batch(
                batch, device
            )
            if target_positions is None:
                raise ValueError("accuracy audit requires separate output fields")
            valid = labels != -100
            with _autocast(manifest, device):
                sampled = model._adaptive_sample(input_ids, attention_mask)
                logits = model._sampled_tokens_to_logits(
                    sampled, input_ids, attention_mask
                )
            batch_indices = torch.arange(logits.shape[0], device=device)[:, None]
            token_logits = logits[
                batch_indices, target_positions.clamp_min(0)
            ].float()
            adapter_predictions = token_logits.argmax(dim=-1)
            official_rows = ((adapter_predictions == labels) | ~valid).all(dim=1)
            mask_tokens += int(sampled.eq(model.mask_id).sum().item())

            for row in range(sampled.shape[0]):
                prompt = tuple(
                    int(token) for token in input_ids[row][attention_mask[row]].tolist()
                )
                time_steps = _decode_time_steps(prompt)
                target = tuple(int(token) for token in labels[row][valid[row]].tolist())
                canvas = tuple(int(token) for token in sampled[row].tolist())
                eos_positions = [
                    index for index, token in enumerate(canvas) if token == model.eos_id
                ]
                if eos_positions:
                    prediction = canvas[: eos_positions[0]]
                else:
                    prediction = canvas
                    no_eos += 1
                invalid = sum(
                    token < 0 or token >= model.external_vocab_size
                    for token in prediction
                )
                invalid_before_eos += invalid
                official = bool(official_rows[row].item())
                length_correct = len(prediction) == len(target)
                strict = invalid == 0 and prediction == target
                edit_distance = _levenshtein(prediction, target)
                edit_accuracy = 1 - edit_distance / max(len(prediction), len(target))

                length_accumulator = by_target_length.setdefault(
                    len(target), _new_accumulator()
                )
                time_accumulator = by_time_steps.setdefault(
                    time_steps, _new_accumulator()
                )
                for accumulator in (aggregate, length_accumulator, time_accumulator):
                    _add_example(
                        accumulator,
                        official=official,
                        strict=strict,
                        length_correct=length_correct,
                        edit_distance=edit_distance,
                        edit_accuracy=edit_accuracy,
                        prediction=prediction,
                        target=target,
                    )

                adapter = tuple(
                    int(token)
                    for token in adapter_predictions[row][valid[row]].tolist()
                )
                records.append(
                    {
                        "index": len(records),
                        "time_steps": time_steps,
                        "target_length": len(target),
                        "prompt_tokens": list(prompt),
                        "target_tokens": list(target),
                        "prediction_tokens": list(prediction),
                        "sampled_canvas": list(canvas),
                        "adapter_tokens": list(adapter),
                        "official_exact": official,
                        "strict_exact": strict,
                        "length_exact": length_correct,
                        "edit_distance": edit_distance,
                        "normalized_edit_accuracy": edit_accuracy,
                        "invalid_tokens_before_eos": invalid,
                    }
                )

    return {
        "metrics": _summarize(aggregate),
        "by_target_length": {
            str(key): _summarize(value)
            for key, value in sorted(by_target_length.items())
        },
        "by_time_steps": {
            str(key): _summarize(value)
            for key, value in sorted(by_time_steps.items())
        },
        "invalid_tokens_before_eos": invalid_before_eos,
        "no_eos_examples": no_eos,
        "mask_tokens_after_sampling": mask_tokens,
        "records": records,
    }


def main() -> None:
    args = _parse_args()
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
    model_state_elements = validate_model_state(model, manifest.model_state, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("seed") != args.seed:
        raise ValueError(
            f"checkpoint seed {checkpoint.get('seed')} does not match {args.seed}"
        )
    if checkpoint.get("model_spec") != asdict(model_spec):
        raise ValueError("checkpoint model spec does not match manifest")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    proper_eval = _load_json(args.proper_eval_result)
    result: dict[str, Any] = {
        "status": "completed",
        "run_id": args.run_id,
        "seed": args.seed,
        "manifest": manifest.name,
        "submission": str(args.submission_file.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "model_state_elements": model_state_elements,
        "proper_eval_result": str(args.proper_eval_result.resolve()),
        "proper_eval_wandb_url": proper_eval.get("wandb_url"),
        "run_config": proper_eval["run_config"],
        "splits": {},
    }
    if result["checkpoint_sha256"] != proper_eval["checkpoint_sha256"]:
        raise AssertionError("checkpoint hash differs from proper-eval source")

    for split in ("train", "test", "ood"):
        split_result = _evaluate_split(model, dataloaders[split], manifest, device)
        expected = proper_eval["splits"][split]["sample"]
        metrics = split_result["metrics"]
        if metrics["official_correct"] != expected["official_correct"]:
            raise AssertionError(
                f"{split} official count changed: {metrics['official_correct']} "
                f"!= {expected['official_correct']}"
            )
        if metrics["strict_correct"] != expected["strict_correct"]:
            raise AssertionError(
                f"{split} strict count changed: {metrics['strict_correct']} "
                f"!= {expected['strict_correct']}"
            )
        result["splits"][split] = split_result

    result["score"] = {
        metric: sum(
            result["splits"][split]["metrics"][metric]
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
