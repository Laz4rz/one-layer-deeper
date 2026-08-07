#!/usr/bin/env python3
"""Audit decoded predictions and adapter metrics for one saved checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--submission-file", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def _counter_records(counter: Counter[tuple[int, ...]]) -> list[dict[str, Any]]:
    return [
        {"tokens": list(tokens), "count": count}
        for tokens, count in sorted(
            counter.items(), key=lambda item: (-item[1], item[0])
        )
    ]


def _audit_split(model, dataloader, manifest, device: torch.device) -> dict[str, Any]:
    model.eval()
    records: list[dict[str, Any]] = []
    raw_outputs: Counter[tuple[int, ...]] = Counter()
    adapter_outputs: Counter[tuple[int, ...]] = Counter()
    targets: Counter[tuple[int, ...]] = Counter()
    eos_positions: Counter[str] = Counter()
    decoded_lengths: Counter[int] = Counter()

    adapter_correct = 0
    strict_correct = 0
    accepted_extra_prefix = 0
    canvas_exact = 0
    canvas_token_correct = 0
    canvas_token_count = 0
    correct_written = 0
    wrong_written = 0
    unwritten = 0
    mask_tokens = 0
    invalid_before_eos = 0
    token_loss_sum = 0.0
    token_count = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids, labels, attention_mask, target_positions = prepare_batch(
                batch, device
            )
            if target_positions is None:
                raise ValueError("prediction audit requires separate output fields")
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
            predictions = token_logits.argmax(dim=-1)
            exact_rows = ((predictions == labels) | ~valid).all(dim=1)
            selected_logits = token_logits[valid]
            selected_labels = labels[valid]
            token_loss_sum += float(
                F.cross_entropy(
                    selected_logits, selected_labels, reduction="sum"
                ).item()
            )
            token_count += int(valid.sum().item())

            written = token_logits.abs().sum(dim=-1).gt(0) & valid
            correct = predictions.eq(labels) & valid
            correct_written += int((written & correct).sum().item())
            wrong_written += int((written & ~correct).sum().item())
            unwritten += int((~written & valid).sum().item())

            clean_canvas = model._clean_canvas(labels, valid)
            canvas_exact += int(sampled.eq(clean_canvas).all(dim=1).sum().item())
            canvas_token_correct += int(sampled.eq(clean_canvas).sum().item())
            canvas_token_count += sampled.numel()
            mask_tokens += int(sampled.eq(model.mask_id).sum().item())

            for row in range(sampled.shape[0]):
                canvas = tuple(int(value) for value in sampled[row].tolist())
                eos_indices = [
                    index for index, token in enumerate(canvas) if token == model.eos_id
                ]
                first_eos = eos_indices[0] if eos_indices else len(canvas)
                eos_positions[str(first_eos) if eos_indices else "none"] += 1
                raw = canvas[:first_eos]
                decoded_lengths[len(raw)] += 1
                invalid = sum(
                    token >= model.external_vocab_size or token < 0 for token in raw
                )
                invalid_before_eos += invalid

                target = tuple(int(value) for value in labels[row][valid[row]].tolist())
                adapter = tuple(
                    int(value) for value in predictions[row][valid[row]].tolist()
                )
                strict = (
                    invalid == 0
                    and len(raw) == len(target)
                    and raw == target
                )
                adapter_exact = bool(exact_rows[row].item())
                adapter_correct += int(adapter_exact)
                strict_correct += int(strict)
                accepted_extra_prefix += int(adapter_exact and not strict)
                raw_outputs[raw] += 1
                adapter_outputs[adapter] += 1
                targets[target] += 1

                records.append(
                    {
                        "index": len(records),
                        "prompt_tokens": [
                            int(value)
                            for value in input_ids[row][attention_mask[row]].tolist()
                        ],
                        "target_tokens": list(target),
                        "sampled_canvas": list(canvas),
                        "decoded_prefix_tokens": list(raw),
                        "adapter_tokens": list(adapter),
                        "adapter_exact": adapter_exact,
                        "strict_exact": strict,
                        "unwritten_target_tokens": int(
                            ((~written[row]) & valid[row]).sum().item()
                        ),
                    }
                )

    if not records or token_count == 0:
        raise ValueError("audited split contains no labeled examples")

    vocab_size = int(model.external_vocab_size)
    correct_loss = math.log(math.e + vocab_size - 1) - 1
    wrong_loss = math.log(math.e + vocab_size - 1)
    unwritten_loss = math.log(vocab_size)
    reconstructed_loss = (
        correct_written * correct_loss
        + wrong_written * wrong_loss
        + unwritten * unwritten_loss
    ) / token_count

    return {
        "example_count": len(records),
        "token_count": token_count,
        "adapter_exact": adapter_correct,
        "adapter_exact_accuracy": adapter_correct / len(records),
        "strict_decoded_exact": strict_correct,
        "strict_decoded_exact_accuracy": strict_correct / len(records),
        "accepted_extra_prefix": accepted_extra_prefix,
        "adapter_cross_entropy": token_loss_sum / token_count,
        "adapter_cross_entropy_reconstructed": reconstructed_loss,
        "adapter_token_categories": {
            "correct_written": correct_written,
            "wrong_written": wrong_written,
            "unwritten": unwritten,
        },
        "canvas_exact": canvas_exact,
        "canvas_exact_accuracy": canvas_exact / len(records),
        "canvas_token_accuracy": canvas_token_correct / canvas_token_count,
        "mask_tokens_after_sampling": mask_tokens,
        "invalid_tokens_before_eos": invalid_before_eos,
        "eos_position_counts": dict(sorted(eos_positions.items())),
        "decoded_length_counts": {
            str(key): value for key, value in sorted(decoded_lengths.items())
        },
        "raw_output_frequencies": _counter_records(raw_outputs),
        "adapter_output_frequencies": _counter_records(adapter_outputs),
        "target_frequencies": _counter_records(targets),
        "records": records,
    }


def main() -> None:
    args = _parse_args()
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
    dataloaders["train"] = _full_train_loader(
        dataloaders["train"], eval_batch_size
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
    model_state_elements = validate_model_state(
        model, manifest.model_state, device
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("seed") != args.seed:
        raise ValueError(
            f"checkpoint seed {checkpoint.get('seed')} does not match {args.seed}"
        )
    if checkpoint.get("model_spec") != asdict(model_spec):
        raise ValueError("checkpoint model spec does not match manifest")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    result = {
        "checkpoint_id": args.checkpoint_id,
        "seed": args.seed,
        "manifest": manifest.name,
        "submission": str(args.submission_file.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "model_state_elements": model_state_elements,
        "external_vocab_size": int(model.external_vocab_size),
        "canvas_length": int(model.canvas_length),
        "sampling_steps": int(model.sampling_steps),
        "splits": {},
    }
    for split in ("train", "test", "ood"):
        result["splits"][split] = _audit_split(
            model, dataloaders[split], manifest, device
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
