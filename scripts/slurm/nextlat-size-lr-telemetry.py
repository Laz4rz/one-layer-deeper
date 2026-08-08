#!/usr/bin/env python3
"""Instrument a pinned official-shaped E1 run without changing its train loop."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from benchmark import runner
from benchmark.batches import prepare_batch


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


NEXTLAT_COMPONENT_KEYS = (
    "diffusion_loss",
    "latent_loss",
    "decoder_kl_loss",
    "total_loss",
    "target_reset_count",
    "source_reset_count",
)
NEXTLAT_PACKED_MEAN_KEYS = (
    "target_latent_rms",
    "predicted_latent_rms",
    "target_delta_rms",
    "predicted_delta_rms",
    "normalized_latent_error",
    "latent_cosine",
)
NEXTLAT_LOSS_MEAN_KEYS = (
    "teacher_entropy",
    "student_entropy",
    "decoder_total_variation",
    "top1_agreement",
)


def scalar(value, *, key: str, required: bool = False):
    if value is None and not required:
        return None
    if torch.is_tensor(value) and value.numel() == 1:
        result = float(value.detach().float().item())
    elif isinstance(value, (bool, int, float)):
        result = float(value)
    elif required:
        raise TypeError(f"required scalar telemetry {key!r} is missing or non-scalar")
    else:
        return None
    if not math.isfinite(result):
        raise FloatingPointError(f"non-finite telemetry scalar {key!r}: {result!r}")
    return result


def masked_mean(value, mask, *, key: str, required: bool = False):
    if not torch.is_tensor(value) or not torch.is_tensor(mask):
        if required:
            raise TypeError(
                f"required masked telemetry {key!r} is missing or non-tensor"
            )
        return None
    value = value.detach().float()
    mask = mask.detach().bool()
    if value.shape != mask.shape or not bool(mask.any().item()):
        if required:
            raise ValueError(
                f"required masked telemetry {key!r} has invalid shape or empty mask"
            )
        return None
    result = float(value[mask].mean().item())
    if not math.isfinite(result):
        raise FloatingPointError(f"non-finite masked telemetry {key!r}: {result!r}")
    return result


def summarize_debug(
    debug, *, step: int, elapsed_seconds: float, loss, require_nextlat: bool
):
    if not isinstance(debug, dict):
        raise TypeError("training_objective debug telemetry must be a dictionary")
    record = {
        "step": step,
        "wrapper_elapsed_seconds": elapsed_seconds,
        "objective_loss": scalar(loss, key="objective_loss", required=True),
    }
    for key in (*NEXTLAT_COMPONENT_KEYS, "loophole_input_rms", "loophole_output_rms"):
        value = scalar(
            debug.get(key),
            key=key,
            required=require_nextlat and key in NEXTLAT_COMPONENT_KEYS,
        )
        if value is not None:
            record[key] = value
    if "loophole_self_conditioned" in debug:
        record["loophole_self_conditioned"] = bool(debug["loophole_self_conditioned"])
    for key in NEXTLAT_PACKED_MEAN_KEYS:
        value = masked_mean(
            debug.get(key),
            debug.get("packed_attention"),
            key=key,
            required=require_nextlat,
        )
        if value is not None:
            record[f"{key}_mean"] = value
    for key in NEXTLAT_LOSS_MEAN_KEYS:
        value = masked_mean(
            debug.get(key),
            debug.get("loss_mask"),
            key=key,
            required=require_nextlat,
        )
        if value is not None:
            record[f"{key}_mean"] = value
    for key in ("time", "target_time"):
        value = debug.get(key)
        if not torch.is_tensor(value) or not value.numel():
            if require_nextlat:
                raise TypeError(f"required telemetry {key!r} is missing or empty")
            continue
        result = float(value.detach().float().mean().item())
        if not math.isfinite(result):
            raise FloatingPointError(f"non-finite telemetry mean {key!r}: {result!r}")
        record[f"{key}_mean"] = result
    generation = debug.get("generation_mask")
    replace_mask = debug.get("replace_mask")
    if torch.is_tensor(generation) and torch.is_tensor(replace_mask):
        generation = generation.detach().bool()
        replace_mask = replace_mask.detach().bool()
        if generation.shape != replace_mask.shape:
            raise ValueError("generation_mask and replace_mask telemetry shapes differ")
        count = int(generation.sum().item())
        replaced = int((replace_mask & generation).sum().item())
        record["generation_token_count"] = count
        record["reset_union_count"] = replaced
        record["reset_union_rate"] = replaced / count if count else 0.0
    elif require_nextlat:
        raise TypeError("required generation_mask or replace_mask telemetry is missing")
    return record


def make_eval_loader(base, batch_size):
    return DataLoader(
        base.dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=base.collate_fn,
        num_workers=base.num_workers,
        pin_memory=base.pin_memory,
        drop_last=False,
    )


def evaluate_split_with_health(model, dataloader, manifest, device):
    model.eval()
    loss_sum = 0.0
    loss_count = 0
    public_correct = 0
    answer_correct = 0
    rows = 0
    support_invalid = 0
    eos_missing = 0
    syntax_invalid = 0
    empty_answer = 0
    length_mismatch = 0
    noncanonical_tail = 0
    predicted_lengths: dict[int, int] = {}

    with torch.no_grad():
        for batch in dataloader:
            input_ids, targets, attention_mask, target_positions = prepare_batch(
                batch, device
            )
            with runner._autocast(manifest, device):
                logits, auxiliary = model(input_ids, attention_mask=attention_mask)
            if target_positions is None:
                token_logits = logits[:, :-1, :].float()
                token_targets = targets[:, 1:]
            else:
                batch_indices = torch.arange(logits.shape[0], device=device)[:, None]
                token_logits = logits[
                    batch_indices, target_positions.clamp_min(0)
                ].float()
                token_targets = targets
            valid = token_targets != -100
            split_loss = float(
                F.cross_entropy(
                    token_logits[valid], token_targets[valid], reduction="sum"
                ).item()
            )
            if not math.isfinite(split_loss):
                raise FloatingPointError("non-finite post-hoc cross-entropy")
            loss_sum += split_loss
            loss_count += int(valid.sum().item())
            public_rows = ((token_logits.argmax(dim=-1) == token_targets) | ~valid).all(
                dim=1
            )
            public_correct += int(public_rows.sum().item())

            if not (
                isinstance(auxiliary, tuple)
                and len(auxiliary) == 2
                and all(torch.is_tensor(item) for item in auxiliary)
            ):
                raise TypeError(
                    "diffusion model did not return sampled sequence diagnostics"
                )
            sampled, generation_mask = auxiliary
            extracted = model.extract_answer_tokens(sampled, generation_mask)
            for row, answer in enumerate(extracted):
                suffix = sampled[row][generation_mask[row]].detach().cpu().tolist()
                labels = token_targets[row][valid[row]].detach().cpu().tolist()
                answer = [int(token) for token in answer]
                rows += 1
                predicted_lengths[len(answer)] = (
                    predicted_lengths.get(len(answer), 0) + 1
                )
                answer_correct += int(answer == labels)
                empty_answer += int(len(answer) == 0)
                length_mismatch += int(len(answer) != len(labels))
                legal = all(7 <= int(token) < int(model.mask_id) for token in suffix)
                support_invalid += int(not legal)
                try:
                    eos_position = suffix.index(int(model.eos_id))
                except ValueError:
                    eos_position = None
                eos_missing += int(eos_position is None)
                if eos_position is None:
                    prefix, suffix_tail = suffix, []
                else:
                    prefix = suffix[:eos_position]
                    suffix_tail = suffix[eos_position + 1 :]
                syntax_ok = (
                    eos_position is not None
                    and len(prefix) > 0
                    and all(7 <= int(token) < int(model.eos_id) for token in prefix)
                )
                syntax_invalid += int(not syntax_ok)
                noncanonical_tail += int(
                    eos_position is not None
                    and any(int(token) != int(model.pad_id) for token in suffix_tail)
                )

    if not rows or not loss_count:
        raise ValueError("post-hoc split was empty")
    return {
        "example_count": rows,
        "loss": loss_sum / loss_count,
        "public_exact_accuracy": public_correct / rows,
        "public_correct_examples": public_correct,
        "extracted_answer_exact_accuracy": answer_correct / rows,
        "extracted_answer_correct_examples": answer_correct,
        "support_invalid_count": support_invalid,
        "eos_missing_count": eos_missing,
        "syntax_invalid_count": syntax_invalid,
        "syntax_valid_rate": 1.0 - syntax_invalid / rows,
        "empty_answer_count": empty_answer,
        "length_mismatch_count": length_mismatch,
        "length_match_rate": 1.0 - length_mismatch / rows,
        "noncanonical_post_eos_tail_count": noncanonical_tail,
        "predicted_length_histogram": {
            str(key): predicted_lengths[key] for key in sorted(predicted_lengths)
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--submission-file", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--component-trace", required=True)
    parser.add_argument("--telemetry-result", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--trace-every", type=int, default=25)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    source_path = Path(args.submission_file).resolve()
    trace_path = Path(args.component_trace)
    telemetry_path = Path(args.telemetry_result)
    checkpoint_path = Path(args.checkpoint)
    for path in (trace_path, telemetry_path, checkpoint_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    manifest = runner.load_manifest(manifest_path)
    if list(manifest.runtime.seeds) != [args.seed]:
        raise ValueError(
            f"manifest seeds {manifest.runtime.seeds!r} != requested seed {args.seed}"
        )
    if float(manifest.runtime.total_training_time_seconds) != 60.0:
        raise ValueError("campaign requires an exact 60-second manifest budget")

    holder: dict[str, object] = {}
    wrapper_started = time.monotonic()
    original_make_dataloaders = runner.make_dataloaders
    original_load_submission = runner._load_submission_file

    def retained_make_dataloaders(*make_args, **make_kwargs):
        result = original_make_dataloaders(*make_args, **make_kwargs)
        holder["preloaded_dataloaders"] = result
        return result

    trace_handle = trace_path.open("w", encoding="utf-8")

    def instrumented_load_submission(path):
        submission = original_load_submission(path)
        original_build_model = submission.build_model
        original_token_loss = submission.token_training_loss
        if original_token_loss is None:
            raise TypeError("campaign expects token_training_loss")
        training_objective = original_token_loss.__globals__.get("training_objective")
        if not callable(training_objective):
            raise TypeError("submission does not expose training_objective")
        step_counter = 0

        def retained_build_model(spec):
            model = original_build_model(spec)
            holder["model"] = model
            return model

        def diagnostic_token_loss(batch):
            nonlocal step_counter
            output = training_objective(batch)
            if not (isinstance(output, tuple) and len(output) == 2):
                raise TypeError("training_objective must return (loss, debug)")
            loss, debug = output
            step_counter += 1
            if step_counter == 1 or step_counter % args.trace_every == 0:
                record = summarize_debug(
                    debug,
                    step=step_counter,
                    elapsed_seconds=time.monotonic() - wrapper_started,
                    loss=loss,
                    require_nextlat=args.variant.startswith("nextlat-"),
                )
                trace_handle.write(
                    json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
                )
                trace_handle.flush()
            holder["completed_objective_calls"] = step_counter
            return loss

        return replace(
            submission,
            build_model=retained_build_model,
            token_training_loss=diagnostic_token_loss,
        )

    runner.make_dataloaders = retained_make_dataloaders
    runner._load_submission_file = instrumented_load_submission

    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    try:
        official_result = runner.run_submission_file(
            source_path,
            manifest_path,
            include_structured_metrics=True,
        )
    finally:
        trace_handle.close()

    model = holder.get("model")
    preloaded = holder.get("preloaded_dataloaders")
    if not isinstance(model, torch.nn.Module) or not isinstance(preloaded, dict):
        raise TypeError("instrumentation failed to retain model or dataloaders")

    checkpoint_payload = {
        "run_id": args.run_id,
        "role": args.role,
        "variant": args.variant,
        "official_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
        "seed": args.seed,
        "source_sha256": sha256(source_path),
        "manifest_sha256": sha256(manifest_path),
        "model_state_dict": {
            name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
        },
    }
    torch.save(checkpoint_payload, checkpoint_path)

    device = torch.device(manifest.runtime.device)
    evaluation_batch_size = int(official_result["seeds"][0]["evaluation_batch_size"])
    posthoc = {}
    split_offsets = {"train": 1, "test": 2, "ood": 3}
    for split, offset in split_offsets.items():
        diagnostic_seed = args.seed * 10_000 + offset
        runner._configure_seed(diagnostic_seed, device)
        posthoc[split] = evaluate_split_with_health(
            model,
            make_eval_loader(preloaded[split], evaluation_batch_size),
            manifest,
            device,
        )
        posthoc[split]["diagnostic_seed"] = diagnostic_seed

    telemetry = {
        "run_id": args.run_id,
        "role": args.role,
        "variant": args.variant,
        "seed": args.seed,
        "instrumentation": "pinned_official_runner_with_loss_trace_and_retained_model",
        "official_evaluator_commit": "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f",
        "source": str(source_path),
        "source_sha256": sha256(source_path),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "official_result": official_result,
        "completed_objective_calls": int(holder.get("completed_objective_calls", 0)),
        "posthoc_strict_and_output_health": posthoc,
        "torch_peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "torch_peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "component_trace": str(trace_path),
        "component_trace_sha256": sha256(trace_path),
    }
    telemetry_text = (
        json.dumps(telemetry, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    telemetry_tmp = telemetry_path.with_name(f".{telemetry_path.name}.tmp")
    telemetry_tmp.write_text(telemetry_text)
    telemetry_tmp.replace(telemetry_path)
    print(
        "TELEMETRY_JSON=" + json.dumps(telemetry, sort_keys=True, allow_nan=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
