#!/usr/bin/env python3
"""Shared instrumentation for official-shaped paired NextLat campaigns."""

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

from benchmark import TokenLossBatch, runner
from benchmark.batches import prepare_batch
from data.squaring_mod import (
    SquaringModTokenizedDataset,
    collate_squaring_mod,
)

ID_SPLITS = ("train", "test")
CAMPAIGNS = {
    "optimizer-stage1": {
        "evaluation_splits": ("test",),
        "phase": "paired-stage1",
        "loaded_splits": ["train", "development_id"],
        "evaluated_splits": ["development_id"],
        "confirmation_loaded": False,
        "confirmation_access_prohibited": True,
    },
    "optimizer-stage2": {
        "evaluation_splits": ("train", "test"),
        "phase": "paired-stage2-confirmation",
        "loaded_splits": ["train", "confirmation_id"],
        "evaluated_splits": ["train", "confirmation_id"],
        "development_loaded": False,
        "confirmation_loaded": True,
        "development_access_prohibited": True,
    },
    "wave2-stage1": {
        "evaluation_splits": ("test",),
        "phase": "paired-wave2-stage1",
        "loaded_splits": ["train", "development_id"],
        "evaluated_splits": ["development_id"],
        "confirmation_loaded": False,
        "confirmation_access_prohibited": True,
    },
    "wave2-stage2": {
        "evaluation_splits": ("train", "test"),
        "phase": "paired-wave2-stage2-confirmation",
        "loaded_splits": ["train", "confirmation_id"],
        "evaluated_splits": ["train", "confirmation_id"],
        "development_loaded": False,
        "confirmation_loaded": True,
        "development_access_prohibited": True,
    },
    "batch-interaction": {
        "evaluation_splits": ("test",),
        "phase": "batch-optimizer-interaction",
        "loaded_splits": ["train", "development_id"],
        "evaluated_splits": ["development_id"],
        "confirmation_loaded": False,
        "confirmation_access_prohibited": True,
        "attest_loader_lifecycle": True,
    },
    "batch-confirmation": {
        "evaluation_splits": ("test",),
        "phase": "batch-optimizer-confirmation",
        "loaded_splits": ["train", "confirmation_id"],
        "evaluated_splits": ["confirmation_id"],
        "development_loaded": False,
        "confirmation_loaded": True,
        "development_access_prohibited": True,
        "attest_loader_lifecycle": True,
    },
}


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_fingerprint(value: torch.Tensor, *, key: str) -> str:
    if not torch.is_tensor(value):
        raise TypeError(f"fingerprinted value {key!r} is not a tensor")
    detached = value.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(key.encode())
    digest.update(str(detached.dtype).encode())
    digest.update(json.dumps(list(detached.shape)).encode())
    digest.update(detached.numpy().tobytes())
    return digest.hexdigest()


def gradient_statistics(left, right) -> dict:
    left_norm_sq = 0.0
    right_norm_sq = 0.0
    dot = 0.0
    opposing = 0
    jointly_active = 0
    elements = 0
    for left_gradient, right_gradient in zip(left, right, strict=True):
        if left_gradient is None and right_gradient is None:
            continue
        template = left_gradient if left_gradient is not None else right_gradient
        left_value = (
            torch.zeros_like(template, dtype=torch.float32)
            if left_gradient is None
            else left_gradient.detach().float()
        )
        right_value = (
            torch.zeros_like(template, dtype=torch.float32)
            if right_gradient is None
            else right_gradient.detach().float()
        )
        products = left_value * right_value
        left_norm_sq += float(left_value.square().sum().item())
        right_norm_sq += float(right_value.square().sum().item())
        dot += float(products.sum().item())
        active = left_value.ne(0) & right_value.ne(0)
        opposing += int((products.lt(0) & active).sum().item())
        jointly_active += int(active.sum().item())
        elements += products.numel()
    left_norm = math.sqrt(left_norm_sq)
    right_norm = math.sqrt(right_norm_sq)
    denominator = left_norm * right_norm
    return {
        "left_norm": left_norm,
        "right_norm": right_norm,
        "dot_product": dot,
        "cosine": dot / denominator if denominator else 0.0,
        "opposing_elements": opposing,
        "jointly_active_elements": jointly_active,
        "shared_parameter_elements": elements,
        "opposing_fraction_of_jointly_active": (
            opposing / jointly_active if jointly_active else 0.0
        ),
    }


def fixed_batch_gradient_replay(
    *, model, dataloader, manifest, device, training_objective, seed: int
) -> dict:
    """Replay one deterministic train batch and compare shared-backbone gradients."""
    replay_seed = seed * 10_000 + 4
    runner._configure_seed(replay_seed, device)
    model.train()
    model.zero_grad(set_to_none=True)
    batch = next(iter(dataloader))
    input_ids, targets, attention_mask, target_positions = prepare_batch(batch, device)
    with runner._autocast(manifest, device):
        logits, auxiliary = model(input_ids, attention_mask=attention_mask)
        if target_positions is None:
            token_logits = logits[:, :-1, :].float()
            token_targets = targets[:, 1:]
        else:
            batch_indices = torch.arange(logits.shape[0], device=device)[:, None]
            token_logits = logits[batch_indices, target_positions.clamp_min(0)].float()
            token_targets = targets
        valid = token_targets != -100
        output = training_objective(
            TokenLossBatch(
                logits=token_logits,
                labels=token_targets,
                valid_mask=valid,
                target_positions=target_positions,
                auxiliary=auxiliary,
            )
        )
    if not (isinstance(output, tuple) and len(output) == 2):
        raise TypeError("gradient replay objective did not return (loss, debug)")
    _, debug = output
    components = {
        key: debug[key] for key in ("diffusion_loss", "latent_loss", "decoder_kl_loss")
    }
    parameters = [
        parameter
        for parameter in model.backbone.parameters()
        if parameter.requires_grad
    ]
    gradients = {
        key: torch.autograd.grad(
            component,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        for key, component in components.items()
    }
    diffusion_latent = gradient_statistics(
        gradients["diffusion_loss"], gradients["latent_loss"]
    )
    diffusion_kl = gradient_statistics(
        gradients["diffusion_loss"], gradients["decoder_kl_loss"]
    )
    latent_weight = scalar(
        debug.get("effective_latent_weight"),
        key="effective_latent_weight",
        required=True,
    )
    kl_weight = scalar(
        debug.get("effective_kl_weight"), key="effective_kl_weight", required=True
    )
    combined = []
    for diffusion, latent, kl in zip(
        gradients["diffusion_loss"],
        gradients["latent_loss"],
        gradients["decoder_kl_loss"],
        strict=True,
    ):
        template = next(item for item in (diffusion, latent, kl) if item is not None)
        value = torch.zeros_like(template, dtype=torch.float32)
        if diffusion is not None:
            value.add_(diffusion.detach().float())
        if latent is not None:
            value.add_(latent.detach().float(), alpha=latent_weight)
        if kl is not None:
            value.add_(kl.detach().float(), alpha=kl_weight)
        combined.append(value)
    combined_norm = math.sqrt(
        sum(float(gradient.square().sum().item()) for gradient in combined)
    )
    grad_clip = manifest.runtime.grad_clip
    clipping_coefficient = (
        min(1.0, float(grad_clip) / (combined_norm + 1e-6))
        if grad_clip is not None
        else 1.0
    )
    model.zero_grad(set_to_none=True)
    result = {
        "diagnostic_seed": replay_seed,
        "batch_size": int(input_ids.shape[0]),
        "shared_backbone_parameter_count": len(parameters),
        "shared_backbone_parameter_elements": sum(
            parameter.numel() for parameter in parameters
        ),
        "diffusion_vs_latent": diffusion_latent,
        "diffusion_vs_kl": diffusion_kl,
        "effective_latent_weight": latent_weight,
        "effective_kl_weight": kl_weight,
        "combined_shared_gradient_norm": combined_norm,
        "manifest_grad_clip": grad_clip,
        "estimated_shared_gradient_clipping_coefficient": clipping_coefficient,
        "opposing_fraction_definition": "negative elementwise products divided by elements where both gradients are nonzero",
    }
    if not all(
        math.isfinite(value)
        for section in (diffusion_latent, diffusion_kl)
        for value in section.values()
        if isinstance(value, float)
    ) or not math.isfinite(combined_norm):
        raise FloatingPointError("non-finite gradient-conflict replay")
    return result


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
    debug,
    *,
    step: int,
    elapsed_seconds: float,
    loss,
    require_nextlat: bool,
    token_batch=None,
):
    if not isinstance(debug, dict):
        raise TypeError("training_objective debug telemetry must be a dictionary")
    record = {
        "step": step,
        "wrapper_elapsed_seconds": elapsed_seconds,
        "objective_loss": scalar(loss, key="objective_loss", required=True),
    }
    for key in (
        *NEXTLAT_COMPONENT_KEYS,
        "objective_call",
        "effective_auxiliary_multiplier",
        "effective_latent_weight",
        "effective_kl_weight",
        "auxiliary_gradient_scale",
        "loophole_input_rms",
        "loophole_output_rms",
    ):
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
    if require_nextlat:
        required_dynamic = (
            "effective_auxiliary_multiplier",
            "effective_latent_weight",
            "effective_kl_weight",
            "auxiliary_gradient_scale",
            "objective_call",
        )
        missing_dynamic = [key for key in required_dynamic if key not in record]
        if missing_dynamic:
            raise KeyError(f"missing dynamic auxiliary telemetry: {missing_dynamic}")
        reconstructed = (
            record["diffusion_loss"]
            + record["effective_latent_weight"] * record["latent_loss"]
            + record["effective_kl_weight"] * record["decoder_kl_loss"]
        )
        record["component_sum_error"] = abs(record["total_loss"] - reconstructed)
        record["objective_total_error"] = abs(
            record["objective_loss"] - record["total_loss"]
        )
        if step == 1:
            if token_batch is None:
                raise TypeError("first-step token batch is unavailable")
            fingerprint_tensors = {
                "labels": token_batch.labels,
                "times": debug.get("time"),
                "target_times": debug.get("target_time"),
                "noisy_states": debug.get("noisy"),
                "target_noisy_states": debug.get("target_noisy"),
                "target_reset_masks": debug.get("target_reset_mask"),
                "source_reset_masks": debug.get("source_reset_mask"),
            }
            record["stochastic_fingerprints"] = {
                key: tensor_fingerprint(value, key=key)
                for key, value in fingerprint_tensors.items()
            }
    return record


def make_id_only_dataloaders(config, device):
    """Load exactly train/test; OOD files are not globbed or opened pre-promotion."""
    if config.data_root is None:
        raise ValueError(
            "batch/optimizer interaction campaign requires a pinned JSONL data root"
        )
    datasets = {
        split: SquaringModTokenizedDataset(config.data_root, split)
        for split in ID_SPLITS
    }
    if any(len(dataset) == 0 for dataset in datasets.values()):
        raise ValueError("batch/optimizer interaction campaign ID split is empty")
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    pin_memory = config.pin_memory and device.type == "cuda"
    evaluation_batch_size = config.eval_batch_size or config.batch_size
    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=config.batch_size,
            shuffle=config.shuffle_train,
            collate_fn=collate_squaring_mod,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            drop_last=config.drop_last,
            generator=generator,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=evaluation_batch_size,
            shuffle=config.shuffle_eval,
            collate_fn=collate_squaring_mod,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        ),
    }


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


def capture_dataloader_accounting(
    train_loader,
    *,
    task_batch_size: int,
    completed_steps: int,
    training_seconds: float,
    official_batch_size: int,
    resize_applied: bool,
) -> dict:
    """Attest the concrete loader used after official batch-size resolution."""
    actual_batch_size = int(train_loader.batch_size)
    batches_per_cycle = len(train_loader)
    physical_examples = len(train_loader.dataset)
    drop_last = bool(train_loader.drop_last)
    if (
        batches_per_cycle <= 0
        or not drop_last
        or actual_batch_size != task_batch_size
        or official_batch_size != task_batch_size
        or not math.isfinite(training_seconds)
        or training_seconds <= 0
    ):
        raise ValueError(
            "actual official training loader differs from source/task batch contract"
        )
    examples_per_complete_cycle = batches_per_cycle * actual_batch_size
    processed_examples = completed_steps * actual_batch_size
    return {
        "capture_point": "official-training-loader-after-batch-resolution",
        "physical_train_examples": physical_examples,
        "train_batch_size": actual_batch_size,
        "drop_last": drop_last,
        "official_runner_batch_resize_applied": resize_applied,
        "batches_per_cycle": batches_per_cycle,
        "examples_per_complete_cycle": examples_per_complete_cycle,
        "discarded_examples_per_complete_cycle": physical_examples
        - examples_per_complete_cycle,
        "completed_training_steps": completed_steps,
        "completed_full_cycles": completed_steps // batches_per_cycle,
        "partial_cycle_steps": completed_steps % batches_per_cycle,
        "processed_examples_including_repeated_cycles": processed_examples,
        "steps_per_second": completed_steps / training_seconds,
        "examples_per_second": processed_examples / training_seconds,
        "cycled_more_than_once": completed_steps > batches_per_cycle,
    }


def main(default_campaign: str | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--campaign",
        choices=tuple(CAMPAIGNS),
        default=default_campaign,
        required=default_campaign is None,
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--submission-file", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--component-trace", required=True)
    parser.add_argument("--optimizer-trace", required=True)
    parser.add_argument("--telemetry-result", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--trace-every", type=int, default=25)
    args = parser.parse_args()
    campaign = CAMPAIGNS[args.campaign]

    manifest_path = Path(args.manifest).resolve()
    source_path = Path(args.submission_file).resolve()
    trace_path = Path(args.component_trace)
    optimizer_trace_path = Path(args.optimizer_trace)
    telemetry_path = Path(args.telemetry_result)
    checkpoint_path = Path(args.checkpoint)
    for path in (trace_path, optimizer_trace_path, telemetry_path, checkpoint_path):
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
    original_load_submission = runner._load_submission_file
    original_make_dataloaders = runner.make_dataloaders
    original_with_batch_size = runner._with_batch_size

    def retained_make_dataloaders(config, device=None):
        if device is None:
            raise ValueError("ID-only loader requires an explicit device")
        result = make_id_only_dataloaders(config, device)
        if set(result) != set(ID_SPLITS):
            raise ValueError("pre-promotion dataloader exposed a non-ID split")
        holder["preloaded_dataloaders"] = result
        holder["active_dataloaders"] = result
        return result

    def attested_with_batch_size(
        dataloaders, manifest, batch_size, eval_batch_size, seed
    ):
        result = original_with_batch_size(
            dataloaders, manifest, batch_size, eval_batch_size, seed
        )
        holder["with_batch_size_called"] = True
        holder["active_dataloaders"] = result
        return result

    trace_handle = trace_path.open("w", encoding="utf-8")
    optimizer_trace_handle = optimizer_trace_path.open("w", encoding="utf-8")
    original_clip_grad_norm = torch.nn.utils.clip_grad_norm_
    optimizer_step_counter = 0

    def instrumented_clip_grad_norm(parameters, max_norm, *clip_args, **clip_kwargs):
        nonlocal optimizer_step_counter
        result = original_clip_grad_norm(
            parameters, max_norm, *clip_args, **clip_kwargs
        )
        optimizer_step_counter += 1
        if (
            optimizer_step_counter == 1
            or optimizer_step_counter % args.trace_every == 0
        ):
            bundle = holder.get("optimizer_bundle")
            if bundle is None:
                raise TypeError("optimizer bundle unavailable during gradient clipping")
            preclip_norm = scalar(
                result, key="preclip_global_gradient_norm", required=True
            )
            record = {
                "step": optimizer_step_counter,
                "preclip_global_gradient_norm": preclip_norm,
                "max_norm": float(max_norm),
                "estimated_clipping_coefficient": min(
                    1.0, float(max_norm) / (preclip_norm + 1e-6)
                ),
                "group_learning_rates": [
                    float(group["lr"]) for group in bundle.optimizer.param_groups
                ],
            }
            optimizer_trace_handle.write(
                json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
            )
            optimizer_trace_handle.flush()
        return result

    def instrumented_load_submission(path):
        submission = original_load_submission(path)
        original_build_model = submission.build_model
        original_build_optimizer = submission.build_optimizer
        original_token_loss = submission.token_training_loss
        if original_token_loss is None:
            raise TypeError("campaign expects token_training_loss")
        training_objective = original_token_loss.__globals__.get("training_objective")
        if not callable(training_objective):
            raise TypeError("submission does not expose training_objective")
        holder["training_objective"] = training_objective
        holder["submission_globals"] = original_token_loss.__globals__
        step_counter = 0

        def retained_build_model(spec):
            model = original_build_model(spec)
            holder["model"] = model
            holder["parameter_names"] = {
                id(parameter): name for name, parameter in model.named_parameters()
            }
            return model

        def retained_build_optimizer(model, spec):
            bundle = original_build_optimizer(model, spec)
            holder["optimizer_bundle"] = bundle
            names = holder["parameter_names"]
            holder["optimizer_groups"] = [
                {
                    "group_index": index,
                    "initial_lr": float(group.get("initial_lr", group["lr"])),
                    "parameter_count": len(group["params"]),
                    "parameter_elements": sum(
                        parameter.numel() for parameter in group["params"]
                    ),
                    "parameter_names": [
                        names[id(parameter)] for parameter in group["params"]
                    ],
                }
                for index, group in enumerate(bundle.optimizer.param_groups)
            ]
            return bundle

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
                    token_batch=batch,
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
            build_optimizer=retained_build_optimizer,
            token_training_loss=diagnostic_token_loss,
        )

    runner.make_dataloaders = retained_make_dataloaders
    runner._with_batch_size = attested_with_batch_size
    runner._load_submission_file = instrumented_load_submission
    torch.nn.utils.clip_grad_norm_ = instrumented_clip_grad_norm

    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    try:
        official_result = runner.run_submission_file(
            source_path,
            manifest_path,
            include_structured_metrics=True,
        )
    finally:
        torch.nn.utils.clip_grad_norm_ = original_clip_grad_norm
        runner.make_dataloaders = original_make_dataloaders
        runner._with_batch_size = original_with_batch_size
        runner._load_submission_file = original_load_submission
        trace_handle.close()
        optimizer_trace_handle.close()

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
    split_offsets = {
        split: {"train": 1, "test": 2}[split] for split in campaign["evaluation_splits"]
    }
    if tuple(split_offsets) != campaign["evaluation_splits"]:
        raise ValueError("post-hoc evaluation split policy changed")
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

    submission_globals = holder.get("submission_globals")
    training_objective = holder.get("training_objective")
    if not isinstance(submission_globals, dict) or not callable(training_objective):
        raise TypeError("submission globals or training objective were not retained")
    task_configuration = {
        key: submission_globals.get(key)
        for key in (
            "ENDPOINT",
            "D_MODEL",
            "NUM_BLOCKS",
            "NUM_HEADS",
            "TRAIN_BATCH_SIZE",
            "LEARNING_RATE",
            "BETAS",
            "LATENT_LOSS_WEIGHT",
            "DECODER_KL_WEIGHT",
            "AUXILIARY_REMEDY",
            "AUXILIARY_SCHEDULE",
            "AUXILIARY_GRADIENT_SCALE",
            "OPTIMIZER_VARIANT",
            "LR_SCHEDULE",
            "SCHEDULER_TOTAL_STEPS",
            "OPTIMIZER_KIND",
            "OPTIMIZER_BETAS",
            "MUON_NS_STEPS",
            "OPTIMIZER_BETA3",
            "OPTIMIZER_ALPHA",
            "OPTIMIZER_WARMUP",
            "PRECONDITION_FREQUENCY",
            "MAX_PRECONDITIONER_DIM",
            "ADAFACTOR_BETA2_DECAY",
            "NADAM_MOMENTUM_DECAY",
        )
        if key in submission_globals
    }
    dataloader_accounting = None
    if campaign.get("attest_loader_lifecycle"):
        active = holder.get("active_dataloaders")
        if not isinstance(active, dict) or set(active) != set(ID_SPLITS):
            raise TypeError(
                "official training dataloaders were not retained after batch resolution"
            )
        train_loader = active["train"]
        train_batch_size = int(task_configuration["TRAIN_BATCH_SIZE"])
        seed_result = official_result["seeds"][0]
        dataloader_accounting = capture_dataloader_accounting(
            train_loader,
            task_batch_size=train_batch_size,
            completed_steps=int(seed_result["completed_training_steps"]),
            training_seconds=float(seed_result["training_seconds"]),
            official_batch_size=int(seed_result["training_batch_size"]),
            resize_applied=bool(holder.get("with_batch_size_called", False)),
        )

    gradient_replay = None
    if args.variant.startswith("nextlat-"):
        gradient_replay = fixed_batch_gradient_replay(
            model=model,
            dataloader=make_eval_loader(
                preloaded["train"], min(evaluation_batch_size, 256)
            ),
            manifest=manifest,
            device=device,
            training_objective=training_objective,
            seed=args.seed,
        )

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
        "task_configuration": task_configuration,
        "optimizer_parameter_groups": holder.get("optimizer_groups"),
        **(
            {"dataloader_cycle_accounting": dataloader_accounting}
            if dataloader_accounting is not None
            else {}
        ),
        "optimizer_trace": str(optimizer_trace_path),
        "optimizer_trace_sha256": sha256(optimizer_trace_path),
        "gradient_conflict_replay": gradient_replay,
        "posthoc_strict_and_output_health": posthoc,
        "data_access_policy": {
            **{
                key: value
                for key, value in campaign.items()
                if key not in {"evaluation_splits", "attest_loader_lifecycle"}
            },
            **(
                {
                    "development_examples_accessed": int(
                        posthoc["test"]["example_count"]
                    ),
                    "confirmation_examples_accessed": 0,
                }
                if campaign["phase"] == "batch-optimizer-interaction"
                else {}
            ),
            "ood_loaded": False,
            "ood_access_prohibited": True,
        },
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
