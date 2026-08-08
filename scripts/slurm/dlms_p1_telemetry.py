#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""DLMS-aware instrumentation around the pinned official evaluator.

This module intentionally understands the current DLMS debug schema (time,
noisy, replace_mask, per_token, and Loopholing carry diagnostics); it has no
NextLat latent/KL assumptions.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from dlms_p1_campaign import (
    DRAW_PREFIX_CALLS,
    EXPECTED_CYCLING,
    OFFICIAL_COMMIT,
    atomic_json,
    sha256,
    validate_train_only_root,
)

from benchmark import runner


def tensor_fingerprint(value: torch.Tensor, *, key: str) -> str:
    if not torch.is_tensor(value):
        raise TypeError(f"fingerprinted value {key!r} is not a tensor")
    detached = value.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(key.encode())
    digest.update(str(detached.dtype).encode())
    digest.update(json.dumps(list(detached.shape)).encode())
    if detached.numel():
        digest.update(detached.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def shared_initialization_fingerprint(model: torch.nn.Module) -> dict[str, Any]:
    excluded = {"backbone.layer_norm.weight", "backbone.layer_norm.bias"}
    records = []
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if name in excluded:
            continue
        fingerprint = tensor_fingerprint(parameter, key=name)
        records.append((name, parameter.numel(), fingerprint))
        digest.update(f"{name}\t{parameter.numel()}\t{fingerprint}\n".encode())
    return {
        "sha256": digest.hexdigest(),
        "parameter_tensors": len(records),
        "parameter_elements": sum(item[1] for item in records),
        "excluded_method_specific_names": sorted(
            name for name, _ in model.named_parameters() if name in excluded
        ),
    }


def common_draw_fingerprint(batch, debug: dict, call: int) -> dict[str, Any]:
    tensors = {
        "labels": batch.labels,
        "valid_mask": batch.valid_mask,
        "time": debug.get("time"),
        "noisy": debug.get("noisy"),
        "replace_mask": debug.get("replace_mask"),
        "corruption_probability": debug.get("corruption_probability"),
    }
    missing = [key for key, value in tensors.items() if not torch.is_tensor(value)]
    if missing:
        raise KeyError(f"DLMS common-draw telemetry is missing: {missing}")
    components = {
        key: tensor_fingerprint(value, key=key) for key, value in tensors.items()
    }
    digest = hashlib.sha256()
    for key in sorted(components):
        digest.update(f"{key}\t{components[key]}\n".encode())
    return {
        "objective_call": call,
        "sha256": digest.hexdigest(),
        "components": components,
    }


def finite_scalar(value, *, key: str) -> float:
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise TypeError(f"{key} is not scalar")
        result = float(value.detach().item())
    else:
        result = float(value)
    if not math.isfinite(result):
        raise FloatingPointError(f"{key} is not finite")
    return result


def summarize_debug(debug: dict, loss: torch.Tensor, call: int, elapsed: float) -> dict:
    required = (
        "time",
        "noisy",
        "replace_mask",
        "corruption_probability",
        "loss_mask",
        "per_token",
        "kl",
        "importance",
    )
    missing = [key for key in required if key not in debug]
    if missing:
        raise KeyError(f"DLMS debug telemetry is missing: {missing}")
    loss_mask = debug["loss_mask"].bool()
    if not bool(loss_mask.any().item()):
        raise ValueError("DLMS telemetry observed an empty loss mask")
    record = {
        "objective_call": call,
        "elapsed_seconds": elapsed,
        "loss": finite_scalar(loss, key="loss"),
        "mean_time": finite_scalar(debug["time"].float().mean(), key="mean_time"),
        "replace_fraction": finite_scalar(
            debug["replace_mask"].float().mean(), key="replace_fraction"
        ),
        "mean_corruption_probability": finite_scalar(
            debug["corruption_probability"].float().mean(),
            key="mean_corruption_probability",
        ),
        "mean_per_token": finite_scalar(
            debug["per_token"][loss_mask].float().mean(), key="mean_per_token"
        ),
        "mean_kl": finite_scalar(debug["kl"][loss_mask].float().mean(), key="mean_kl"),
        "mean_importance": finite_scalar(
            debug["importance"][loss_mask].float().mean(), key="mean_importance"
        ),
        "supervised_tokens": int(loss_mask.sum().item()),
    }
    if "loophole_self_conditioned" in debug:
        record.update(
            {
                "loophole_self_conditioned": bool(debug["loophole_self_conditioned"]),
                "loophole_input_rms": finite_scalar(
                    debug["loophole_input_rms"], key="loophole_input_rms"
                ),
                "loophole_output_rms": finite_scalar(
                    debug["loophole_output_rms"], key="loophole_output_rms"
                ),
            }
        )
    return record


def optimizer_children(optimizer):
    children = getattr(optimizer, "optimizers", None)
    return list(children) if children is not None else [optimizer]


def walk_tensors(value, path="root"):
    if torch.is_tensor(value):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from walk_tensors(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from walk_tensors(item, f"{path}[{index}]")


def optimizer_state_contract(optimizer, device: torch.device) -> dict:
    records = []
    for index, child in enumerate(optimizer_children(optimizer)):
        records.extend(walk_tensors(child.state, f"child[{index}].state"))
        groups = [
            {key: value for key, value in group.items() if key != "params"}
            for group in child.param_groups
        ]
        records.extend(walk_tensors(groups, f"child[{index}].groups"))
    wrong = [path for path, value in records if value.device != device]
    nonfinite = [
        path
        for path, value in records
        if (value.is_floating_point() or value.is_complex())
        and not bool(torch.isfinite(value).all().item())
    ]
    if wrong:
        raise ValueError(f"optimizer state is off-device: {wrong[:5]}")
    if nonfinite:
        raise FloatingPointError(f"optimizer state is non-finite: {nonfinite[:5]}")
    return {
        "tensor_count": len(records),
        "tensor_elements": sum(value.numel() for _, value in records),
        "tensor_bytes": sum(
            value.numel() * value.element_size() for _, value in records
        ),
        "all_on_device": True,
        "all_finite": True,
    }


def structure_fingerprint(value: Any, path="root") -> str:
    digest = hashlib.sha256()

    def visit(item, where):
        digest.update(f"{where}:{type(item).__name__}\n".encode())
        if torch.is_tensor(item):
            digest.update(tensor_fingerprint(item, key=where).encode())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                digest.update(repr(key).encode())
                visit(item[key], f"{where}.{key!r}")
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                visit(child, f"{where}[{index}]")
        else:
            digest.update(repr(item).encode())

    visit(value, path)
    return digest.hexdigest()


def optimizer_roundtrip(optimizer) -> dict:
    before = copy.deepcopy(optimizer.state_dict())
    before_fingerprint = structure_fingerprint(before)
    optimizer.load_state_dict(copy.deepcopy(before))
    after_fingerprint = structure_fingerprint(optimizer.state_dict())
    if before_fingerprint != after_fingerprint:
        raise ValueError("optimizer state round-trip changed state")
    return {"status": "passed", "state_sha256": before_fingerprint}


def parameter_group_contract(model, optimizer) -> list[dict]:
    names = {
        id(parameter): name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    flattened = []
    groups = []
    for index, group in enumerate(optimizer.param_groups):
        parameters = list(group["params"])
        flattened.extend(parameters)
        group_names = [names[id(parameter)] for parameter in parameters]
        groups.append(
            {
                "index": index,
                "parameter_tensors": len(parameters),
                "parameter_elements": sum(
                    parameter.numel() for parameter in parameters
                ),
                "parameter_names": group_names,
                "parameter_names_sha256": hashlib.sha256(
                    "\n".join(group_names).encode()
                ).hexdigest(),
            }
        )
    expected = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if len(flattened) != len(expected) or {id(value) for value in flattened} != {
        id(value) for value in expected
    }:
        raise ValueError("optimizer parameter groups are not complete and disjoint")
    return groups


def carry_contract(model, method: str) -> dict:
    carry = getattr(getattr(model, "backbone", None), "layer_norm", None)
    if method == "plain":
        if carry is not None:
            raise ValueError("plain DLMS unexpectedly exposes learned carry")
        return {"supported": False, "inference_modes": ["not-applicable"]}
    if not isinstance(carry, torch.nn.LayerNorm):
        raise TypeError("Loopholing model is missing its learned carry LayerNorm")
    tensors = {"weight": carry.weight.detach(), "bias": carry.bias.detach()}
    if not all(bool(torch.isfinite(value).all().item()) for value in tensors.values()):
        raise FloatingPointError("Loopholing learned carry is non-finite")
    nonzero = sum(int(torch.count_nonzero(value).item()) for value in tensors.values())
    if nonzero == 0:
        raise ValueError("Loopholing learned carry remained identically zero")
    return {
        "supported": True,
        "inference_modes": ["carry-on-native", "carry-off-posthoc-no-retraining"],
        "parameter_elements": sum(value.numel() for value in tensors.values()),
        "nonzero_elements": nonzero,
        "weight_rms": finite_scalar(
            tensors["weight"].float().square().mean().sqrt(), key="carry_weight_rms"
        ),
        "bias_rms": finite_scalar(
            tensors["bias"].float().square().mean().sqrt(), key="carry_bias_rms"
        ),
    }


def capture_dataloader_accounting(
    train_loader, *, batch_size: int, completed_steps: int, seconds: float
) -> dict:
    actual_batch = int(train_loader.batch_size)
    batches = len(train_loader)
    physical = len(train_loader.dataset)
    expected_batches, expected_examples = EXPECTED_CYCLING[batch_size]
    if (
        actual_batch != batch_size
        or batches != expected_batches
        or batches * actual_batch != expected_examples
        or physical != 600
        or not bool(train_loader.drop_last)
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError("actual official loader cycling differs from the E1 contract")
    return {
        "capture_point": "official-training-loader-after-source-batch-resolution",
        "physical_train_examples": physical,
        "train_batch_size": actual_batch,
        "drop_last": True,
        "batches_per_cycle": batches,
        "examples_per_complete_cycle": expected_examples,
        "discarded_examples_per_cycle": physical - expected_examples,
        "completed_steps": completed_steps,
        "completed_full_cycles": completed_steps // batches,
        "partial_cycle_steps": completed_steps % batches,
        "processed_examples": completed_steps * actual_batch,
        "steps_per_second": completed_steps / seconds,
        "examples_per_second": completed_steps * actual_batch / seconds,
        "cycled_more_than_once": completed_steps > batches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--submission-file", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--method", choices=("plain", "loopholing"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--official-result", required=True, type=Path)
    parser.add_argument("--telemetry-result", required=True, type=Path)
    parser.add_argument("--component-trace", required=True, type=Path)
    parser.add_argument("--optimizer-trace", required=True, type=Path)
    parser.add_argument("--trace-every", type=int, default=25)
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    source_path = args.submission_file.resolve()
    if sha256(source_path) != args.expected_source_sha256:
        raise ValueError("worker source differs from task-bound SHA-256")
    manifest = runner.load_manifest(manifest_path)
    if list(manifest.runtime.seeds) != [args.seed]:
        raise ValueError("manifest seed differs from task seed")
    if float(manifest.runtime.total_training_time_seconds) != 60.0:
        raise ValueError("campaign requires an exact 60-second official budget")
    data_policy = validate_train_only_root(manifest.data.data_root)

    for path in (
        args.official_result,
        args.telemetry_result,
        args.component_trace,
        args.optimizer_trace,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    component_handle = args.component_trace.open("w", encoding="utf-8")
    optimizer_handle = args.optimizer_trace.open("w", encoding="utf-8")
    holder: dict[str, Any] = {
        "draw_fingerprints": [],
        "self_conditioned": 0,
        "dummy_draws": 0,
    }
    wrapper_started = time.monotonic()
    original_load = runner._load_submission_file
    original_make = runner.make_dataloaders
    original_resize = runner._with_batch_size
    original_clip = torch.nn.utils.clip_grad_norm_
    clip_steps = 0

    def retained_make(config, device=None):
        result = original_make(config, device=device)
        if set(result) != {"train", "train_probe"}:
            raise ValueError(
                f"train-only runner exposed unexpected splits: {set(result)}"
            )
        holder["active_dataloaders"] = result
        return result

    def retained_resize(dataloaders, manifest_value, batch_size, eval_batch_size, seed):
        result = original_resize(
            dataloaders, manifest_value, batch_size, eval_batch_size, seed
        )
        holder["active_dataloaders"] = result
        holder["resize_called"] = True
        return result

    def retained_clip(parameters, max_norm, *positional, **keywords):
        nonlocal clip_steps
        value = original_clip(parameters, max_norm, *positional, **keywords)
        clip_steps += 1
        if clip_steps == 1 or clip_steps % args.trace_every == 0:
            preclip = finite_scalar(value, key="preclip_global_gradient_norm")
            bundle = holder.get("optimizer_bundle")
            if bundle is None:
                raise TypeError("optimizer bundle unavailable at clipping")
            optimizer_handle.write(
                json.dumps(
                    {
                        "step": clip_steps,
                        "preclip_global_gradient_norm": preclip,
                        "estimated_clipping_coefficient": min(
                            1.0, float(max_norm) / (preclip + 1e-6)
                        ),
                        "group_learning_rates": [
                            float(group["lr"])
                            for group in bundle.optimizer.param_groups
                        ],
                    },
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )
            optimizer_handle.flush()
        return value

    def instrumented_load(path):
        submission = original_load(path)
        original_build_model = submission.build_model
        original_build_optimizer = submission.build_optimizer
        original_token_loss = submission.token_training_loss
        if original_token_loss is None:
            raise TypeError("DLMS campaign requires token_training_loss")
        training_objective = original_token_loss.__globals__.get("training_objective")
        globals_dict = original_token_loss.__globals__
        if not callable(training_objective):
            raise TypeError("DLMS source does not expose training_objective")
        implementation = globals_dict.get("IMPLEMENTATION")
        expected = "dlms" if args.method == "plain" else "loopholing_dlms"
        if implementation != expected or globals_dict.get("ENDPOINT") != "p1":
            raise ValueError("source method/endpoint identity differs")
        calls = 0

        def retained_build_model(spec):
            model = original_build_model(spec)
            holder["model"] = model
            holder["initialization"] = shared_initialization_fingerprint(model)
            return model

        def retained_build_optimizer(model, spec):
            bundle = original_build_optimizer(model, spec)
            holder["optimizer_bundle"] = bundle
            holder["optimizer_groups"] = parameter_group_contract(
                model, bundle.optimizer
            )
            return bundle

        def diagnostic_token_loss(batch):
            nonlocal calls
            output = training_objective(batch)
            if not (
                isinstance(output, tuple)
                and len(output) == 2
                and isinstance(output[1], dict)
            ):
                raise TypeError(
                    "DLMS training_objective must return (loss, debug dict)"
                )
            loss, debug = output
            calls += 1
            if calls <= DRAW_PREFIX_CALLS:
                holder["draw_fingerprints"].append(
                    common_draw_fingerprint(batch, debug, calls)
                )
            if (
                calls == 1
                or calls <= DRAW_PREFIX_CALLS
                or calls % args.trace_every == 0
            ):
                component_handle.write(
                    json.dumps(
                        summarize_debug(
                            debug, loss, calls, time.monotonic() - wrapper_started
                        ),
                        sort_keys=True,
                        allow_nan=False,
                    )
                    + "\n"
                )
                component_handle.flush()
            if args.method == "loopholing":
                if "loophole_self_conditioned" not in debug:
                    raise KeyError("Loopholing pass telemetry is absent")
                holder["self_conditioned"] += int(
                    bool(debug["loophole_self_conditioned"])
                )
            else:
                if "loophole_self_conditioned" in debug:
                    raise ValueError("plain objective exposed Loopholing telemetry")
                # Match the one scalar Bernoulli consumed by Loopholing after all
                # time/corruption/prior draws in this call. The result is unused.
                torch.rand((), device=loss.device)
                holder["dummy_draws"] += 1
            holder["objective_calls"] = calls
            return loss

        return replace(
            submission,
            build_model=retained_build_model,
            build_optimizer=retained_build_optimizer,
            token_training_loss=diagnostic_token_loss,
        )

    runner.make_dataloaders = retained_make
    runner._with_batch_size = retained_resize
    runner._load_submission_file = instrumented_load
    torch.nn.utils.clip_grad_norm_ = retained_clip
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    try:
        official_result = runner.run_submission_file(
            source_path, manifest_path, include_structured_metrics=True
        )
        peak_allocated = int(torch.cuda.max_memory_allocated(0))
        peak_reserved = int(torch.cuda.max_memory_reserved(0))
    finally:
        torch.nn.utils.clip_grad_norm_ = original_clip
        runner.make_dataloaders = original_make
        runner._with_batch_size = original_resize
        runner._load_submission_file = original_load
        component_handle.close()
        optimizer_handle.close()

    if len(official_result.get("seeds", [])) != 1:
        raise ValueError("official result seed coverage changed")
    seed_result = official_result["seeds"][0]
    if (
        int(seed_result["seed"]) != args.seed
        or int(seed_result["training_batch_size"]) != args.batch_size
    ):
        raise ValueError("official result identity differs from task")
    model = holder.get("model")
    bundle = holder.get("optimizer_bundle")
    active = holder.get("active_dataloaders")
    if (
        not isinstance(model, torch.nn.Module)
        or bundle is None
        or not isinstance(active, dict)
    ):
        raise TypeError("instrumentation did not retain model/optimizer/loaders")
    calls = int(holder.get("objective_calls", 0))
    if calls != int(seed_result["completed_training_steps"]):
        raise ValueError("objective-call and completed-step counts differ")
    if len(holder["draw_fingerprints"]) != min(DRAW_PREFIX_CALLS, calls):
        raise ValueError("common-draw prefix coverage changed")
    if args.method == "plain" and int(holder["dummy_draws"]) != calls:
        raise ValueError("plain dummy-draw count differs from objective calls")
    self_conditioned = int(holder["self_conditioned"])
    pass_telemetry = {
        "objective_calls": calls,
        "gradient_denoise_passes": calls,
        "extra_no_grad_denoise_passes": self_conditioned,
        "total_training_denoise_passes": calls + self_conditioned,
        "empirical_self_condition_rate": self_conditioned / calls if calls else 0.0,
        "plain_unused_alignment_draws": int(holder["dummy_draws"]),
    }
    if (
        args.method == "loopholing"
        and abs(pass_telemetry["empirical_self_condition_rate"] - 0.9) > 0.03
    ):
        raise ValueError("empirical Loopholing self-conditioning rate missed tolerance")
    state_contract = optimizer_state_contract(bundle.optimizer, torch.device("cuda:0"))
    roundtrip = optimizer_roundtrip(bundle.optimizer)
    cycle = capture_dataloader_accounting(
        active["train"],
        batch_size=args.batch_size,
        completed_steps=int(seed_result["completed_training_steps"]),
        seconds=float(seed_result["training_seconds"]),
    )
    telemetry = {
        "schema_version": 1,
        "run_id": args.run_id,
        "method": args.method,
        "seed": args.seed,
        "instrumentation": "pinned-official-runner-dlms-debug-schema",
        "official_commit": OFFICIAL_COMMIT,
        "source_sha256": sha256(source_path),
        "manifest_sha256": sha256(manifest_path),
        "data_policy": data_policy,
        "official_result_sha256": None,
        "shared_initialization": holder["initialization"],
        "common_draw_prefix": holder["draw_fingerprints"],
        "plain_dummy_draw_policy": "one unused on-device scalar draw after each completed plain objective",
        "loopholing_pass_telemetry": pass_telemetry,
        "loopholing_carry": carry_contract(model, args.method),
        "dataloader_cycle_accounting": cycle,
        "optimizer_parameter_groups": holder["optimizer_groups"],
        "optimizer_state": state_contract,
        "optimizer_state_roundtrip": roundtrip,
        "torch_peak_memory_allocated_bytes_during_official_run": peak_allocated,
        "torch_peak_memory_reserved_bytes_during_official_run": peak_reserved,
        "component_trace_sha256": sha256(args.component_trace),
        "optimizer_trace_sha256": sha256(args.optimizer_trace),
        "resize_called": bool(holder.get("resize_called", False)),
    }
    atomic_json(args.official_result, official_result)
    telemetry["official_result_sha256"] = sha256(args.official_result)
    atomic_json(args.telemetry_result, telemetry)
    print(
        "TELEMETRY_JSON=" + json.dumps(telemetry, sort_keys=True, allow_nan=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
