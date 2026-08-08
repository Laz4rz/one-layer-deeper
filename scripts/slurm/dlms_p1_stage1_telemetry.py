#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Official Stage-1 DLMS telemetry plus development-only post-hoc inference diagnostics."""

from __future__ import annotations

import argparse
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
)
from dlms_p1_telemetry import (
    carry_contract,
    common_draw_fingerprint,
    finite_scalar,
    optimizer_roundtrip,
    optimizer_state_contract,
    parameter_group_contract,
    shared_initialization_fingerprint,
    summarize_debug,
    tensor_fingerprint,
)

from benchmark import runner
from benchmark.batches import prepare_batch
from benchmark.validation import (
    assert_state_versions_unchanged,
    capture_state_versions,
)

EXPECTED_DATA_SHA256 = {
    "dataset_config.json": "1f70c2309ce1f89a1f7b98863fd94392edc853b7355da27108f2f38dc11d4c08",
    "test.jsonl": "3cc1b5e56a9faeea0fe1b73c18083a1e86103b9e89df8b4788d922504a504dfd",
    "train.jsonl": "d64fae6d2077b40db4dd962624dfa9575a072e8fa4950470aeeff081b0cd3146",
}
DIAGNOSTIC_MODES = (
    ("native-call-ancestral-carry-on", "ancestral", "native", True),
    ("native-call-ancestral-carry-off", "ancestral", "native", False),
    ("ten-call-ancestral-carry-on", "ancestral", 10, True),
    ("ten-call-ancestral-carry-off", "ancestral", 10, False),
    ("ten-call-adaptive-carry-on", "adaptive", 10, True),
    ("ten-call-adaptive-carry-off", "adaptive", 10, False),
)
MODE_SEED_OFFSETS = {
    "ancestral-native": 100_000,
    "ancestral-10": 200_000,
    "adaptive-10": 300_000,
}


def count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def validate_development_root(path: str | Path) -> dict:
    root = Path(path).resolve()
    files = sorted(item.name for item in root.iterdir() if item.is_file())
    if files != sorted(EXPECTED_DATA_SHA256):
        raise ValueError(f"Stage-1 root exposes forbidden data files: {files}")
    observed = {name: sha256(root / name) for name in files}
    if observed != EXPECTED_DATA_SHA256:
        raise ValueError(f"Stage-1 development data hash changed: {observed}")
    train_count = count_lines(root / "train.jsonl")
    development_count = count_lines(root / "test.jsonl")
    if train_count != 600 or development_count != 100:
        raise ValueError("Stage-1 development split counts changed")
    return {
        "status": "sealed-train-plus-frozen-development-id",
        "physical_files": files,
        "file_sha256": observed,
        "train_examples": train_count,
        "development_examples": development_count,
        "loaded_splits": ["train", "development_id"],
        "evaluated_splits": ["development_id"],
        "confirmation_present": False,
        "ood_present": False,
        "hosted_access": False,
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


def rng_fingerprint(*, key: str) -> str:
    return tensor_fingerprint(torch.cuda.get_rng_state(0), key=key)


def diagnostic_seed(base_seed: int, mode: str, batch_index: int) -> int:
    if mode.startswith("native-call-ancestral-"):
        mode_key = "ancestral-native"
    elif mode.startswith("ten-call-ancestral-"):
        mode_key = "ancestral-10"
    elif mode.startswith("ten-call-adaptive-"):
        mode_key = "adaptive-10"
    else:
        raise ValueError(f"unknown diagnostic mode: {mode}")
    offset = MODE_SEED_OFFSETS[mode_key]
    return base_seed * 1_000_000 + offset + batch_index


@torch.inference_mode()
def sample_posthoc(
    model,
    *,
    method: str,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
    sampler: str,
    calls: int,
    carry_on: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    sequence, packed_attention, generation_mask = model._pack_prompt(
        prompt, prompt_mask
    )
    prior = model._sample_prior(sequence.shape, sequence.device)
    prior_fingerprint = tensor_fingerprint(prior, key="diagnostic_prior")
    sequence = torch.where(generation_mask, prior, sequence)
    batch_size = prompt.shape[0]
    latent = None
    endpoint = 0.0 if sampler == "ancestral" else 1e-4
    timesteps = torch.linspace(1 - 1e-4, endpoint, calls + 1, device=prompt.device)
    rng_before_calls = rng_fingerprint(key="diagnostic_rng_before_calls")
    for call in range(calls):
        time_value = timesteps[call].expand(batch_size)
        next_time = timesteps[call + 1].expand(batch_size)
        if method == "loopholing":
            previous = latent if carry_on else None
            logits, next_latent = model._denoise_sequence(
                sequence,
                packed_attention,
                time_value,
                previous_latent=previous,
                return_latent=True,
            )
            latent = next_latent if carry_on else None
        else:
            logits = model._denoise_sequence(sequence, packed_attention, time_value)
        if sampler == "ancestral":
            sequence = model._ancestral_update(
                sequence, generation_mask, logits, time_value, next_time
            )
        elif sampler == "adaptive":
            sequence, keep_going = model._adaptive_update(
                sequence, generation_mask, logits
            )
            if not keep_going:
                raise RuntimeError(
                    "p1 adaptive diagnostic stopped before its fixed call budget"
                )
        else:
            raise ValueError(f"unknown diagnostic sampler: {sampler}")
    return (
        sequence,
        generation_mask,
        {
            "prior_sha256": prior_fingerprint,
            "rng_before_calls_sha256": rng_before_calls,
            "rng_after_calls_sha256": rng_fingerprint(key="diagnostic_rng_after_calls"),
        },
    )


def labels_as_lists(targets: torch.Tensor) -> list[list[int]]:
    valid = targets.ne(-100)
    return [
        [int(token) for token in targets[row][valid[row]].detach().cpu().tolist()]
        for row in range(targets.shape[0])
    ]


@torch.inference_mode()
def evaluate_posthoc_mode(
    model,
    loader,
    device: torch.device,
    *,
    method: str,
    seed: int,
    mode: str,
    sampler: str,
    calls: int,
    carry_on: bool,
) -> dict:
    model.eval()
    correct = 0
    examples = 0
    support_invalid = 0
    eos_missing = 0
    syntax_invalid = 0
    empty_answer = 0
    length_mismatch = 0
    noncanonical_tail = 0
    predicted_lengths: dict[int, int] = {}
    random_fingerprints = []
    started = time.perf_counter()
    for batch_index, raw_batch in enumerate(loader):
        input_ids, targets, attention_mask, _ = prepare_batch(raw_batch, device)
        batch_seed = diagnostic_seed(seed, mode, batch_index)
        runner._configure_seed(batch_seed, device)
        sampled, generation_mask, fingerprints = sample_posthoc(
            model,
            method=method,
            prompt=input_ids,
            prompt_mask=attention_mask,
            sampler=sampler,
            calls=calls,
            carry_on=carry_on,
        )
        answers = model.extract_answer_tokens(sampled, generation_mask)
        labels = labels_as_lists(targets)
        for row, (answer, target) in enumerate(zip(answers, labels, strict=True)):
            answer = [int(token) for token in answer]
            suffix = [
                int(token)
                for token in sampled[row][generation_mask[row]].detach().cpu().tolist()
            ]
            examples += 1
            correct += int(answer == target)
            empty_answer += int(not answer)
            length_mismatch += int(len(answer) != len(target))
            predicted_lengths[len(answer)] = predicted_lengths.get(len(answer), 0) + 1
            support_invalid += int(
                any(token < 7 or token >= int(model.mask_id) for token in suffix)
            )
            try:
                eos_position = suffix.index(int(model.eos_id))
            except ValueError:
                eos_position = None
            eos_missing += int(eos_position is None)
            if eos_position is None:
                prefix, tail = suffix, []
            else:
                prefix, tail = suffix[:eos_position], suffix[eos_position + 1 :]
            syntax_ok = (
                eos_position is not None
                and bool(prefix)
                and all(7 <= token < int(model.eos_id) for token in prefix)
            )
            syntax_invalid += int(not syntax_ok)
            noncanonical_tail += int(
                eos_position is not None
                and any(token != int(model.pad_id) for token in tail)
            )
        random_fingerprints.append(
            {
                "batch_index": batch_index,
                "diagnostic_seed": batch_seed,
                "batch_examples": len(labels),
                **fingerprints,
            }
        )
    if examples != 100:
        raise ValueError(
            f"post-hoc diagnostic did not evaluate 100 development examples: {examples}"
        )
    return {
        "mode": mode,
        "sampler": sampler,
        "denoiser_calls": calls,
        "carry": "on"
        if carry_on and method == "loopholing"
        else "off"
        if not carry_on and method == "loopholing"
        else "not-applicable",
        "posthoc_no_retraining": True,
        "example_count": examples,
        "correct_examples": correct,
        "strict_exact_accuracy": correct / examples,
        "support_invalid_count": support_invalid,
        "eos_missing_count": eos_missing,
        "syntax_invalid_count": syntax_invalid,
        "syntax_valid_rate": 1.0 - syntax_invalid / examples,
        "empty_answer_count": empty_answer,
        "length_mismatch_count": length_mismatch,
        "length_match_rate": 1.0 - length_mismatch / examples,
        "noncanonical_post_eos_tail_count": noncanonical_tail,
        "predicted_length_histogram": {
            str(key): predicted_lengths[key] for key in sorted(predicted_lengths)
        },
        "common_random_fingerprints": random_fingerprints,
        "seconds": time.perf_counter() - started,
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
    data_policy = validate_development_root(manifest.data.data_root)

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
        if set(result) != {"train", "test"}:
            raise ValueError(
                f"development-only runner exposed unexpected splits: {set(result)}"
            )
        if len(result["train"].dataset) != 600 or len(result["test"].dataset) != 100:
            raise ValueError("development-only dataloader split counts changed")
        holder["active_dataloaders"] = result
        return result

    def retained_resize(dataloaders, manifest_value, batch_size, eval_batch_size, seed):
        result = original_resize(
            dataloaders, manifest_value, batch_size, eval_batch_size, seed
        )
        if set(result) != {"train", "test"}:
            raise ValueError("batch resolution exposed a forbidden split")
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
            holder["source_globals"] = globals_dict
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
        peak_official_allocated = int(torch.cuda.max_memory_allocated(0))
        peak_official_reserved = int(torch.cuda.max_memory_reserved(0))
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
    if set(seed_result.get("evaluation", {})) != {"test"}:
        raise ValueError("official result exposed a non-development split")
    native = seed_result["evaluation"]["test"]
    if int(native["example_count"]) != 100:
        raise ValueError(
            "official native evaluation did not cover 100 development examples"
        )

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

    model_versions = capture_state_versions(model)
    native_calls = int(model.sampling_steps)
    if native_calls <= 0:
        raise ValueError("source-native denoiser call count is not positive")
    diagnostics = []
    for mode, sampler, budget, carry_on in DIAGNOSTIC_MODES:
        diagnostic_calls = native_calls if budget == "native" else int(budget)
        diagnostics.append(
            evaluate_posthoc_mode(
                model,
                active["test"],
                torch.device("cuda:0"),
                method=args.method,
                seed=args.seed,
                mode=mode,
                sampler=sampler,
                calls=diagnostic_calls,
                carry_on=carry_on,
            )
        )
    assert_state_versions_unchanged(model, model_versions)
    if args.method == "plain":
        by_mode = {item["mode"]: item for item in diagnostics}
        for prefix in (
            "native-call-ancestral",
            "ten-call-ancestral",
            "ten-call-adaptive",
        ):
            left, right = by_mode[f"{prefix}-carry-on"], by_mode[f"{prefix}-carry-off"]
            keys = (
                "correct_examples",
                "syntax_invalid_count",
                "length_mismatch_count",
                "common_random_fingerprints",
            )
            if any(left[key] != right[key] for key in keys):
                raise ValueError(
                    f"plain carry-on/off no-op diagnostic differs: {prefix}"
                )

    state_contract = optimizer_state_contract(bundle.optimizer, torch.device("cuda:0"))
    roundtrip = optimizer_roundtrip(bundle.optimizer)
    cycle = capture_dataloader_accounting(
        active["train"],
        batch_size=args.batch_size,
        completed_steps=int(seed_result["completed_training_steps"]),
        seconds=float(seed_result["training_seconds"]),
    )
    carry = carry_contract(model, args.method)
    atomic_json(args.official_result, official_result)
    telemetry = {
        "schema_version": 2,
        "run_id": args.run_id,
        "method": args.method,
        "seed": args.seed,
        "instrumentation": "pinned-official-runner-dlms-stage1-development-debug-schema",
        "official_commit": OFFICIAL_COMMIT,
        "source_sha256": sha256(source_path),
        "manifest_sha256": sha256(manifest_path),
        "data_policy": data_policy,
        "official_result_sha256": sha256(args.official_result),
        "official_native_ancestral": {
            "sampler": "ancestral",
            "denoiser_calls": native_calls,
            "development_id": native,
        },
        "posthoc_inference_diagnostics": diagnostics,
        "shared_initialization": holder["initialization"],
        "common_draw_prefix": holder["draw_fingerprints"],
        "plain_dummy_draw_policy": "one unused on-device scalar draw after each completed plain objective",
        "loopholing_pass_telemetry": pass_telemetry,
        "loopholing_carry": carry,
        "dataloader_cycle_accounting": cycle,
        "optimizer_parameter_groups": holder["optimizer_groups"],
        "optimizer_state": state_contract,
        "optimizer_state_roundtrip": roundtrip,
        "torch_peak_memory_allocated_bytes_during_official_run": peak_official_allocated,
        "torch_peak_memory_reserved_bytes_during_official_run": peak_official_reserved,
        "torch_peak_memory_allocated_bytes_including_posthoc": int(
            torch.cuda.max_memory_allocated(0)
        ),
        "torch_peak_memory_reserved_bytes_including_posthoc": int(
            torch.cuda.max_memory_reserved(0)
        ),
        "component_trace_sha256": sha256(args.component_trace),
        "optimizer_trace_sha256": sha256(args.optimizer_trace),
        "resize_called": bool(holder.get("resize_called", False)),
        "confirmation_access": "prohibited-not-materialized",
        "ood_access": "prohibited-not-materialized",
        "hosted_access": False,
    }
    atomic_json(args.telemetry_result, telemetry)
    print(
        "TELEMETRY_JSON=" + json.dumps(telemetry, sort_keys=True, allow_nan=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
