#!/usr/bin/env python3
"""Evaluation-only NextLat inference-use worker for one retained checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from benchmark import ModelSpec
from data.counting import TokenizedCountingDataset
from data.squaring_mod import collate_squaring_mod

METHODS = (
    "baseline",
    "midpoint",
    "alternating",
    "blend-025",
    "blend-050",
    "carry-2",
)
EXPECTED_CALLS = {
    "baseline": (18, 0),
    "midpoint": (17, 1),
    "alternating": (9, 9),
    "blend-025": (18, 17),
    "blend-050": (18, 17),
    "carry-2": (6, 12),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_load(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os_getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def os_getpid() -> int:
    import os

    return os.getpid()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    value = tensor.detach().contiguous().cpu()
    return value.view(torch.uint8).numpy().tobytes()


def state_fingerprint(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor_bytes(tensor))
    return digest.hexdigest()


def versions(module: torch.nn.Module) -> tuple[tuple[str, int], ...]:
    values = list(module.named_parameters()) + list(module.named_buffers())
    return tuple((name, int(tensor._version)) for name, tensor in values)


def assert_unchanged_versions(module: torch.nn.Module, before, label: str) -> None:
    after = versions(module)
    if after != before:
        differences = [
            (left, right)
            for left, right in zip(before, after, strict=True)
            if left != right
        ]
        raise AssertionError(
            f"model state version changed during {label}: {differences[:5]}"
        )
    if module.training:
        raise AssertionError(f"model entered training mode during {label}")
    gradients = [
        name
        for name, parameter in module.named_parameters()
        if parameter.grad is not None
    ]
    if gradients:
        raise AssertionError(f"gradients appeared during {label}: {gradients[:5]}")


def rng_hashes(device: torch.device) -> dict[str, str]:
    return {
        "cpu": hashlib.sha256(tensor_bytes(torch.get_rng_state())).hexdigest(),
        "cuda": hashlib.sha256(
            tensor_bytes(torch.cuda.get_rng_state(device))
        ).hexdigest(),
    }


def seed_rng(seed: int, device: torch.device) -> dict[str, str]:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except ImportError:
        pass
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return rng_hashes(device)


class BoundaryAttestor:
    def __init__(self, device: torch.device):
        self.device = device
        self.records: list[dict[str, str]] = []

    def boundary(self, label: str) -> None:
        if len(self.records) >= 19:
            raise AssertionError("more than 19 RNG boundaries")
        expected = (
            "prior" if not self.records else f"update-{len(self.records) - 1:02d}"
        )
        if label != expected:
            raise AssertionError(f"RNG boundary {label!r} != expected {expected!r}")
        self.records.append({"label": label, **rng_hashes(self.device)})

    def finish(self) -> None:
        if len(self.records) != 19:
            raise AssertionError(
                f"expected 19 RNG boundaries, observed {len(self.records)}"
            )


class CallMeter:
    def __init__(self, device: torch.device, detailed: bool):
        self.device = device
        self.detailed = detailed
        self.full_count = 0
        self.transition_count = 0
        self.full_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.transition_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def _call(self, kind: str, function: Callable[[], Any]) -> Any:
        if kind == "full":
            self.full_count += 1
            events = self.full_events
        elif kind == "transition":
            self.transition_count += 1
            events = self.transition_events
        else:
            raise ValueError(kind)
        if not self.detailed:
            return function()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = function()
        end.record()
        events.append((start, end))
        return result

    def full(self, function: Callable[[], Any]) -> Any:
        return self._call("full", function)

    def transition(self, function: Callable[[], Any]) -> Any:
        return self._call("transition", function)

    def summary(self) -> dict[str, Any]:
        full_ms = [start.elapsed_time(end) for start, end in self.full_events]
        transition_ms = [
            start.elapsed_time(end) for start, end in self.transition_events
        ]
        return {
            "full_calls": self.full_count,
            "transition_calls": self.transition_count,
            "full_call_cuda_ms": full_ms,
            "transition_call_cuda_ms": transition_ms,
            "full_call_cuda_ms_sum": sum(full_ms),
            "transition_call_cuda_ms_sum": sum(transition_ms),
        }


def schedule(method: str, steps: int = 18) -> list[str]:
    if steps != 18:
        raise AssertionError(f"campaign requires exactly 18 steps, got {steps}")
    if method == "baseline" or method.startswith("blend-"):
        return ["F"] * steps
    if method == "midpoint":
        return ["F"] * 9 + ["T"] + ["F"] * 8
    if method == "alternating":
        return ["F" if index % 2 == 0 else "T" for index in range(steps)]
    if method == "carry-2":
        return [["F", "T", "T"][index % 3] for index in range(steps)]
    raise ValueError(f"unknown method {method!r}")


def blend_alpha(method: str) -> float | None:
    return {"blend-025": 0.25, "blend-050": 0.5}.get(method)


CHECK_FINITE = True


def finite(name: str, *tensors: torch.Tensor) -> None:
    if not CHECK_FINITE:
        return
    for tensor in tensors:
        if not bool(torch.isfinite(tensor).all().item()):
            raise FloatingPointError(f"non-finite tensor in {name}")


def target_condition(model, next_time: torch.Tensor, t_eps: float) -> torch.Tensor:
    sigma = -torch.log1p(-next_time.clamp(max=1 - t_eps))
    condition = F.silu(model.backbone.sigma_map(sigma))
    finite("target_condition", condition)
    return condition


def transition_prediction(
    model,
    transition_module,
    source_latent: torch.Tensor,
    sequence: torch.Tensor,
    next_time: torch.Tensor,
    t_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    condition = target_condition(model, next_time, t_eps)
    embeddings = model.backbone.vocab_embed(sequence)
    predicted_latent = transition_module(source_latent, embeddings, condition)
    predicted_logits = model.backbone.output_layer.decode_latent(
        predicted_latent, condition
    )
    finite("transition_prediction", embeddings, predicted_latent, predicted_logits)
    return predicted_logits, predicted_latent, condition


class ShadowAccumulator:
    def __init__(self):
        self.groups: dict[str, dict[str, float | int]] = {}

    def _group(self, name: str) -> dict[str, float | int]:
        return self.groups.setdefault(
            name,
            {
                "count": 0,
                "tv_sum": 0.0,
                "kl_sum": 0.0,
                "top1_sum": 0,
                "latent_error_sum": 0.0,
            },
        )

    def compare(
        self,
        name: str,
        teacher_logits: torch.Tensor,
        teacher_latent: torch.Tensor,
        student_logits: torch.Tensor,
        student_latent: torch.Tensor,
        mask: torch.Tensor,
        support_start: int,
        support_stop: int,
    ) -> None:
        teacher = teacher_logits.float()[..., support_start:support_stop][mask]
        student = student_logits.float()[..., support_start:support_stop][mask]
        teacher_probability = F.softmax(teacher, dim=-1)
        student_probability = F.softmax(student, dim=-1)
        teacher_log = F.log_softmax(teacher, dim=-1)
        student_log = F.log_softmax(student, dim=-1)
        tv = 0.5 * (teacher_probability - student_probability).abs().sum(dim=-1)
        kl = (teacher_probability * (teacher_log - student_log)).sum(dim=-1)
        top1 = teacher.argmax(dim=-1).eq(student.argmax(dim=-1))
        teacher_l = teacher_latent.float()[mask]
        student_l = student_latent.float()[mask]
        scale = teacher_l.square().mean(dim=-1).sqrt().clamp_min(1e-8)
        latent_error = (student_l - teacher_l).square().mean(dim=-1).sqrt() / scale
        finite(f"shadow-{name}", tv, kl, latent_error)
        group = self._group(name)
        group["count"] = int(group["count"]) + tv.numel()
        group["tv_sum"] = float(group["tv_sum"]) + float(tv.sum().item())
        group["kl_sum"] = float(group["kl_sum"]) + float(kl.sum().item())
        group["top1_sum"] = int(group["top1_sum"]) + int(top1.sum().item())
        group["latent_error_sum"] = float(group["latent_error_sum"]) + float(
            latent_error.sum().item()
        )

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, group in self.groups.items():
            count = int(group["count"])
            if count <= 0:
                raise AssertionError(f"empty shadow group {name}")
            result[name] = {
                **group,
                "decoder_tv": float(group["tv_sum"]) / count,
                "decoder_kl": float(group["kl_sum"]) / count,
                "top1_agreement": int(group["top1_sum"]) / count,
                "normalized_latent_error": float(group["latent_error_sum"]) / count,
            }
        return result


def generic_sampler(
    model,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
    method: str,
    meter: CallMeter,
    attestor: BoundaryAttestor | None,
    module,
    *,
    shadow_transition=None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any] | None]:
    sequence, packed_attention, generation_mask = model._pack_prompt(
        prompt, prompt_mask
    )
    if attestor is not None:
        attestor.boundary("prior")
    sequence = torch.where(
        generation_mask,
        model._sample_prior(sequence.shape, sequence.device),
        sequence,
    )
    batch = prompt.shape[0]
    steps = int(model.sampling_steps)
    providers = schedule(method, steps)
    timesteps = torch.linspace(
        1 - float(module.T_EPS), 0.0, steps + 1, device=prompt.device
    )
    alpha = blend_alpha(method)
    pending_logits: torch.Tensor | None = None
    pending_latent: torch.Tensor | None = None
    pending_shadow: dict[str, torch.Tensor] | None = None
    pending_two_step: dict[str, torch.Tensor] | None = None
    shadows = ShadowAccumulator() if shadow_transition is not None else None

    for step, provider in enumerate(providers):
        time_value = timesteps[step].expand(batch)
        next_time = timesteps[step + 1].expand(batch)
        if provider == "F":
            output = meter.full(
                lambda sequence=sequence, time_value=time_value: (
                    model._denoise_sequence(
                        sequence, packed_attention, time_value, return_latent=True
                    )
                )
            )
            fresh_logits, fresh_latent, _fresh_condition = output
            finite("full_denoiser", fresh_logits, fresh_latent, _fresh_condition)
            if shadows is not None:
                if pending_shadow is not None:
                    for control in (
                        "learned_one_step",
                        "identity_one_step",
                        "shuffled_one_step",
                    ):
                        shadows.compare(
                            control,
                            fresh_logits,
                            fresh_latent,
                            pending_shadow[f"{control}_logits"],
                            pending_shadow[f"{control}_latent"],
                            generation_mask,
                            int(module.ANSWER_TOKEN_START),
                            int(model.mask_id),
                        )
                if pending_two_step is not None:
                    shadows.compare(
                        "learned_two_step",
                        fresh_logits,
                        fresh_latent,
                        pending_two_step["logits"],
                        pending_two_step["latent"],
                        generation_mask,
                        int(module.ANSWER_TOKEN_START),
                        int(model.mask_id),
                    )
            logits = fresh_logits
            if alpha is not None and step:
                if pending_logits is None:
                    raise AssertionError("blend is missing its predicted logits")
                logits = (1 - alpha) * fresh_logits + alpha * pending_logits
                finite("blended_logits", logits)
            current_latent = fresh_latent
        else:
            if pending_logits is None or pending_latent is None:
                raise AssertionError(
                    f"transition provider missing state at step {step}"
                )
            logits, current_latent = pending_logits, pending_latent

        if attestor is not None:
            attestor.boundary(f"update-{step:02d}")
        sequence = model._ancestral_update(
            sequence, generation_mask, logits, time_value, next_time
        )

        # Build a two-step carry prediction along the unchanged all-full baseline
        # trajectory before replacing pending_shadow with the new one-step source.
        next_pending_two = None
        if shadows is not None and pending_shadow is not None and step + 1 < steps:
            two_logits, two_latent, _ = transition_prediction(
                model,
                model.transition,
                pending_shadow["learned_one_step_latent"],
                sequence,
                timesteps[step + 1].expand(batch),
                float(module.T_EPS),
            )
            next_pending_two = {"logits": two_logits, "latent": two_latent}

        needs_transition = step + 1 < steps and (
            alpha is not None or providers[step + 1] == "T"
        )
        pending_logits = None
        pending_latent = None
        if needs_transition:
            pending_logits, pending_latent, _ = meter.transition(
                lambda current_latent=current_latent, sequence=sequence, next_time=next_time: (
                    transition_prediction(
                        model,
                        model.transition,
                        current_latent,
                        sequence,
                        next_time,
                        float(module.T_EPS),
                    )
                )
            )

        if shadows is not None:
            pending_two_step = next_pending_two
            pending_shadow = None
            if step + 1 < steps:
                learned_logits, learned_latent, condition = transition_prediction(
                    model,
                    model.transition,
                    fresh_latent,
                    sequence,
                    timesteps[step + 1].expand(batch),
                    float(module.T_EPS),
                )
                identity_latent = fresh_latent
                identity_logits = model.backbone.output_layer.decode_latent(
                    identity_latent, condition
                )
                shuffled_logits, shuffled_latent, _ = transition_prediction(
                    model,
                    shadow_transition,
                    fresh_latent,
                    sequence,
                    timesteps[step + 1].expand(batch),
                    float(module.T_EPS),
                )
                finite("shadow-controls", identity_logits)
                pending_shadow = {
                    "learned_one_step_logits": learned_logits,
                    "learned_one_step_latent": learned_latent,
                    "identity_one_step_logits": identity_logits,
                    "identity_one_step_latent": identity_latent,
                    "shuffled_one_step_logits": shuffled_logits,
                    "shuffled_one_step_latent": shuffled_latent,
                }

    if attestor is not None:
        attestor.finish()
    return sequence, generation_mask, shadows.summary() if shadows is not None else None


@contextmanager
def source_instrumentation(model, meter: CallMeter, attestor: BoundaryAttestor | None):
    original_prior = model._sample_prior
    original_update = model._ancestral_update
    original_denoise = model._denoise_sequence
    update_index = 0

    def wrapped_prior(shape, device):
        if attestor is not None:
            attestor.boundary("prior")
        return original_prior(shape, device)

    def wrapped_update(sequence, generation_mask, logits, time_value, next_time):
        nonlocal update_index
        if attestor is not None:
            attestor.boundary(f"update-{update_index:02d}")
        update_index += 1
        return original_update(sequence, generation_mask, logits, time_value, next_time)

    def wrapped_denoise(tokens, attention_mask, time_value, return_latent=False):
        output = meter.full(
            lambda: original_denoise(tokens, attention_mask, time_value, return_latent)
        )
        check = output if isinstance(output, tuple) else (output,)
        finite("source_full_denoiser", *check)
        return output

    model._sample_prior = wrapped_prior
    model._ancestral_update = wrapped_update
    model._denoise_sequence = wrapped_denoise
    try:
        yield
    finally:
        model._sample_prior = original_prior
        model._ancestral_update = original_update
        model._denoise_sequence = original_denoise


def source_sampler(model, prompt, prompt_mask, meter, attestor):
    with source_instrumentation(model, meter, attestor):
        sampled, generation_mask = model._ancestral_sample(prompt, prompt_mask)
    if attestor is not None:
        attestor.finish()
    if meter.transition_count:
        raise AssertionError("source baseline unexpectedly called transition")
    return sampled, generation_mask, None


def sample_digest(sampled: torch.Tensor, generation_mask: torch.Tensor) -> str:
    digest = hashlib.sha256()
    digest.update(tensor_bytes(sampled))
    digest.update(tensor_bytes(generation_mask))
    return digest.hexdigest()


def evaluate_metrics(
    model, sampled, generation_mask, input_ids, labels, attention_mask, target_positions
):
    valid = labels.ne(-100)
    logits = model._sampled_tokens_to_logits(
        sampled, generation_mask, input_ids, attention_mask
    )
    rows = torch.arange(logits.shape[0], device=logits.device)[:, None]
    token_logits = logits[rows, target_positions.clamp_min(0)].float()
    public_rows = ((token_logits.argmax(dim=-1) == labels) | ~valid).all(dim=1)
    extracted = model.extract_answer_tokens(sampled, generation_mask)
    result: dict[str, Any] = {
        "example_count": len(extracted),
        "public_correct": int(public_rows.sum().item()),
        "strict_correct": 0,
        "syntax_invalid": 0,
        "length_mismatch": 0,
        "eos_missing": 0,
        "empty_answer": 0,
        "support_invalid": 0,
        "noncanonical_post_eos_tail": 0,
    }
    for row_index, answer in enumerate(extracted):
        answer = [int(token) for token in answer]
        target = [int(token) for token in labels[row_index][valid[row_index]].tolist()]
        suffix = [
            int(token)
            for token in sampled[row_index][generation_mask[row_index]]
            .detach()
            .cpu()
            .tolist()
        ]
        result["strict_correct"] += int(answer == target)
        result["length_mismatch"] += int(len(answer) != len(target))
        result["empty_answer"] += int(not answer)
        legal = all(7 <= token < int(model.mask_id) for token in suffix)
        result["support_invalid"] += int(not legal)
        try:
            eos_position = suffix.index(int(model.eos_id))
        except ValueError:
            eos_position = None
        result["eos_missing"] += int(eos_position is None)
        if eos_position is None:
            prefix, tail = suffix, []
        else:
            prefix, tail = suffix[:eos_position], suffix[eos_position + 1 :]
        syntax_ok = (
            eos_position is not None
            and bool(prefix)
            and all(7 <= token < int(model.eos_id) for token in prefix)
        )
        result["syntax_invalid"] += int(not syntax_ok)
        result["noncanonical_post_eos_tail"] += int(
            eos_position is not None
            and any(token != int(model.pad_id) for token in tail)
        )
    count = result["example_count"]
    if count != 100:
        raise AssertionError(
            f"development split must contain 100 examples, got {count}"
        )
    result.update(
        {
            "public_exact_accuracy": result["public_correct"] / count,
            "strict_exact_accuracy": result["strict_correct"] / count,
            "syntax_valid_rate": 1 - result["syntax_invalid"] / count,
            "length_match_rate": 1 - result["length_mismatch"] / count,
            "eos_missing_rate": result["eos_missing"] / count,
        }
    )
    return result


def run_once(
    model,
    module,
    prompt,
    prompt_mask,
    method: str,
    device: torch.device,
    *,
    attested: bool,
    detailed_timing: bool,
    shadow_transition=None,
):
    meter = CallMeter(device, detailed_timing)
    attestor = BoundaryAttestor(device) if attested else None
    torch.cuda.synchronize(device)
    if detailed_timing:
        torch.cuda.reset_peak_memory_stats(device)
        outer_start = torch.cuda.Event(enable_timing=True)
        outer_end = torch.cuda.Event(enable_timing=True)
        outer_start.record()
    else:
        outer_start = outer_end = None
    wall_started = time.perf_counter()
    global CHECK_FINITE
    previous_check_finite = CHECK_FINITE
    CHECK_FINITE = not detailed_timing
    try:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if method == "baseline":
                sampled, generation_mask, shadow = source_sampler(
                    model, prompt, prompt_mask, meter, attestor
                )
            else:
                sampled, generation_mask, shadow = generic_sampler(
                    model,
                    prompt,
                    prompt_mask,
                    method,
                    meter,
                    attestor,
                    module,
                    shadow_transition=shadow_transition,
                )
    finally:
        CHECK_FINITE = previous_check_finite
    if detailed_timing:
        outer_end.record()
    torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - wall_started) * 1000
    expected_full, expected_transition = EXPECTED_CALLS[method]
    if (meter.full_count, meter.transition_count) != (
        expected_full,
        expected_transition,
    ):
        raise AssertionError(
            f"{method} calls {(meter.full_count, meter.transition_count)} != "
            f"{(expected_full, expected_transition)}"
        )
    summary = meter.summary()
    summary.update(
        {
            "sampler_wall_ms": wall_ms,
            "sampler_cuda_ms": outer_start.elapsed_time(outer_end)
            if detailed_timing
            else None,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if detailed_timing
            else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
            if detailed_timing
            else None,
        }
    )
    return (
        sampled,
        generation_mask,
        summary,
        (attestor.records if attestor else None),
        shadow,
    )


def checkpoint_payload(path: Path, config: dict[str, Any], expected_sha: str):
    actual_sha = sha256_file(path)
    if actual_sha != expected_sha:
        raise AssertionError(f"checkpoint SHA mismatch: {actual_sha} != {expected_sha}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    exact_keys = {
        "run_id",
        "role",
        "variant",
        "official_commit",
        "seed",
        "source_sha256",
        "manifest_sha256",
        "model_state_dict",
    }
    if set(checkpoint) != exact_keys:
        raise AssertionError(f"checkpoint keys differ: {set(checkpoint)}")
    for key in (
        "run_id",
        "seed",
        "source_sha256",
        "manifest_sha256",
        "official_commit",
    ):
        if checkpoint[key] != config[key]:
            raise AssertionError(
                f"checkpoint {key}={checkpoint[key]!r} != {config[key]!r}"
            )
    if checkpoint["variant"] != "nextlat-full":
        raise AssertionError("primary checkpoint is not nextlat-full")
    state = checkpoint["model_state_dict"]
    if not isinstance(state, dict) or not state:
        raise TypeError("checkpoint model_state_dict is empty")
    if any(
        not bool(torch.isfinite(value).all().item())
        for value in state.values()
        if value.is_floating_point()
    ):
        raise FloatingPointError("checkpoint contains non-finite model state")
    return checkpoint, actual_sha


def aggregate_shadow(draw_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, dict[str, float | int]] = {}
    for summary in draw_summaries:
        for name, values in summary.items():
            target = totals.setdefault(
                name,
                {
                    "count": 0,
                    "tv_sum": 0.0,
                    "kl_sum": 0.0,
                    "top1_sum": 0,
                    "latent_error_sum": 0.0,
                },
            )
            for key in target:
                target[key] = target[key] + values[key]
    result = {}
    for name, values in totals.items():
        count = int(values["count"])
        result[name] = {
            **values,
            "decoder_tv": float(values["tv_sum"]) / count,
            "decoder_kl": float(values["kl_sum"]) / count,
            "top1_agreement": int(values["top1_sum"]) / count,
            "normalized_latent_error": float(values["latent_error_sum"]) / count,
        }
    return result


def self_test() -> None:
    assert schedule("baseline").count("F") == 18
    for method, expected in EXPECTED_CALLS.items():
        providers = schedule(method)
        full = providers.count("F")
        transition = 17 if method.startswith("blend-") else providers.count("T")
        assert (full, transition) == expected, (method, full, transition, expected)
    assert schedule("midpoint") == ["F"] * 9 + ["T"] + ["F"] * 8
    assert schedule("carry-2") == ["F", "T", "T"] * 6
    print("nextlat inference-use worker self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.run_root is None or args.checkpoint_id is None or args.output is None:
        parser.error("--run-root, --checkpoint-id, and --output are required")
    root = args.run_root.resolve()
    config = json_load(root / "configs" / "prespecification.json")
    if config["campaign"] != "nextlat-inference-use-development":
        raise AssertionError("wrong campaign configuration")
    matches = [
        item for item in config["checkpoints"] if item["id"] == args.checkpoint_id
    ]
    if len(matches) != 1:
        raise ValueError(f"checkpoint id coverage is {len(matches)}")
    item = matches[0]
    source_path = root / item["source"]
    data_path = root / config["development_split"]
    data_config_path = data_path.parent / "dataset_config.json"
    for path, expected in (
        (source_path, item["source_sha256"]),
        (data_path, config["development_sha256"]),
        (data_config_path, config["development_config_sha256"]),
        (Path(item["manifest_path"]), item["manifest_sha256"]),
    ):
        actual = sha256_file(path)
        if actual != expected:
            raise AssertionError(
                f"input SHA mismatch for {path}: {actual} != {expected}"
            )
    dataset_config = json_load(data_config_path)
    if (
        dataset_config.get("partition_role")
        != "training plus frozen development ID only"
    ):
        raise AssertionError("development dataset role changed")
    if dataset_config.get("confirmation_present") or dataset_config.get("ood_present"):
        raise AssertionError(
            "development snapshot unexpectedly exposes confirmation/OOD"
        )
    if dataset_config.get("split_counts", {}).get("test") != 100:
        raise AssertionError("development split count changed")

    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("worker requires exactly one visible CUDA GPU")
    if "H100" not in torch.cuda.get_device_name(device):
        raise RuntimeError(
            f"campaign requires H100, found {torch.cuda.get_device_name(device)}"
        )

    module = load_module(source_path, f"nextlat_source_{item['id'].replace('-', '_')}")
    if sha256_file(source_path) != item["source_sha256"]:
        raise AssertionError("source changed during import")
    seed_rng(0, device)
    model = module.SUBMISSION.build_model(
        ModelSpec(
            vocab_size=17, max_seq_len=13, maximum_model_state_elements=500_000_000
        )
    )
    model = model.to(device=device, dtype=torch.float32)
    checkpoint_path = Path(item["checkpoint_path"])
    checkpoint, checkpoint_sha = checkpoint_payload(
        checkpoint_path, item, item["checkpoint_sha256"]
    )
    incompatible = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AssertionError(f"strict load was incompatible: {incompatible}")
    del checkpoint
    model.eval()
    element_count = sum(value.numel() for value in model.state_dict().values())
    if element_count != int(config["expected_model_state_elements"]):
        raise AssertionError(f"model state elements {element_count} changed")
    if int(model.sampling_steps) != 18 or int(model.canvas_length) != 5:
        raise AssertionError("campaign requires canvas=5 and sampling_steps=18")

    shuffled_item = next(
        entry
        for entry in config["checkpoints"]
        if entry["id"] == item["shuffled_control_id"]
    )
    shuffled_checkpoint, shuffled_sha = checkpoint_payload(
        Path(shuffled_item["checkpoint_path"]),
        shuffled_item,
        shuffled_item["checkpoint_sha256"],
    )
    shuffled_transition = module.NextLatTransition()
    transition_state = {
        key.removeprefix("transition."): value
        for key, value in shuffled_checkpoint["model_state_dict"].items()
        if key.startswith("transition.")
    }
    incompatible = shuffled_transition.load_state_dict(transition_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AssertionError(f"shuffled transition strict load failed: {incompatible}")
    shuffled_transition = shuffled_transition.to(
        device=device, dtype=torch.float32
    ).eval()
    del shuffled_checkpoint, transition_state

    dataset = TokenizedCountingDataset(data_path.parent, "test")
    loader = DataLoader(
        dataset,
        batch_size=100,
        shuffle=False,
        collate_fn=collate_squaring_mod,
        num_workers=0,
    )
    batches = list(loader)
    if len(batches) != 1:
        raise AssertionError(
            f"development evaluation must be one batch, got {len(batches)}"
        )
    batch = batches[0]
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    target_positions = batch["target_positions"].to(device)

    initial_model_fingerprint = state_fingerprint(model)
    initial_shuffled_fingerprint = state_fingerprint(shuffled_transition)
    initial_versions = versions(model)
    initial_shuffled_versions = versions(shuffled_transition)

    # Warm every exact provider schedule at official development batch shape.
    for method_index, method in enumerate(METHODS):
        seed_rng(int(config["warmup_seed"]) + method_index, device)
        before = versions(model)
        run_once(
            model,
            module,
            input_ids,
            attention_mask,
            method,
            device,
            attested=False,
            detailed_timing=False,
        )
        assert_unchanged_versions(model, before, f"warmup-{method}")

    draw_results: list[dict[str, Any]] = []
    shadow_draws: list[dict[str, Any]] = []
    for draw_index, draw_seed in enumerate(config["development_draw_seeds"]):
        qualities: dict[str, dict[str, Any]] = {}
        sampled_outputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        # The exact unchanged source sampler is the quality baseline.
        initial_rng = seed_rng(int(draw_seed), device)
        before = versions(model)
        sampled, generation, calls, boundaries, _ = run_once(
            model,
            module,
            input_ids,
            attention_mask,
            "baseline",
            device,
            attested=True,
            detailed_timing=False,
        )
        assert_unchanged_versions(model, before, f"quality-{draw_index}-baseline")
        baseline_metrics = evaluate_metrics(
            model,
            sampled,
            generation,
            input_ids,
            labels,
            attention_mask,
            target_positions,
        )
        baseline_final_rng = rng_hashes(device)
        qualities["baseline"] = {
            "metrics": baseline_metrics,
            "quality_calls": calls,
            "rng_initial": initial_rng,
            "rng_boundaries": boundaries,
            "rng_final": baseline_final_rng,
            "sample_sha256": sample_digest(sampled, generation),
        }
        sampled_outputs["baseline"] = (sampled.clone(), generation.clone())

        # Replay all-F through the generic provider and audit one-/two-step shadows.
        replay_initial = seed_rng(int(draw_seed), device)
        before = versions(model)
        replay_meter = CallMeter(device, detailed=False)
        replay_attestor = BoundaryAttestor(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            replay_sampled, replay_generation, shadow = generic_sampler(
                model,
                input_ids,
                attention_mask,
                "baseline",
                replay_meter,
                replay_attestor,
                module,
                shadow_transition=shuffled_transition,
            )
        torch.cuda.synchronize(device)
        replay_final = rng_hashes(device)
        assert_unchanged_versions(model, before, f"generic-baseline-{draw_index}")
        if replay_initial != qualities["baseline"]["rng_initial"]:
            raise AssertionError("baseline replay initial RNG differs")
        if replay_attestor.records != boundaries or replay_final != baseline_final_rng:
            raise AssertionError("baseline replay RNG boundary attestation differs")
        if not torch.equal(replay_sampled, sampled) or not torch.equal(
            replay_generation, generation
        ):
            raise AssertionError(
                "generic all-full baseline does not replay source baseline"
            )
        if (replay_meter.full_count, replay_meter.transition_count) != (18, 0):
            raise AssertionError("generic baseline call schedule changed")
        if shadow is None:
            raise AssertionError("shadow audit missing")
        shadow_draws.append(shadow)

        for method in METHODS[1:]:
            initial_rng = seed_rng(int(draw_seed), device)
            before = versions(model)
            sampled, generation, calls, boundaries, _ = run_once(
                model,
                module,
                input_ids,
                attention_mask,
                method,
                device,
                attested=True,
                detailed_timing=False,
            )
            assert_unchanged_versions(model, before, f"quality-{draw_index}-{method}")
            final_rng = rng_hashes(device)
            if initial_rng != qualities["baseline"]["rng_initial"]:
                raise AssertionError(f"{method} initial RNG differs from baseline")
            if boundaries != qualities["baseline"]["rng_boundaries"]:
                raise AssertionError(f"{method} RNG boundaries differ from baseline")
            if final_rng != qualities["baseline"]["rng_final"]:
                raise AssertionError(f"{method} final RNG differs from baseline")
            qualities[method] = {
                "metrics": evaluate_metrics(
                    model,
                    sampled,
                    generation,
                    input_ids,
                    labels,
                    attention_mask,
                    target_positions,
                ),
                "quality_calls": calls,
                "rng_initial": initial_rng,
                "rng_boundaries": boundaries,
                "rng_final": final_rng,
                "sample_sha256": sample_digest(sampled, generation),
            }
            sampled_outputs[method] = (sampled.clone(), generation.clone())

        timings: dict[str, dict[str, Any]] = {}
        order = list(METHODS[draw_index % len(METHODS) :]) + list(
            METHODS[: draw_index % len(METHODS)]
        )
        for method in order:
            seed_rng(int(draw_seed), device)
            before = versions(model)
            sampled, generation, timing, _boundaries, _shadow = run_once(
                model,
                module,
                input_ids,
                attention_mask,
                method,
                device,
                attested=False,
                detailed_timing=True,
            )
            assert_unchanged_versions(model, before, f"timed-{draw_index}-{method}")
            expected_sampled, expected_generation = sampled_outputs[method]
            if not torch.equal(sampled, expected_sampled) or not torch.equal(
                generation, expected_generation
            ):
                raise AssertionError(f"timed {method} replay changed sampled output")
            metrics_started = time.perf_counter()
            timed_metrics = evaluate_metrics(
                model,
                sampled,
                generation,
                input_ids,
                labels,
                attention_mask,
                target_positions,
            )
            torch.cuda.synchronize(device)
            extraction_ms = (time.perf_counter() - metrics_started) * 1000
            if timed_metrics != qualities[method]["metrics"]:
                raise AssertionError(f"timed {method} replay changed metrics")
            timing["metric_extraction_wall_ms"] = extraction_ms
            timing["official_shaped_wall_ms"] = (
                timing["sampler_wall_ms"] + extraction_ms
            )
            timings[method] = timing

        draw_results.append(
            {
                "draw": draw_index,
                "seed": int(draw_seed),
                "timing_order": order,
                "baseline_replay_parity": True,
                "methods": {
                    method: {**qualities[method], "timing": timings[method]}
                    for method in METHODS
                },
                "shadow": shadow_draws[-1],
            }
        )
        atomic_json(
            args.output,
            {
                "status": "running",
                "checkpoint_id": item["id"],
                "completed_draws": len(draw_results),
                "draws": draw_results,
            },
        )
        print(f"completed {item['id']} draw {draw_index + 1}/16", flush=True)

    final_model_fingerprint = state_fingerprint(model)
    final_shuffled_fingerprint = state_fingerprint(shuffled_transition)
    if final_model_fingerprint != initial_model_fingerprint:
        raise AssertionError("model state fingerprint mutated")
    if final_shuffled_fingerprint != initial_shuffled_fingerprint:
        raise AssertionError("shuffled transition state fingerprint mutated")
    assert_unchanged_versions(model, initial_versions, "entire-campaign")
    assert_unchanged_versions(
        shuffled_transition, initial_shuffled_versions, "entire-shadow-campaign"
    )

    result = {
        "status": "completed",
        "campaign": config["campaign"],
        "checkpoint_id": item["id"],
        "family": item["family"],
        "seed": item["seed"],
        "source": str(source_path),
        "source_sha256": item["source_sha256"],
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "shuffled_control_id": shuffled_item["id"],
        "shuffled_checkpoint_sha256": shuffled_sha,
        "development_split": str(data_path),
        "development_sha256": config["development_sha256"],
        "draw_count": len(draw_results),
        "draw_seeds": config["development_draw_seeds"],
        "methods": list(METHODS),
        "expected_calls": {key: list(value) for key, value in EXPECTED_CALLS.items()},
        "model_state_elements": element_count,
        "model_state_fingerprint_before": initial_model_fingerprint,
        "model_state_fingerprint_after": final_model_fingerprint,
        "state_mutation_check": "passed",
        "baseline_replay_parity": "passed_all_draws",
        "crn_boundary_attestation": "passed_all_methods_all_draws_19_boundaries_plus_final",
        "shadow": aggregate_shadow(shadow_draws),
        "draws": draw_results,
        "gpu": {
            "name": torch.cuda.get_device_name(device),
            "uuid": str(
                getattr(torch.cuda.get_device_properties(device), "uuid", "unavailable")
            ),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
    }
    atomic_json(args.output, result)
    print(
        "NEXTLAT_INFERENCE_USE_RESULT="
        + json.dumps(
            {
                "checkpoint_id": item["id"],
                "status": "completed",
                "draws": len(draw_results),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
