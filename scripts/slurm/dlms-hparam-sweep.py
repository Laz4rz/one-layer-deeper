#!/usr/bin/env python3
"""Train one DLMS sweep cell and evaluate its configured samplers."""

from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import random
import time
from types import ModuleType

import numpy as np
import torch

from benchmark import ModelSpec, OptimizerSpec, TokenLossBatch, count_model_state_elements
from benchmark.batches import prepare_batch
from benchmark.manifest import load_manifest
from data import infer_max_seq_len, infer_vocab_size, make_dataloaders


PLAIN_SAMPLERS = (
    "parallel_argmax",
    "left_to_right",
    "right_to_left",
    "adaptive",
    "ancestral",
)
LOOPHOLING_SAMPLERS = ("ancestral", "adaptive")
P1_SAMPLERS = ("ancestral", "adaptive")
SPLIT_SEED_OFFSETS = {"train": 0, "test": 10_000, "ood": 20_000}
SAMPLER_SEED_OFFSETS = {
    "parallel_argmax": 0,
    "left_to_right": 100_000,
    "right_to_left": 200_000,
    "adaptive": 300_000,
    "ancestral": 400_000,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-file", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-workdir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--task", default="easy1")
    parser.add_argument("--endpoint", choices=("p0", "p1"), default="p0")
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--depth", required=True, type=int)
    parser.add_argument("--heads", required=True, type=int)
    parser.add_argument("--learning-rate", required=True, type=float)
    parser.add_argument("--pad-loss-weight", required=True, type=float)
    parser.add_argument("--seed", default=74, type=int)
    parser.add_argument("--training-seconds", default=60.0, type=float)
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--eval-batch-size", default=256, type=int)
    parser.add_argument("--sampling-budget", default=10, type=int)
    parser.add_argument("--canvas-length", default=5, type=int)
    parser.add_argument(
        "--samplers",
        default="",
        help="Optional comma-separated sampler override",
    )
    parser.add_argument("--trace-every", default=10, type=int)
    parser.add_argument("--max-steps", default=1_000_000, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    return parser.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_submission_module(path: Path) -> ModuleType:
    module_name = f"one_layer_deeper_{path.parent.name}_submission"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load submission module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.IMPLEMENTATION not in {"dlms", "loopholing_dlms"}:
        raise ValueError(f"unknown submission implementation: {module.IMPLEMENTATION!r}")
    return module


def configure_module(module: ModuleType, args: argparse.Namespace) -> None:
    module.ENDPOINT = args.endpoint
    module.D_MODEL = args.width
    module.COND_DIM = 128
    module.NUM_BLOCKS = args.depth
    module.NUM_HEADS = args.heads
    module.MLP_RATIO = 4
    module.T_EPS = 1e-4
    module.MIN_LOSS_WEIGHT = 0.1
    module.MAX_LOSS_WEIGHT = 1.0
    module.PAD_LOSS_WEIGHT = args.pad_loss_weight
    module.PAD_CORRUPTION_RATE = 0.5
    module.LEARNING_RATE = args.learning_rate
    module.WEIGHT_DECAY = 0.03
    module.BETAS = (0.9, 0.98)
    module.ADAM_EPS = 1e-6
    module.WARMUP_STEPS = 30
    module.MAX_STEPS = args.max_steps
    module.LR_MIN_FACTOR = 0.1
    module.TRAIN_BATCH_SIZE = args.batch_size
    module.EVAL_BATCH_SIZE = args.eval_batch_size
    module.GRADIENT_ACCUMULATION_STEPS = 1
    module.CANVAS_LENGTH = args.canvas_length
    module.SAMPLING_STEPS = args.sampling_budget
    module.INFERENCE_SAMPLER = "ancestral"
    module.TIME_CONDITIONING = args.endpoint == "p1"
    module.LR_SCHEDULE = "cosine"
    module.SCHEDULER_TOTAL_STEPS = 100_000
    module.WSD_DECAY_FRACTION = 0.2
    if module.IMPLEMENTATION == "loopholing_dlms":
        module.LOOPHOLE_SELF_COND_RATE = 0.9


def resolve_data_root(manifest, manifest_path: Path, data_workdir: Path) -> Path:
    relative = Path(manifest.data.data_root)
    candidates = (manifest_path.parents[2] / relative, data_workdir / relative)
    for candidate in candidates:
        if (candidate / "train.jsonl").is_file():
            return candidate
    raise FileNotFoundError(f"dataset not found in {candidates}")


def mean_at(values: torch.Tensor, mask: torch.Tensor) -> float | None:
    if not bool(mask.any()):
        return None
    return float(values[mask].float().mean().detach())


def trace_row(
    module: ModuleType,
    model,
    debug: dict,
    *,
    step: int,
    loss: torch.Tensor,
    grad_norm: float,
    learning_rate: float,
    elapsed_seconds: float,
    examples_processed: int,
) -> dict:
    loss_mask = debug["loss_mask"]
    clean = debug["clean"]
    pad_mask = loss_mask & clean.eq(model.pad_id)
    nonpad_mask = loss_mask & ~clean.eq(model.pad_id)
    digit_mask = loss_mask & clean.ge(module.ANSWER_TOKEN_START) & clean.lt(model.eos_id)
    eos_mask = loss_mask & clean.eq(model.eos_id)
    base_per_token = debug["loss_weights"] * (debug["kl"] + debug["importance"])
    weighted_per_token = debug["per_token"]
    predicted = model._forbid_mask(debug["denoise_logits"]).float().argmax(dim=-1)

    row = {
        "step": step,
        "elapsed_seconds": elapsed_seconds,
        "examples_processed": examples_processed,
        "loss": float(loss.detach()),
        "pad_loss_unweighted": mean_at(base_per_token, pad_mask),
        "pad_loss_weighted": mean_at(weighted_per_token, pad_mask),
        "nonpad_loss": mean_at(base_per_token, nonpad_mask),
        "digit_loss": mean_at(base_per_token, digit_mask),
        "eos_loss": mean_at(base_per_token, eos_mask),
        "supervised_token_accuracy": mean_at(predicted.eq(clean).float(), loss_mask),
        "pad_token_accuracy": mean_at(predicted.eq(clean).float(), pad_mask),
        "nonpad_token_accuracy": mean_at(predicted.eq(clean).float(), nonpad_mask),
        "pad_token_fraction": float(pad_mask.sum() / loss_mask.sum()),
        "grad_norm": grad_norm,
        "learning_rate": learning_rate,
    }
    if module.IMPLEMENTATION == "loopholing_dlms":
        row["loophole_self_conditioned"] = bool(debug["loophole_self_conditioned"])
        row["loophole_input_rms"] = debug["loophole_input_rms"]
        row["loophole_output_rms"] = debug["loophole_output_rms"]
    return row


def denoise(
    module: ModuleType,
    model,
    sequence: torch.Tensor,
    attention_mask: torch.Tensor,
    time_value: torch.Tensor,
    latent: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if module.IMPLEMENTATION == "loopholing_dlms":
        return model._denoise_sequence(
            sequence,
            attention_mask,
            time_value,
            previous_latent=latent,
            return_latent=True,
        )
    return model._denoise_sequence(sequence, attention_mask, time_value), None


@torch.inference_mode()
def sample_sequence(
    module: ModuleType,
    model,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    sampler: str,
    budget: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    sequence, packed_attention, generation_mask = model._pack_prompt(prompt, prompt_mask)
    prior = (
        torch.full_like(sequence, model.mask_id)
        if model.endpoint == "p0"
        else model._sample_prior(sequence.shape, sequence.device)
    )
    sequence = torch.where(generation_mask, prior, sequence)
    batch_size = prompt.shape[0]
    latent = None

    if sampler == "parallel_argmax":
        if budget != 1:
            raise ValueError("parallel_argmax requires exactly one denoiser call")
        time_value = torch.full(
            (batch_size,), 1 - module.T_EPS, device=prompt.device
        )
        logits, _ = denoise(
            module, model, sequence, packed_attention, time_value, latent
        )
        predicted = model._forbid_mask(logits).float().argmax(dim=-1)
        sequence = torch.where(generation_mask, predicted, sequence)
        calls = 1
    else:
        endpoint_time = 0.0 if sampler == "ancestral" else module.T_EPS
        timesteps = torch.linspace(
            1 - module.T_EPS,
            endpoint_time,
            budget + 1,
            device=prompt.device,
        )
        for call_index in range(budget):
            time_value = timesteps[call_index].expand(batch_size)
            next_time = timesteps[call_index + 1].expand(batch_size)
            logits, latent = denoise(
                module, model, sequence, packed_attention, time_value, latent
            )
            if sampler == "ancestral":
                sequence = model._ancestral_update(
                    sequence,
                    generation_mask,
                    logits,
                    time_value,
                    next_time,
                )
                continue
            if sampler == "adaptive":
                sequence, _ = model._adaptive_update(
                    sequence, generation_mask, logits
                )
                continue

            predicted = model._forbid_mask(logits).float().argmax(dim=-1)
            unresolved = generation_mask & sequence.eq(model.mask_id)
            has_unresolved = unresolved.any(dim=1)
            if sampler == "left_to_right":
                selected = unresolved.float().argmax(dim=1)
            elif sampler == "right_to_left":
                reversed_selected = unresolved.flip(1).float().argmax(dim=1)
                selected = sequence.shape[1] - 1 - reversed_selected
            else:
                raise ValueError(f"unknown sampler: {sampler!r}")
            rows = has_unresolved.nonzero(as_tuple=True)[0]
            sequence[rows, selected[rows]] = predicted[rows, selected[rows]]
        calls = budget

    if bool((sequence.eq(model.mask_id) & generation_mask).any()):
        raise RuntimeError(f"{sampler} returned an incomplete generated suffix")
    return sequence, generation_mask, calls


def target_lists(labels: torch.Tensor) -> list[list[int]]:
    valid = labels.ne(-100)
    return [
        [int(token) for token in labels[row][valid[row]].detach().cpu().tolist()]
        for row in range(labels.shape[0])
    ]


@torch.inference_mode()
def strict_evaluation(
    module: ModuleType,
    model,
    loader,
    device: torch.device,
    *,
    sampler: str,
    budget: int,
    seed: int,
) -> dict:
    model.eval()
    correct = 0
    total = 0
    calls = set()
    started = time.perf_counter()
    for batch_index, raw_batch in enumerate(loader):
        input_ids, labels, attention_mask, _ = prepare_batch(raw_batch, device)
        seed_all(seed + batch_index)
        sampled, generation_mask, used_calls = sample_sequence(
            module,
            model,
            input_ids,
            attention_mask,
            sampler=sampler,
            budget=budget,
        )
        predictions = model.extract_answer_tokens(sampled, generation_mask)
        targets = target_lists(labels)
        correct += sum(
            prediction == target
            for prediction, target in zip(predictions, targets, strict=True)
        )
        total += len(targets)
        calls.add(used_calls)
    if len(calls) != 1:
        raise RuntimeError(f"inconsistent denoiser-call counts: {sorted(calls)}")
    return {
        "correct": correct,
        "total": total,
        "strict_exact_accuracy": correct / total,
        "denoiser_calls": calls.pop(),
        "seconds": time.perf_counter() - started,
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("DLMS sweep runner requires CUDA")
    if args.width % args.heads or (args.width // args.heads) % 2:
        raise ValueError("width/head combination is incompatible with rotary attention")
    if args.pad_loss_weight < 0:
        raise ValueError("PAD loss weight must be non-negative")
    if args.sampling_budget <= 0 or args.canvas_length <= 0:
        raise ValueError("sampling budget and canvas length must be positive")
    if args.training_seconds <= 0 or args.trace_every <= 0:
        raise ValueError("training seconds and trace interval must be positive")

    seed_all(args.seed)
    device = torch.device("cuda:0")
    module = load_submission_module(args.submission_file)
    configure_module(module, args)

    manifest = load_manifest(args.manifest)
    data_root = resolve_data_root(manifest, args.manifest, args.data_workdir)
    train_data = replace(
        manifest.data,
        data_root=str(data_root),
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=0,
        pin_memory=True,
        seed=args.seed,
    )
    evaluation_data = replace(
        train_data,
        shuffle_train=False,
        shuffle_eval=False,
        drop_last=False,
    )
    loaders = make_dataloaders(train_data, device=device)
    evaluation_loaders = make_dataloaders(evaluation_data, device=device)
    train_iterator = iter(loaders["train"])

    model_spec = ModelSpec(
        vocab_size=infer_vocab_size(train_data),
        max_seq_len=infer_max_seq_len(train_data),
        maximum_model_state_elements=manifest.model_state.maximum_elements,
    )
    model = module.build_model(model_spec).to(device)
    bundle = module.build_optimizer(
        model,
        OptimizerSpec(args.training_seconds, device.type),
    )
    if args.samplers:
        samplers = tuple(item.strip() for item in args.samplers.split(",") if item.strip())
        unknown_samplers = set(samplers) - set(SAMPLER_SEED_OFFSETS)
        if unknown_samplers:
            raise ValueError(f"unknown sampler overrides: {sorted(unknown_samplers)}")
    else:
        samplers = (
            P1_SAMPLERS
            if args.endpoint == "p1"
            else (
                LOOPHOLING_SAMPLERS
                if module.IMPLEMENTATION == "loopholing_dlms"
                else PLAIN_SAMPLERS
            )
        )
    config = {
        "run_id": args.run_id,
        "task": args.task,
        "endpoint": args.endpoint,
        "implementation": module.IMPLEMENTATION,
        "width": args.width,
        "depth": args.depth,
        "heads": args.heads,
        "parameters": count_model_state_elements(model),
        "learning_rate": args.learning_rate,
        "pad_loss_weight": args.pad_loss_weight,
        "pad_corruption_rate": module.PAD_CORRUPTION_RATE,
        "seed": args.seed,
        "training_budget_seconds": args.training_seconds,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "sampling_budget": args.sampling_budget,
        "canvas_length": args.canvas_length,
        "parallel_argmax_budget": 1,
        "samplers": list(samplers),
        "trace_every_steps": args.trace_every,
        "submission_file": str(args.submission_file),
        "manifest": str(args.manifest),
        "data_root": str(data_root),
        "split_contract": {
            split: f"full {len(evaluation_loaders[split].dataset)}-example {label} split"
            for split, label in (
                ("train", "training"),
                ("test", "ID"),
                ("ood", "OOD"),
            )
        },
    }
    print(json.dumps({"event": "config", **config}, sort_keys=True), flush=True)

    trace = []
    step = 0
    examples_processed = 0
    started = time.perf_counter()
    deadline = started + args.training_seconds
    final_context = None
    model.train()
    while step < args.max_steps and time.perf_counter() < deadline:
        try:
            raw_batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(loaders["train"])
            raw_batch = next(train_iterator)
        input_ids, labels, attention_mask, target_positions = prepare_batch(
            raw_batch, device
        )
        valid = labels.ne(-100)
        bundle.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            public_logits, auxiliary = model(input_ids, attention_mask)
            loss, debug = module.training_objective(
                TokenLossBatch(
                    public_logits,
                    labels,
                    valid,
                    target_positions,
                    auxiliary,
                )
            )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite training loss at step {step + 1}")
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), manifest.runtime.grad_clip
            )
        )
        bundle.optimizer.step()
        if bundle.scheduler is not None:
            bundle.scheduler.step()

        step += 1
        examples_processed += input_ids.shape[0]
        elapsed = time.perf_counter() - started
        final_context = (debug, loss, grad_norm, elapsed)
        if step == 1 or step % args.trace_every == 0:
            row = trace_row(
                module,
                model,
                debug,
                step=step,
                loss=loss,
                grad_norm=grad_norm,
                learning_rate=bundle.optimizer.param_groups[0]["lr"],
                elapsed_seconds=elapsed,
                examples_processed=examples_processed,
            )
            trace.append(row)
            print(json.dumps({"event": "train", **row}, sort_keys=True), flush=True)

    if final_context is None:
        raise RuntimeError("training budget elapsed before one complete optimizer step")
    if trace[-1]["step"] != step:
        debug, loss, grad_norm, elapsed = final_context
        row = trace_row(
            module,
            model,
            debug,
            step=step,
            loss=loss,
            grad_norm=grad_norm,
            learning_rate=bundle.optimizer.param_groups[0]["lr"],
            elapsed_seconds=elapsed,
            examples_processed=examples_processed,
        )
        trace.append(row)
        print(json.dumps({"event": "train", **row}, sort_keys=True), flush=True)
    training_seconds = time.perf_counter() - started

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": bundle.optimizer.state_dict(),
            "scheduler_state_dict": (
                bundle.scheduler.state_dict() if bundle.scheduler is not None else None
            ),
            "step": step,
            "examples_processed": examples_processed,
            "config": config,
        },
        args.checkpoint,
    )

    evaluations = []
    for sampler in samplers:
        budget = 1 if sampler == "parallel_argmax" else args.sampling_budget
        for split in ("train", "test", "ood"):
            metrics = strict_evaluation(
                module,
                model,
                evaluation_loaders[split],
                device,
                sampler=sampler,
                budget=budget,
                seed=(
                    args.seed
                    + SPLIT_SEED_OFFSETS[split]
                    + SAMPLER_SEED_OFFSETS[sampler]
                ),
            )
            row = {"sampler": sampler, "split": split, **metrics}
            evaluations.append(row)
            print(json.dumps({"event": "eval", **row}, sort_keys=True), flush=True)

    result = {
        "status": "completed",
        "config": config,
        "training_trace": trace,
        "completed_training_steps": step,
        "training_examples_processed": examples_processed,
        "training_seconds": training_seconds,
        "final_train_loss": trace[-1]["loss"],
        "evaluations": evaluations,
        "checkpoint": str(args.checkpoint),
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("RESULT_JSON=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
