#!/usr/bin/env python3
"""Train one recurrent-DLM pilot cell and evaluate inner/outer compute pairs."""

from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import random
import re
import time
from types import ModuleType

import numpy as np
import torch

from benchmark import ModelSpec, OptimizerSpec, TokenLossBatch, count_model_state_elements
from benchmark.batches import prepare_batch
from benchmark.manifest import load_manifest
from data import infer_max_seq_len, infer_vocab_size, make_dataloaders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-file", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-workdir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--endpoint", required=True, choices=("p0", "p1"))
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--physical-blocks", required=True, type=int)
    parser.add_argument("--inner-recurrence", required=True, type=int)
    parser.add_argument("--use-loopholing", required=True, choices=(0, 1), type=int)
    parser.add_argument("--heads", default=8, type=int)
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--steps", default=1000, type=int)
    parser.add_argument("--batch-size", default=512, type=int)
    parser.add_argument("--eval-examples", default=512, type=int)
    parser.add_argument("--learning-rate", default=1e-4, type=float)
    parser.add_argument("--warmup-steps", default=10, type=int)
    parser.add_argument("--pad-corruption-rate", default=0.01, type=float)
    parser.add_argument("--self-condition-rate", default=0.9, type=float)
    parser.add_argument(
        "--eval-pairs",
        default="1x1,1x2,1x4,1x8,1x15,2x1,2x2,2x4,2x8,2x15,4x1,4x2,4x4,4x8,8x1,8x2,8x4",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--submission-snapshot", required=True, type=Path)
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
    if module.IMPLEMENTATION != "recurrent_dlms":
        raise ValueError(f"unknown submission implementation: {module.IMPLEMENTATION!r}")
    return module


def configure_module(module: ModuleType, args: argparse.Namespace) -> None:
    module.ENDPOINT = args.endpoint
    module.D_MODEL = args.width
    module.COND_DIM = 128
    module.PHYSICAL_BLOCKS = args.physical_blocks
    module.DENOISER_RECURRENCE = args.inner_recurrence
    module.INFERENCE_DENOISER_RECURRENCE = args.inner_recurrence
    module.LOOP_SIGNAL_SCALE = 1.0
    module.NUM_HEADS = args.heads
    module.MLP_RATIO = 4
    module.CANVAS_LENGTH = 5
    module.SAMPLING_STEPS = None
    module.INFERENCE_SAMPLER = "adaptive"
    module.TIME_CONDITIONING = args.endpoint == "p1"
    module.USE_LOOPHOLING = bool(args.use_loopholing)
    module.LOOPHOLE_SELF_COND_RATE = args.self_condition_rate
    module.T_EPS = 1e-4
    module.MIN_LOSS_WEIGHT = 0.1
    module.MAX_LOSS_WEIGHT = 1.0
    module.PAD_LOSS_WEIGHT = 1.0
    module.PAD_CORRUPTION_RATE = args.pad_corruption_rate
    module.LEARNING_RATE = args.learning_rate
    module.WEIGHT_DECAY = 0.03
    module.BETAS = (0.9, 0.98)
    module.ADAM_EPS = 1e-6
    module.LR_SCHEDULE = "cosine"
    module.WARMUP_STEPS = args.warmup_steps
    module.MAX_STEPS = args.steps
    module.SCHEDULER_TOTAL_STEPS = args.steps
    module.LR_MIN_FACTOR = 0.1
    module.WSD_DECAY_FRACTION = 0.2
    module.TRAIN_BATCH_SIZE = args.batch_size
    module.EVAL_BATCH_SIZE = args.batch_size
    module.GRADIENT_ACCUMULATION_STEPS = 1


def write_configured_submission(
    source: Path, destination: Path, args: argparse.Namespace
) -> None:
    replacements = {
        "ENDPOINT": repr(args.endpoint),
        "D_MODEL": str(args.width),
        "PHYSICAL_BLOCKS": str(args.physical_blocks),
        "DENOISER_RECURRENCE": str(args.inner_recurrence),
        "INFERENCE_DENOISER_RECURRENCE": str(args.inner_recurrence),
        "NUM_HEADS": str(args.heads),
        "PAD_CORRUPTION_RATE": repr(args.pad_corruption_rate),
        "LEARNING_RATE": repr(args.learning_rate),
        "WARMUP_STEPS": str(args.warmup_steps),
        "MAX_STEPS": str(args.steps),
        "SCHEDULER_TOTAL_STEPS": str(args.steps),
        "TRAIN_BATCH_SIZE": str(args.batch_size),
        "EVAL_BATCH_SIZE": str(args.batch_size),
        "USE_LOOPHOLING": repr(bool(args.use_loopholing)),
        "LOOPHOLE_SELF_COND_RATE": repr(args.self_condition_rate),
    }
    text = source.read_text(encoding="utf-8")
    for name, value in replacements.items():
        text, count = re.subn(
            rf"(?m)^{name} = .+$", f"{name} = {value}", text, count=1
        )
        if count != 1:
            raise ValueError(f"could not snapshot knob {name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")


def resolve_data_root(manifest, manifest_path: Path, data_workdir: Path) -> Path:
    relative = Path(manifest.data.data_root)
    candidates = (manifest_path.parents[2] / relative, data_workdir / relative)
    for candidate in candidates:
        if (candidate / "train.jsonl").is_file():
            return candidate
    raise FileNotFoundError(f"dataset not found in {candidates}")


def target_lists(labels: torch.Tensor) -> list[list[int]]:
    valid = labels.ne(-100)
    return [
        [int(token) for token in labels[row][valid[row]].detach().cpu().tolist()]
        for row in range(labels.shape[0])
    ]


def take_examples(loader, device: torch.device, limit: int):
    collected = 0
    for raw in loader:
        input_ids, labels, attention_mask, _ = prepare_batch(raw, device)
        count = min(limit - collected, input_ids.shape[0])
        yield input_ids[:count], labels[:count], attention_mask[:count]
        collected += count
        if collected >= limit:
            return


@torch.no_grad()
def denoising_diagnostics(module, model, batch, seed: int) -> dict:
    input_ids, labels, attention_mask = batch
    valid = labels.ne(-100)
    clean, packed_attention, generation_mask, _ = model._clean_sequence(
        input_ids, attention_mask, labels, valid
    )
    seed_all(seed)
    prior = model._sample_prior(clean.shape, clean.device)
    noisy = torch.where(generation_mask, prior, clean)
    times = torch.full((clean.shape[0],), 1 - module.T_EPS, device=clean.device)

    if model.use_loopholing:
        logits_first, latent = model._denoise_sequence(
            noisy, packed_attention, times, return_latent=True
        )
        logits_conditioned, _ = model._denoise_sequence(
            noisy,
            packed_attention,
            times,
            previous_latent=latent,
            return_latent=True,
        )
    else:
        logits_first = model._denoise_sequence(noisy, packed_attention, times)
        logits_conditioned = logits_first

    masks = {
        "all": generation_mask,
        "digit": generation_mask
        & clean.ge(module.ANSWER_TOKEN_START)
        & clean.lt(model.eos_id),
        "eos": generation_mask & clean.eq(model.eos_id),
        "pad": generation_mask & clean.eq(model.pad_id),
    }
    result = {}
    for pass_name, logits in (
        ("first_pass", logits_first),
        ("self_conditioned", logits_conditioned),
    ):
        predicted = model._forbid_mask(logits).float().argmax(dim=-1)
        result[pass_name] = {
            name: float(predicted[mask].eq(clean[mask]).float().mean())
            if bool(mask.any())
            else None
            for name, mask in masks.items()
        }
    return result


@torch.no_grad()
def strict_evaluation(
    model,
    loader,
    device: torch.device,
    *,
    examples: int,
    sampler: str,
    inner_recurrence: int,
    outer_steps: int,
    seed: int,
) -> dict:
    model.eval()
    model.inference_sampler = sampler
    model.inference_recurrence = inner_recurrence
    model.sampling_steps = outer_steps
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    correct = total = 0
    started = time.perf_counter()
    for batch_index, (input_ids, labels, attention_mask) in enumerate(
        take_examples(loader, device, examples)
    ):
        seed_all(seed + batch_index)
        sampled, generation_mask = model._sample(input_ids, attention_mask)
        predictions = model.extract_answer_tokens(sampled, generation_mask)
        targets = target_lists(labels)
        correct += sum(
            prediction == target
            for prediction, target in zip(predictions, targets, strict=True)
        )
        total += len(targets)
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    return {
        "correct": correct,
        "total": total,
        "strict_accuracy": correct / total,
        "seconds": seconds,
        "milliseconds_per_example": 1000.0 * seconds / total,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("comparison runner requires CUDA")
    if args.width % args.heads or (args.width // args.heads) % 2:
        raise ValueError("width/head combination is incompatible with rotary attention")
    eval_pairs = []
    for value in args.eval_pairs.split(","):
        inner, outer = (int(part) for part in value.split("x", 1))
        if inner <= 0 or outer <= 0:
            raise ValueError("all inner/outer evaluation values must be positive")
        eval_pairs.append((inner, outer))
    if len(eval_pairs) != len(set(eval_pairs)):
        raise ValueError("inner/outer evaluation pairs must be unique")

    seed_all(args.seed)
    device = torch.device("cuda:0")
    module = load_submission_module(args.submission_file)
    configure_module(module, args)
    write_configured_submission(
        args.submission_file, args.submission_snapshot, args
    )

    manifest = load_manifest(args.manifest)
    data_root = resolve_data_root(manifest, args.manifest, args.data_workdir)
    train_data = replace(
        manifest.data,
        data_root=str(data_root),
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=0,
        pin_memory=True,
        seed=args.seed,
    )
    strict_data = replace(
        train_data,
        shuffle_train=False,
        shuffle_eval=False,
        drop_last=False,
    )
    loaders = make_dataloaders(train_data, device=device)
    strict_loaders = make_dataloaders(strict_data, device=device)
    train_iterator = iter(loaders["train"])

    model_spec = ModelSpec(
        vocab_size=infer_vocab_size(train_data),
        max_seq_len=infer_max_seq_len(train_data),
        maximum_model_state_elements=manifest.model_state.maximum_elements,
    )
    model = module.build_model(model_spec).to(device)
    bundle = module.build_optimizer(
        model,
        OptimizerSpec(manifest.runtime.total_training_time_seconds, device.type),
    )
    config = {
        "run_id": args.run_id,
        "endpoint": args.endpoint,
        "implementation": module.IMPLEMENTATION,
        "loopholing": bool(args.use_loopholing),
        "self_condition_rate": args.self_condition_rate,
        "width": args.width,
        "physical_blocks": args.physical_blocks,
        "inner_recurrence": args.inner_recurrence,
        "inner_block_evaluations": args.physical_blocks * args.inner_recurrence,
        "heads": args.heads,
        "parameters": count_model_state_elements(model),
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "pad_corruption_rate": args.pad_corruption_rate,
        "time_conditioning": module.TIME_CONDITIONING,
        "model_length": model.model_length,
        "eval_pairs": eval_pairs,
        "eval_examples": args.eval_examples,
        "submission_file": str(args.submission_file),
        "submission_snapshot": str(args.submission_snapshot),
        "manifest": str(args.manifest),
        "data_root": str(data_root),
    }
    print(json.dumps({"event": "config", **config}, sort_keys=True), flush=True)

    trace = []
    log_steps = {1, 10, 50, 100, 250, 500, 750, args.steps}
    started = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        try:
            raw = next(train_iterator)
        except StopIteration:
            train_iterator = iter(loaders["train"])
            raw = next(train_iterator)
        input_ids, labels, attention_mask, target_positions = prepare_batch(raw, device)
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
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        bundle.optimizer.step()
        if bundle.scheduler is not None:
            bundle.scheduler.step()
        if step in log_steps:
            logits = model._forbid_mask(debug["denoise_logits"]).float()
            predicted = logits.argmax(dim=-1)
            supervised = debug["loss_mask"]
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "supervised_token_accuracy": float(
                    predicted[supervised]
                    .eq(debug["clean"][supervised])
                    .float()
                    .mean()
                ),
                "grad_norm": grad_norm,
                "learning_rate": bundle.optimizer.param_groups[0]["lr"],
                "elapsed_seconds": time.perf_counter() - started,
                "loophole_self_conditioned": debug["loophole_self_conditioned"],
                "inner_recurrence": debug["inner_recurrence"],
                "inner_block_evaluations": debug["inner_block_evaluations"],
            }
            trace.append(row)
            print(json.dumps({"event": "train", **row}, sort_keys=True), flush=True)

    training_seconds = time.perf_counter() - started
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": bundle.optimizer.state_dict(),
            "scheduler_state_dict": bundle.scheduler.state_dict()
            if bundle.scheduler is not None
            else None,
            "step": args.steps,
            "config": config,
        },
        args.checkpoint,
    )

    diagnostic_batch = next(take_examples(strict_loaders["train"], device, args.eval_examples))
    denoising = denoising_diagnostics(
        module, model, diagnostic_batch, args.seed + 500_000
    )
    sampling = []
    split_seed = {"train": 600_000, "test": 700_000, "ood": 800_000}
    sampler_seed = {"adaptive": 0, "ancestral": 100_000}
    for sampler in ("adaptive", "ancestral"):
        for inner_recurrence, outer_steps in eval_pairs:
            for split in ("train", "test", "ood"):
                metrics = strict_evaluation(
                    model,
                    strict_loaders[split],
                    device,
                    examples=args.eval_examples,
                    sampler=sampler,
                    inner_recurrence=inner_recurrence,
                    outer_steps=outer_steps,
                    seed=args.seed
                    + split_seed[split]
                    + sampler_seed[sampler],
                )
                row = {
                    "sampler": sampler,
                    "inner_recurrence": inner_recurrence,
                    "outer_steps": outer_steps,
                    "denoiser_calls": outer_steps,
                    "physical_block_evaluations": (
                        args.physical_blocks * inner_recurrence * outer_steps
                    ),
                    "split": split,
                    **metrics,
                }
                sampling.append(row)
                print(json.dumps({"event": "eval", **row}, sort_keys=True), flush=True)

    result = {
        "config": config,
        "training_trace": trace,
        "final_loss": trace[-1]["loss"],
        "training_seconds": training_seconds,
        "denoising": denoising,
        "sampling": sampling,
        "checkpoint": str(args.checkpoint),
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("RESULT_JSON=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
