#!/usr/bin/env python3
"""Overfit a fixed E1 subset and localize denoiser/sampler failures."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from benchmark import ModelSpec, OptimizerSpec, TokenLossBatch, count_model_state_elements
from benchmark.batches import prepare_batch
from benchmark.manifest import load_manifest
from data import infer_max_seq_len, infer_vocab_size, make_dataloaders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--submission-file", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--depth", required=True, type=int)
    parser.add_argument("--heads", required=True, type=int)
    parser.add_argument("--learning-rate", required=True, type=float)
    parser.add_argument("--warmup-steps", required=True, type=int)
    parser.add_argument("--steps", default=3000, type=int)
    parser.add_argument("--scheduler-total-steps", default=10000, type=int)
    parser.add_argument("--subset-size", default=32, type=int)
    parser.add_argument("--canvas-length", default=5, type=int)
    parser.add_argument("--eval-draws", default=4, type=int)
    parser.add_argument("--seed", default=74, type=int)
    return parser.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("overfit_submission", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load submission from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def targets_from_labels(labels: torch.Tensor) -> list[list[int]]:
    valid = labels.ne(-100)
    return [
        [int(token) for token in labels[row][valid[row]].detach().cpu().tolist()]
        for row in range(labels.shape[0])
    ]


def strict_accuracy(predictions: list[list[int]], targets: list[list[int]]) -> float:
    return sum(prediction == target for prediction, target in zip(predictions, targets, strict=True)) / len(targets)


@torch.no_grad()
def audit_model(
    module,
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    valid_targets: torch.Tensor,
    *,
    draws: int,
    seed: int,
) -> dict:
    was_training = model.training
    model.eval()
    targets = targets_from_labels(labels)
    clean, packed_attention, generation_mask, _ = model._clean_sequence(
        input_ids, attention_mask, labels, valid_targets
    )
    token_counts = {"all": 0, "digit": 0, "eos": 0, "pad": 0}
    token_correct = {"all": 0, "digit": 0, "eos": 0, "pad": 0}
    one_shot_accuracy = 0.0
    adaptive_accuracy = 0.0

    for draw in range(draws):
        seed_all(seed + draw)
        if hasattr(model, "_sample_prior"):
            prior = model._sample_prior(clean.shape, clean.device)
        else:
            prior = torch.full_like(clean, model.mask_id)
        fully_corrupted = torch.where(generation_mask, prior, clean)
        time_values = torch.full(
            (clean.shape[0],), 1 - module.T_EPS, device=clean.device
        )
        logits = model._forbid_mask(
            model._denoise_sequence(fully_corrupted, packed_attention, time_values)
        )
        predicted = logits.float().argmax(dim=-1)
        masks = {
            "all": generation_mask,
            "digit": generation_mask
            & clean.ge(module.ANSWER_TOKEN_START)
            & clean.lt(model.eos_id),
            "eos": generation_mask & clean.eq(model.eos_id),
            "pad": generation_mask & clean.eq(model.pad_id),
        }
        for name, mask in masks.items():
            token_counts[name] += int(mask.sum())
            token_correct[name] += int(predicted[mask].eq(clean[mask]).sum())

        one_shot = torch.where(generation_mask, predicted, clean)
        one_shot_accuracy += strict_accuracy(
            model.extract_answer_tokens(one_shot, generation_mask), targets
        )

        seed_all(seed + 10_000 + draw)
        sampled, sampled_mask = model._adaptive_sample(input_ids, attention_mask)
        adaptive_accuracy += strict_accuracy(
            model.extract_answer_tokens(sampled, sampled_mask), targets
        )

    model.train(was_training)
    return {
        "fully_corrupted_token_accuracy": {
            name: token_correct[name] / token_counts[name] if token_counts[name] else None
            for name in token_counts
        },
        "one_shot_strict_accuracy": one_shot_accuracy / draws,
        "adaptive_strict_accuracy": adaptive_accuracy / draws,
        "eval_draws": draws,
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("E1 overfit audit requires CUDA")
    seed_all(args.seed)
    device = torch.device("cuda:0")
    module = load_module(args.submission_file)
    module.D_MODEL = args.width
    module.NUM_BLOCKS = args.depth
    module.NUM_HEADS = args.heads
    module.LEARNING_RATE = args.learning_rate
    module.WARMUP_STEPS = args.warmup_steps
    module.MAX_STEPS = args.scheduler_total_steps
    module.TRAIN_BATCH_SIZE = args.subset_size
    module.EVAL_BATCH_SIZE = args.subset_size

    manifest = load_manifest(args.manifest)
    data_config = replace(
        manifest.data,
        data_root=str(args.data_root),
        batch_size=args.subset_size,
        eval_batch_size=args.subset_size,
        shuffle_train=False,
        shuffle_eval=False,
        drop_last=False,
        num_workers=0,
        pin_memory=True,
        seed=args.seed,
    )
    raw_batch = next(iter(make_dataloaders(data_config, device=device)["train"]))
    input_ids, labels, attention_mask, target_positions = prepare_batch(raw_batch, device)
    if target_positions is None:
        raise ValueError("E1 overfit audit requires separate input/output targets")
    valid_targets = labels.ne(-100)

    model_spec = ModelSpec(
        vocab_size=infer_vocab_size(data_config),
        max_seq_len=infer_max_seq_len(data_config),
        maximum_model_state_elements=manifest.model_state.maximum_elements,
    )
    model = module.build_model(model_spec).to(device)
    model.canvas_length = args.canvas_length
    model.model_length = model_spec.max_seq_len + 1 + args.canvas_length
    model.sampling_steps = model.model_length - 1
    bundle = module.build_optimizer(
        model,
        OptimizerSpec(manifest.runtime.total_training_time_seconds, device.type),
    )

    checkpoints = {0, 1, 10, 50, 100, 250, 500, 1000, 2000, args.steps}
    trace: list[dict] = []
    started = time.perf_counter()
    config = {
        "run_id": args.run_id,
        "manifest": str(args.manifest),
        "data_root": str(args.data_root),
        "submission_file": str(args.submission_file),
        "seed": args.seed,
        "subset_size": args.subset_size,
        "steps": args.steps,
        "scheduler_total_steps": args.scheduler_total_steps,
        "width": args.width,
        "depth": args.depth,
        "heads": args.heads,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "canvas_length": args.canvas_length,
        "sampling_steps": model.sampling_steps,
        "pad_corruption_rate": module.PAD_CORRUPTION_RATE,
        "parameters": count_model_state_elements(model),
    }
    print(json.dumps({"event": "config", **config}, sort_keys=True), flush=True)

    def record(step: int, loss: float | None, grad_norm: float | None) -> None:
        metrics = audit_model(
            module,
            model,
            input_ids,
            labels,
            attention_mask,
            valid_targets,
            draws=args.eval_draws,
            seed=args.seed + 100_000 + step * 100,
        )
        row = {
            "step": step,
            "loss": loss,
            "grad_norm": grad_norm,
            "learning_rate": bundle.optimizer.param_groups[0]["lr"],
            "elapsed_seconds": time.perf_counter() - started,
            **metrics,
        }
        trace.append(row)
        print(json.dumps({"event": "audit", **row}, sort_keys=True), flush=True)

    record(0, None, None)
    model.train()
    for step in range(1, args.steps + 1):
        bundle.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            public_logits, auxiliary = model(input_ids, attention_mask)
            loss_batch = TokenLossBatch(
                public_logits,
                labels,
                valid_targets,
                target_positions,
                auxiliary,
            )
            loss = module.token_training_loss(loss_batch)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        bundle.optimizer.step()
        if bundle.scheduler is not None:
            bundle.scheduler.step()
        if step in checkpoints:
            record(step, float(loss.detach()), grad_norm)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": bundle.optimizer.state_dict(),
            "step": args.steps,
            "config": config,
        },
        args.checkpoint,
    )
    result = {
        "config": config,
        "trace": trace,
        "final": trace[-1],
        "elapsed_seconds": time.perf_counter() - started,
        "checkpoint": str(args.checkpoint),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("RESULT_JSON=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
