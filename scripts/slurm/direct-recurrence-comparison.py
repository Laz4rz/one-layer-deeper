#!/usr/bin/env python3
"""Train one direct recurrent family and evaluate inference-depth saturation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from benchmark import ModelSpec, OptimizerSpec, TokenLossBatch, count_model_state_elements
from benchmark.batches import prepare_batch
from benchmark.manifest import load_manifest
from data import infer_max_seq_len, infer_vocab_size, make_dataloaders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--data-workdir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--family",
        required=True,
        choices=(
            "feedforward",
            "fixed_loop",
            "ut_act",
            "deq",
            "deep_thinking_recall",
            "huginn",
        ),
    )
    parser.add_argument("--variant", default="")
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--physical-blocks", required=True, type=int)
    parser.add_argument("--recurrence", required=True, type=int)
    parser.add_argument("--heads", default=8, type=int)
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--steps", default=1000, type=int)
    parser.add_argument("--batch-size", default=512, type=int)
    parser.add_argument("--eval-examples", default=512, type=int)
    parser.add_argument("--learning-rate", default=1e-4, type=float)
    parser.add_argument("--warmup-steps", default=10, type=int)
    parser.add_argument("--budgets", default="1,2,4,8,16,32")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--submission-snapshot", required=True, type=Path)
    return parser.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("direct_recurrence_submission", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure_module(module, args: argparse.Namespace) -> None:
    module.MODEL_FAMILY = args.family
    module.D_MODEL = args.width
    module.NUM_HEADS = args.heads
    module.PHYSICAL_BLOCKS = args.physical_blocks
    module.TRAIN_RECURRENCE = args.recurrence
    module.INFERENCE_RECURRENCE = args.recurrence
    module.MAX_RECURRENCE = max(32, args.recurrence)
    module.LEARNING_RATE = args.learning_rate
    module.WARMUP_STEPS = args.warmup_steps
    module.MAX_STEPS = args.steps
    module.TRAIN_BATCH_SIZE = args.batch_size
    module.EVAL_BATCH_SIZE = args.batch_size


def write_configured_submission(
    source: Path, destination: Path, args: argparse.Namespace
) -> None:
    replacements = {
        "MODEL_FAMILY": repr(args.family),
        "D_MODEL": str(args.width),
        "NUM_HEADS": str(args.heads),
        "PHYSICAL_BLOCKS": str(args.physical_blocks),
        "TRAIN_RECURRENCE": str(args.recurrence),
        "INFERENCE_RECURRENCE": str(args.recurrence),
        "MAX_RECURRENCE": str(max(32, args.recurrence)),
        "LEARNING_RATE": repr(args.learning_rate),
        "WARMUP_STEPS": str(args.warmup_steps),
        "MAX_STEPS": str(args.steps),
        "TRAIN_BATCH_SIZE": str(args.batch_size),
        "EVAL_BATCH_SIZE": str(args.batch_size),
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


def take_examples(loader, device: torch.device, limit: int):
    collected = 0
    for raw in loader:
        input_ids, labels, attention_mask, target_positions = prepare_batch(raw, device)
        count = min(limit - collected, input_ids.shape[0])
        yield (
            input_ids[:count],
            labels[:count],
            attention_mask[:count],
            target_positions[:count],
        )
        collected += count
        if collected >= limit:
            return


def gather_targets(logits, labels, target_positions):
    rows = torch.arange(logits.shape[0], device=logits.device)[:, None]
    token_logits = logits[rows, target_positions.clamp_min(0)].float()
    valid = labels.ne(-100)
    return token_logits, valid


def scalar_auxiliary(auxiliary: object, model) -> dict:
    if not isinstance(auxiliary, dict):
        return {}
    result = {}
    for key, value in auxiliary.items():
        if key == "progressive_logits":
            continue
        if torch.is_tensor(value) and value.numel() == 1:
            result[key] = float(value.detach())
        elif isinstance(value, (str, int, float, bool)):
            result[key] = value
    if hasattr(model, "last_backward_nfe"):
        result["backward_nfe"] = int(model.last_backward_nfe)
    return result


@torch.no_grad()
def evaluate(
    model,
    loader,
    device: torch.device,
    *,
    split: str,
    examples: int,
    budget: int,
    seed: int,
) -> dict:
    model.eval()
    model.inference_recurrence = budget
    seed_all(seed)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    loss_sum = 0.0
    token_count = 0
    correct = 0
    total = 0
    auxiliary_rows = []
    for batch_index, (input_ids, labels, attention_mask, target_positions) in enumerate(
        take_examples(loader, device, examples)
    ):
        seed_all(seed + batch_index)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, auxiliary = model(input_ids, attention_mask)
        token_logits, valid = gather_targets(logits, labels, target_positions)
        loss_sum += float(F.cross_entropy(token_logits[valid], labels[valid], reduction="sum"))
        token_count += int(valid.sum())
        predicted = token_logits.argmax(dim=-1)
        exact = ((predicted == labels) | ~valid).all(dim=1)
        correct += int(exact.sum())
        total += input_ids.shape[0]
        auxiliary_rows.append(scalar_auxiliary(auxiliary, model))
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    merged_auxiliary = {}
    for key in sorted({key for row in auxiliary_rows for key in row}):
        values = [row[key] for row in auxiliary_rows if isinstance(row.get(key), (int, float))]
        if values:
            merged_auxiliary[key] = sum(values) / len(values)
    return {
        "split": split,
        "budget": budget,
        "loss": loss_sum / token_count,
        "correct": correct,
        "total": total,
        "strict_accuracy": correct / total,
        "seconds": seconds,
        "milliseconds_per_example": 1000.0 * seconds / total,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device),
        "auxiliary": merged_auxiliary,
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("comparison runner requires CUDA")
    if args.width % args.heads:
        raise ValueError("width must be divisible by heads")
    budgets = [int(value) for value in args.budgets.split(",")]
    if any(value <= 0 for value in budgets):
        raise ValueError("all inference budgets must be positive")

    seed_all(args.seed)
    device = torch.device("cuda:0")
    module = load_module(args.submission)
    configure_module(module, args)
    write_configured_submission(args.submission, args.submission_snapshot, args)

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
        "model_kind": "direct",
        "family": args.family,
        "variant": args.variant,
        "width": args.width,
        "physical_blocks": args.physical_blocks,
        "train_recurrence": args.recurrence,
        "heads": args.heads,
        "parameters": count_model_state_elements(model),
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "budgets": budgets,
        "eval_examples": args.eval_examples,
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
        bundle.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, auxiliary = model(input_ids, attention_mask)
            token_logits, valid = gather_targets(logits, labels, target_positions)
            loss = module.token_training_loss(
                TokenLossBatch(token_logits, labels, valid, target_positions, auxiliary)
            )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        bundle.optimizer.step()
        if bundle.scheduler is not None:
            bundle.scheduler.step()
        if step in log_steps:
            predictions = token_logits.detach().argmax(dim=-1)
            exact = ((predictions == labels) | ~valid).all(dim=1)
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "token_accuracy": float(predictions[valid].eq(labels[valid]).float().mean()),
                "strict_batch_accuracy": float(exact.float().mean()),
                "grad_norm": grad_norm,
                "learning_rate": bundle.optimizer.param_groups[0]["lr"],
                "elapsed_seconds": time.perf_counter() - started,
                "auxiliary": scalar_auxiliary(auxiliary, model),
            }
            trace.append(row)
            print(json.dumps({"event": "train", **row}, sort_keys=True), flush=True)

    torch.cuda.synchronize(device)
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

    evaluation = []
    split_offsets = {"train": 10_000, "test": 20_000, "ood": 30_000}
    effective_budgets = budgets if args.family != "feedforward" else [args.physical_blocks]
    for budget in effective_budgets:
        for split in ("train", "test", "ood"):
            row = evaluate(
                model,
                strict_loaders[split],
                device,
                split=split,
                examples=args.eval_examples,
                budget=budget,
                seed=args.seed + split_offsets[split] + budget * 100,
            )
            evaluation.append(row)
            print(json.dumps({"event": "eval", **row}, sort_keys=True), flush=True)

    result = {
        "config": config,
        "training_trace": trace,
        "final_loss": trace[-1]["loss"],
        "training_seconds": training_seconds,
        "evaluation": evaluation,
        "checkpoint": str(args.checkpoint),
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("RESULT_JSON=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
