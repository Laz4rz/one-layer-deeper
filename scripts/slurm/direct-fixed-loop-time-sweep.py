#!/usr/bin/env python3
"""Time-budgeted direct fixed-loop training with checkpoint-screen evaluation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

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
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--physical-blocks", required=True, type=int)
    parser.add_argument("--recurrence", required=True, type=int)
    parser.add_argument("--heads", required=True, type=int)
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--time-seconds", required=True, type=float)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--learning-rate", required=True, type=float)
    parser.add_argument("--schedule", choices=("constant", "cosine"), required=True)
    parser.add_argument("--warmup-fraction", default=0.0, type=float)
    parser.add_argument("--lr-min-factor", default=0.1, type=float)
    parser.add_argument(
        "--train-sample-with-replacement",
        action="store_true",
        help="Draw a full batch-aligned replacement sample each training epoch.",
    )
    parser.add_argument("--checkpoint-fractions", default="0.25,0.5,0.75,1.0")
    parser.add_argument(
        "--eval-examples",
        default=512,
        type=int,
        help="Examples per split for each checkpoint; 0 evaluates each full split.",
    )
    parser.add_argument(
        "--eval-budgets",
        default="native",
        help="Comma-separated inference recurrences, or 'native'.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--submission-snapshot", required=True, type=Path)
    return parser.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("direct_fixed_loop_submission", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure_module(module, args: argparse.Namespace) -> None:
    module.MODEL_FAMILY = "fixed_loop"
    module.D_MODEL = args.width
    module.NUM_HEADS = args.heads
    module.PHYSICAL_BLOCKS = args.physical_blocks
    module.TRAIN_RECURRENCE = args.recurrence
    module.INFERENCE_RECURRENCE = args.recurrence
    module.MAX_RECURRENCE = max(32, args.recurrence)
    module.LEARNING_RATE = args.learning_rate
    # The runner owns the elapsed-time schedule; disable the submission's
    # step-count scheduler by never stepping it.
    module.WARMUP_STEPS = 0
    module.MAX_STEPS = 1_000_000
    module.TRAIN_BATCH_SIZE = args.batch_size
    module.EVAL_BATCH_SIZE = args.batch_size


def write_configured_submission(source: Path, destination: Path, args: argparse.Namespace) -> None:
    replacements = {
        "MODEL_FAMILY": repr("fixed_loop"),
        "D_MODEL": str(args.width),
        "NUM_HEADS": str(args.heads),
        "PHYSICAL_BLOCKS": str(args.physical_blocks),
        "TRAIN_RECURRENCE": str(args.recurrence),
        "INFERENCE_RECURRENCE": str(args.recurrence),
        "MAX_RECURRENCE": str(max(32, args.recurrence)),
        "LEARNING_RATE": repr(args.learning_rate),
        "WARMUP_STEPS": "0",
        "MAX_STEPS": "1_000_000",
        "TRAIN_BATCH_SIZE": str(args.batch_size),
        "EVAL_BATCH_SIZE": str(args.batch_size),
    }
    text = source.read_text(encoding="utf-8")
    for name, value in replacements.items():
        text, count = re.subn(rf"(?m)^{name} = .+$", f"{name} = {value}", text, count=1)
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


def parse_fractions(value: str) -> list[float]:
    fractions = sorted({float(part) for part in value.split(",")})
    if not fractions or any(not 0 < fraction <= 1 for fraction in fractions):
        raise ValueError("checkpoint fractions must lie in (0, 1]")
    if fractions[-1] != 1.0:
        fractions.append(1.0)
    return fractions


def parse_budgets(value: str, recurrence: int) -> list[int]:
    if value == "native":
        return [recurrence]
    budgets = [int(part) for part in value.split(",")]
    if not budgets or any(budget <= 0 for budget in budgets):
        raise ValueError("inference recurrence budgets must be positive")
    return list(dict.fromkeys(budgets))


def take_examples(loader, device: torch.device, limit: int | None):
    collected = 0
    for raw in loader:
        input_ids, labels, attention_mask, target_positions = prepare_batch(raw, device)
        if limit is None:
            yield input_ids, labels, attention_mask, target_positions
            continue
        count = min(limit - collected, input_ids.shape[0])
        if count <= 0:
            return
        yield (
            input_ids[:count],
            labels[:count],
            attention_mask[:count],
            target_positions[:count],
        )
        collected += count
        if collected >= limit:
            return


def gather_targets(logits: torch.Tensor, labels: torch.Tensor, target_positions: torch.Tensor):
    rows = torch.arange(logits.shape[0], device=logits.device)[:, None]
    token_logits = logits[rows, target_positions.clamp_min(0)].float()
    return token_logits, labels.ne(-100)


def make_replacement_train_loader(loader: DataLoader, batch_size: int, seed: int) -> tuple[DataLoader, int]:
    dataset_size = len(loader.dataset)
    samples_per_epoch = math.ceil(dataset_size / batch_size) * batch_size
    generator = torch.Generator(device="cpu").manual_seed(seed)
    sampler = RandomSampler(
        loader.dataset,
        replacement=True,
        num_samples=samples_per_epoch,
        generator=generator,
    )
    return (
        DataLoader(
            loader.dataset,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=loader.collate_fn,
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
            drop_last=True,
        ),
        samples_per_epoch,
    )


def elapsed_lr_factor(
    elapsed_seconds: float,
    total_seconds: float,
    schedule: str,
    warmup_fraction: float,
    minimum: float,
) -> float:
    progress = min(max(elapsed_seconds / total_seconds, 0.0), 1.0)
    if warmup_fraction > 0 and progress < warmup_fraction:
        return max(progress / warmup_fraction, 1e-4)
    if schedule == "constant":
        return 1.0
    decay_progress = (progress - warmup_fraction) / max(1.0 - warmup_fraction, 1e-12)
    return minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * decay_progress))


def set_learning_rate(optimizer: torch.optim.Optimizer, base: float, factor: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = base * factor


def save_checkpoint(
    path: Path,
    model,
    optimizer: torch.optim.Optimizer,
    *,
    config: dict,
    step: int,
    elapsed_seconds: float,
    checkpoint_fraction: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "elapsed_seconds": elapsed_seconds,
            "checkpoint_fraction": checkpoint_fraction,
            "config": config,
        },
        path,
    )


@torch.no_grad()
def evaluate(
    model,
    loader,
    device: torch.device,
    *,
    split: str,
    examples: int | None,
    recurrence: int,
) -> dict:
    model.eval()
    model.inference_recurrence = recurrence
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    loss_sum = 0.0
    token_count = 0
    correct = total = 0
    for input_ids, labels, attention_mask, target_positions in take_examples(loader, device, examples):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(input_ids, attention_mask)
        token_logits, valid = gather_targets(logits, labels, target_positions)
        loss_sum += float(F.cross_entropy(token_logits[valid], labels[valid], reduction="sum"))
        token_count += int(valid.sum())
        predicted = token_logits.argmax(dim=-1)
        correct += int((((predicted == labels) | ~valid).all(dim=1)).sum())
        total += input_ids.shape[0]
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    return {
        "split": split,
        "inference_recurrence": recurrence,
        "loss": loss_sum / token_count,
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
        raise RuntimeError("time sweep requires CUDA")
    if args.width % args.heads:
        raise ValueError("width must be divisible by heads")
    if args.time_seconds <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        raise ValueError("time, batch size, and learning rate must be positive")
    if not 0 <= args.warmup_fraction < 1 or not 0 < args.lr_min_factor <= 1:
        raise ValueError("invalid elapsed-time schedule parameters")

    fractions = parse_fractions(args.checkpoint_fractions)
    budgets = parse_budgets(args.eval_budgets, args.recurrence)
    examples = None if args.eval_examples == 0 else args.eval_examples
    if args.eval_examples < 0:
        raise ValueError("eval examples must be nonnegative")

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
    strict_data = replace(train_data, shuffle_train=False, shuffle_eval=False, drop_last=False)
    loaders = make_dataloaders(train_data, device=device)
    strict_loaders = make_dataloaders(strict_data, device=device)
    replacement_samples_per_epoch = None
    if args.train_sample_with_replacement:
        replacement_loader, replacement_samples_per_epoch = make_replacement_train_loader(
            loaders["train"], args.batch_size, args.seed
        )
        loaders = {**loaders, "train": replacement_loader}
    train_iterator = iter(loaders["train"])

    model_spec = ModelSpec(
        vocab_size=infer_vocab_size(train_data),
        max_seq_len=infer_max_seq_len(train_data),
        maximum_model_state_elements=manifest.model_state.maximum_elements,
    )
    model = module.build_model(model_spec).to(device)
    bundle = module.build_optimizer(model, OptimizerSpec(args.time_seconds, device.type))
    config = {
        "run_id": args.run_id,
        "task_id": args.task_id,
        "family": "fixed_loop",
        "width": args.width,
        "physical_blocks": args.physical_blocks,
        "train_recurrence": args.recurrence,
        "heads": args.heads,
        "parameters": count_model_state_elements(model),
        "seed": args.seed,
        "time_budget_seconds": args.time_seconds,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "schedule": args.schedule,
        "warmup_fraction": args.warmup_fraction,
        "lr_min_factor": args.lr_min_factor,
        "train_sampling": "with_replacement" if args.train_sample_with_replacement else "without_replacement",
        "replacement_samples_per_epoch": replacement_samples_per_epoch,
        "checkpoint_fractions": fractions,
        "eval_examples_per_split": examples,
        "eval_budgets": budgets,
        "submission_snapshot": str(args.submission_snapshot),
        "manifest": str(args.manifest),
        "data_root": str(data_root),
    }
    print(json.dumps({"event": "config", **config}, sort_keys=True), flush=True)

    trace = []
    checkpoints = []
    checkpoint_index = 0
    step = 0
    started = time.perf_counter()
    model.train()
    while True:
        if step % 10 == 0:
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            if elapsed >= args.time_seconds:
                break
        else:
            elapsed = time.perf_counter() - started
        factor = elapsed_lr_factor(
            elapsed, args.time_seconds, args.schedule, args.warmup_fraction, args.lr_min_factor
        )
        set_learning_rate(bundle.optimizer, args.learning_rate, factor)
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
            raise FloatingPointError(f"non-finite loss at step {step + 1}")
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        bundle.optimizer.step()
        step += 1

        if step % 10 == 0:
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            predicted = token_logits.detach().argmax(dim=-1)
            exact = ((predicted == labels) | ~valid).all(dim=1)
            row = {
                "step": step,
                "elapsed_seconds": elapsed,
                "loss": float(loss.detach()),
                "token_accuracy": float(predicted[valid].eq(labels[valid]).float().mean()),
                "strict_batch_accuracy": float(exact.float().mean()),
                "grad_norm": grad_norm,
                "learning_rate": bundle.optimizer.param_groups[0]["lr"],
            }
            trace.append(row)
            print(json.dumps({"event": "train", **row}, sort_keys=True), flush=True)
            while checkpoint_index < len(fractions) and elapsed >= args.time_seconds * fractions[checkpoint_index]:
                fraction = fractions[checkpoint_index]
                label = f"f{int(round(100 * fraction)):03d}"
                path = args.checkpoint_dir / f"{label}.pt"
                save_checkpoint(
                    path, model, bundle.optimizer, config=config, step=step,
                    elapsed_seconds=elapsed, checkpoint_fraction=fraction,
                )
                checkpoints.append(
                    {"label": label, "path": str(path), "target_fraction": fraction,
                     "elapsed_seconds": elapsed, "step": step}
                )
                print(json.dumps({"event": "checkpoint", **checkpoints[-1]}, sort_keys=True), flush=True)
                checkpoint_index += 1

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    while checkpoint_index < len(fractions):
        fraction = fractions[checkpoint_index]
        label = f"f{int(round(100 * fraction)):03d}"
        path = args.checkpoint_dir / f"{label}.pt"
        save_checkpoint(
            path, model, bundle.optimizer, config=config, step=step,
            elapsed_seconds=elapsed, checkpoint_fraction=fraction,
        )
        checkpoints.append(
            {"label": label, "path": str(path), "target_fraction": fraction,
             "elapsed_seconds": elapsed, "step": step}
        )
        checkpoint_index += 1

    evaluations = []
    for checkpoint in checkpoints:
        state = torch.load(checkpoint["path"], map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        for recurrence in budgets:
            for split in ("train", "test", "ood"):
                row = evaluate(
                    model, strict_loaders[split], device, split=split,
                    examples=examples, recurrence=recurrence,
                )
                evaluations.append({"checkpoint_label": checkpoint["label"], **row})
                print(json.dumps({"event": "eval", "checkpoint_label": checkpoint["label"], **row}, sort_keys=True), flush=True)

    result = {
        "config": config,
        "training_trace": trace,
        "checkpoints": checkpoints,
        "evaluations": evaluations,
        "actual_steps": step,
        "actual_elapsed_seconds": elapsed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("RESULT_JSON=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
