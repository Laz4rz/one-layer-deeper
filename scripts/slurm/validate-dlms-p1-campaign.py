#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated official model/optimizer contracts for generated DLMS campaign sources."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import torch
from dlms_p1_campaign import atomic_json, read_tsv, sha256
from dlms_p1_telemetry import (
    optimizer_roundtrip,
    optimizer_state_contract,
    parameter_group_contract,
)

from benchmark import OptimizerSpec, TokenLossBatch, runner
from benchmark.batches import prepare_batch
from benchmark.validation import (
    assert_state_versions_unchanged,
    capture_state_versions,
    validate_model_state,
    validate_optimizer,
)


def selected_task(task_file: Path, config_id: str) -> dict[str, str]:
    rows = [row for row in read_tsv(task_file) if row["config_id"] == config_id]
    if not rows:
        raise ValueError(f"configuration is absent from task file: {config_id}")
    invariant = {
        key: rows[0][key]
        for key in (
            "config_id",
            "method",
            "depth",
            "width",
            "heads",
            "batch_size",
            "pad_loss_weight",
            "loophole_rate",
            "optimizer_kind",
            "learning_rate",
            "schedule",
            "schedule_horizon",
            "source",
            "source_sha256",
        )
    }
    for row in rows[1:]:
        if any(row[key] != value for key, value in invariant.items()):
            raise ValueError(f"configuration fields vary by seed: {config_id}")
    return rows[0]


def recursive_finite_model(model, device: torch.device) -> dict:
    values = list(model.state_dict().items())
    wrong = [name for name, value in values if value.device != device]
    nonfinite = [
        name
        for name, value in values
        if (value.is_floating_point() or value.is_complex())
        and not bool(torch.isfinite(value).all().item())
    ]
    if wrong or nonfinite:
        raise ValueError(
            f"model state contract failed: wrong={wrong[:3]} nonfinite={nonfinite[:3]}"
        )
    return {
        "tensor_count": len(values),
        "elements": sum(value.numel() for _, value in values),
        "all_on_device": True,
        "all_finite": True,
    }


def validate_source(
    root: Path, task_file: Path, config_id: str, device_name: str
) -> dict:
    started = time.monotonic()
    task = selected_task(task_file, config_id)
    source = root / task["source"]
    manifest_path = root / task["manifest"]
    if sha256(source) != task["source_sha256"]:
        raise ValueError("source differs from task-bound SHA-256")
    manifest = runner.load_manifest(manifest_path)
    if device_name == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("CUDA source preflight requires exactly one visible GPU")
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
        model_dtype = torch.bfloat16
    elif device_name == "cpu":
        device = torch.device("cpu")
        model_dtype = torch.float32
    else:
        raise ValueError("device must be cpu or cuda")
    torch.manual_seed(777)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(777)
    submission = runner._load_submission_file(source)
    runner.validate_submission(submission)
    globals_dict = submission.token_training_loss.__globals__
    expected_impl = "dlms" if task["method"] == "plain" else "loopholing_dlms"
    observed = {
        "ENDPOINT": globals_dict.get("ENDPOINT"),
        "IMPLEMENTATION": globals_dict.get("IMPLEMENTATION"),
        "D_MODEL": globals_dict.get("D_MODEL"),
        "NUM_BLOCKS": globals_dict.get("NUM_BLOCKS"),
        "NUM_HEADS": globals_dict.get("NUM_HEADS"),
        "TRAIN_BATCH_SIZE": globals_dict.get("TRAIN_BATCH_SIZE"),
        "PAD_LOSS_WEIGHT": globals_dict.get("PAD_LOSS_WEIGHT"),
        "LOOPHOLE_SELF_COND_RATE": globals_dict.get("LOOPHOLE_SELF_COND_RATE"),
        "LEARNING_RATE": globals_dict.get("LEARNING_RATE"),
        "LR_SCHEDULE": globals_dict.get("LR_SCHEDULE"),
        "SCHEDULER_TOTAL_STEPS": globals_dict.get("SCHEDULER_TOTAL_STEPS"),
        "OPTIMIZER_KIND": globals_dict.get("OPTIMIZER_KIND", "adamw"),
    }
    required = {
        "ENDPOINT": "p1",
        "IMPLEMENTATION": expected_impl,
        "D_MODEL": int(task["width"]),
        "NUM_BLOCKS": int(task["depth"]),
        "NUM_HEADS": int(task["heads"]),
        "TRAIN_BATCH_SIZE": int(task["batch_size"]),
        "PAD_LOSS_WEIGHT": float(task["pad_loss_weight"]),
        "LOOPHOLE_SELF_COND_RATE": (
            float(task["loophole_rate"]) if task["method"] == "loopholing" else None
        ),
        "LEARNING_RATE": float(task["learning_rate"]),
        "LR_SCHEDULE": task["schedule"],
        "SCHEDULER_TOTAL_STEPS": int(task["schedule_horizon"]),
        "OPTIMIZER_KIND": task["optimizer_kind"],
    }
    if observed != required:
        raise ValueError(f"source constants differ: {observed} != {required}")
    model_spec = runner._make_model_spec(manifest)
    model = submission.build_model(model_spec).to(device=device, dtype=model_dtype)
    model_elements = validate_model_state(model, manifest.model_state, device)
    loaders = runner.make_dataloaders(
        replace(
            manifest.data,
            batch_size=2,
            eval_batch_size=2,
            num_workers=0,
            pin_memory=False,
            drop_last=True,
        ),
        device=device,
    )
    batch = next(iter(loaders["train"]))
    bundle = submission.build_optimizer(
        model,
        OptimizerSpec(training_time_seconds=60.0, device_type=device.type),
    )
    initial_state_elements = validate_optimizer(bundle, model, device)
    groups = parameter_group_contract(model, bundle.optimizer)
    model.train()
    versions = capture_state_versions(model)
    input_ids, targets, attention_mask, target_positions = prepare_batch(batch, device)
    with runner._autocast(manifest, device):
        logits, auxiliary = model(input_ids, attention_mask=attention_mask)
        batch_indices = torch.arange(logits.shape[0], device=device)[:, None]
        token_logits = logits[batch_indices, target_positions.clamp_min(0)].float()
        valid = targets != -100
        training_batch = TokenLossBatch(
            logits=token_logits,
            labels=targets,
            valid_mask=valid,
            target_positions=target_positions,
            auxiliary=auxiliary,
        )
        objective = globals_dict["training_objective"](training_batch)
    if not (
        isinstance(objective, tuple)
        and len(objective) == 2
        and isinstance(objective[1], dict)
    ):
        raise TypeError("DLMS objective debug contract changed")
    loss, debug = objective
    assert_state_versions_unchanged(model, versions)
    if (
        not torch.is_tensor(loss)
        or loss.ndim
        or not loss.requires_grad
        or not bool(torch.isfinite(loss).item())
    ):
        raise ValueError("objective scalar contract failed")
    required_debug = {
        "time",
        "noisy",
        "replace_mask",
        "corruption_probability",
        "per_token",
    }
    if not required_debug.issubset(debug):
        raise ValueError("DLMS debug fields are incomplete")
    if task["method"] == "loopholing" and "loophole_self_conditioned" not in debug:
        raise ValueError("Loopholing pass telemetry is absent")
    if task["method"] == "plain" and "loophole_self_conditioned" in debug:
        raise ValueError("plain objective exposed Loopholing telemetry")
    loss.backward()
    gradients = [
        parameter.grad for parameter in model.parameters() if parameter.requires_grad
    ]
    if not gradients or any(
        value is None or not bool(torch.isfinite(value).all().item())
        for value in gradients
    ):
        raise FloatingPointError("gradient coverage/finite contract failed")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    bundle.optimizer.step()
    if bundle.scheduler is not None:
        bundle.scheduler.step()
    state_elements = validate_optimizer(bundle, model, device)
    state = optimizer_state_contract(bundle.optimizer, device)
    roundtrip = optimizer_roundtrip(bundle.optimizer)
    final_model = recursive_finite_model(model, device)
    return {
        "schema_version": 1,
        "status": "passed",
        "config_id": config_id,
        "method": task["method"],
        "device": device_name,
        "source": str(source),
        "source_sha256": sha256(source),
        "official_lint_and_submission_contract": "passed",
        "objective_state_versions_unchanged": True,
        "model_state_elements": model_elements,
        "initial_optimizer_state_elements": initial_state_elements,
        "optimizer_state_elements_after_step": state_elements,
        "optimizer_parameter_groups": groups,
        "optimizer_state": state,
        "optimizer_state_roundtrip": roundtrip,
        "model_state": final_model,
        "loss": float(loss.detach().item()),
        "elapsed_seconds": time.monotonic() - started,
    }


def check_root(
    root: Path, task_file: Path, device: str, output: Path, jobs: int
) -> dict:
    rows = read_tsv(task_file)
    configs = sorted({row["config_id"] for row in rows})
    if not configs:
        raise ValueError("task file contains no configurations")
    command_base = [
        sys.executable,
        str(Path(__file__).resolve()),
        "check-source",
        "--run-root",
        str(root),
        "--task-file",
        str(task_file),
        "--device",
        device,
    ]

    def run_one(config_id: str):
        target = output.parent / f"{output.stem}-{config_id}.json"
        env = dict(os.environ)
        process = subprocess.run(
            [*command_base, "--config-id", config_id, "--output", str(target)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
        return config_id, target, process.returncode, process.stdout

    results = []
    failures = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(run_one, config): config for config in configs}
        for future in as_completed(futures):
            config_id, target, returncode, stdout = future.result()
            if returncode:
                failures.append(
                    {
                        "config_id": config_id,
                        "returncode": returncode,
                        "output": stdout[-4000:],
                    }
                )
            else:
                results.append(json.loads(target.read_text()))
    payload = {
        "schema_version": 1,
        "status": "passed"
        if not failures and len(results) == len(configs)
        else "failed",
        "launch_eligible": not failures and len(results) == len(configs),
        "device": device,
        "task_file": str(task_file),
        "task_file_sha256": sha256(task_file),
        "configuration_count": len(configs),
        "passed_configuration_count": len(results),
        "failed_configuration_count": len(failures),
        "results": sorted(results, key=lambda value: value["config_id"]),
        "failures": failures,
    }
    atomic_json(output, payload)
    if failures:
        raise RuntimeError(
            f"source contract failures: {[item['config_id'] for item in failures]}"
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    source_parser = subparsers.add_parser("check-source")
    root_parser = subparsers.add_parser("check-root")
    for item in (source_parser, root_parser):
        item.add_argument("--run-root", required=True, type=Path)
        item.add_argument("--task-file", required=True, type=Path)
        item.add_argument("--device", choices=("cpu", "cuda"), required=True)
        item.add_argument("--output", required=True, type=Path)
    source_parser.add_argument("--config-id", required=True)
    root_parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    root = args.run_root.resolve()
    if args.command == "check-source":
        result = validate_source(
            root, args.task_file.resolve(), args.config_id, args.device
        )
        atomic_json(args.output, result)
    else:
        result = check_root(
            root,
            args.task_file.resolve(),
            args.device,
            args.output.resolve(),
            args.jobs,
        )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
