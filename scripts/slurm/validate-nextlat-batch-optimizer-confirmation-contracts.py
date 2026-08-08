#!/usr/bin/env python3
"""Isolated CPU/CUDA contracts for the exact confirmation source pair."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from benchmark import ModelSpec, OptimizerSpec
from benchmark.validation import lint_submission_source, validate_optimizer

EXPECTED_IDS = ("U-b128-lr06",)
EXPECTED_PARAMETER_TENSORS = 55
EXPECTED_PARAMETER_ELEMENTS = 15_500_052
EXPECTED_STATE = {
    "fused_adamw": (31_000_159, 31_000_159),
    "ademamix": (46_500_156, 46_500_156),
    "schedule_free_adamw": (31_000_104, 31_000_104),
    "bounded_soap": (31_000_104, 46_107_752),
    "device_safe_adafactor": (82_108, 82_108),
    "capturable_nadam": (31_000_214, 31_000_214),
    "native_muon": (15_550_020, 15_550_020),
}
EXPECTED_MUON_GROUPS = ((27, 15_450_112), (28, 49_940))
EXPECTED_MUON_NAME_HASHES = (
    "62cc1e6e305a3c7fe34eef52304bcaee2cf67d2b5ea46fcfe227aa40f355e368",
    "02b7805af7561368e042cbd70795d265b40dbcfab7ecdd74c4eb70c93310f55a",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def load_module(path: Path, name: str):
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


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


def recursive_state_contract(optimizer, device: torch.device) -> dict:
    records = []
    for child_index, child in enumerate(optimizer_children(optimizer)):
        records.extend(walk_tensors(child.state, f"child[{child_index}].state"))
        groups = [
            {key: value for key, value in group.items() if key != "params"}
            for group in child.param_groups
        ]
        records.extend(walk_tensors(groups, f"child[{child_index}].groups"))
    wrong_device = [path for path, tensor in records if tensor.device != device]
    nonfinite = [
        path
        for path, tensor in records
        if (tensor.is_floating_point() or tensor.is_complex())
        and not bool(torch.isfinite(tensor).all().item())
    ]
    if wrong_device:
        raise ValueError(
            f"recursive optimizer state is off {device}: {wrong_device[:8]}"
        )
    if nonfinite:
        raise FloatingPointError(
            f"recursive optimizer state is non-finite: {nonfinite[:8]}"
        )
    return {
        "tensor_count": len(records),
        "tensor_elements": sum(tensor.numel() for _, tensor in records),
        "tensor_bytes": sum(
            tensor.numel() * tensor.element_size() for _, tensor in records
        ),
        "all_on_device": True,
        "all_finite": True,
    }


def assert_structures_equal(left, right, path="root"):
    if torch.is_tensor(left) or torch.is_tensor(right):
        if not (torch.is_tensor(left) and torch.is_tensor(right)):
            raise ValueError(f"round-trip tensor type changed at {path}")
        if (
            left.shape != right.shape
            or left.dtype != right.dtype
            or left.device != right.device
            or not torch.equal(left, right)
        ):
            raise ValueError(f"round-trip tensor changed at {path}")
        return
    if type(left) is not type(right):
        raise ValueError(f"round-trip type changed at {path}")
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f"round-trip keys changed at {path}")
        for key in left:
            assert_structures_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise ValueError(f"round-trip length changed at {path}")
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            assert_structures_equal(a, b, f"{path}[{index}]")
    elif left != right:
        raise ValueError(f"round-trip scalar changed at {path}")


def state_roundtrip(optimizer, device):
    before = copy.deepcopy(optimizer.state_dict())
    optimizer.load_state_dict(copy.deepcopy(before))
    after = optimizer.state_dict()
    assert_structures_equal(before, after)
    recursive_state_contract(optimizer, device)


def parameter_group_contract(bundle, model, kind):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    flattened = []
    groups = []
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    for index, group in enumerate(bundle.optimizer.param_groups):
        parameters = list(group["params"])
        parameter_names = [names[id(parameter)] for parameter in parameters]
        flattened.extend(parameters)
        groups.append(
            {
                "group_index": index,
                "parameter_count": len(parameters),
                "parameter_elements": sum(
                    parameter.numel() for parameter in parameters
                ),
                "parameter_names_sha256": hashlib.sha256(
                    "\n".join(parameter_names).encode()
                ).hexdigest(),
            }
        )
    if (
        len(flattened) != EXPECTED_PARAMETER_TENSORS
        or len({id(parameter) for parameter in flattened}) != EXPECTED_PARAMETER_TENSORS
    ):
        raise ValueError("optimizer parameter tensor coverage changed")
    if sum(parameter.numel() for parameter in flattened) != EXPECTED_PARAMETER_ELEMENTS:
        raise ValueError("optimizer parameter element coverage changed")
    if {id(parameter) for parameter in flattened} != {
        id(parameter) for parameter in trainable
    }:
        raise ValueError("optimizer grouping is not the exact trainable-parameter set")
    if kind == "native_muon":
        counts = tuple(
            (item["parameter_count"], item["parameter_elements"]) for item in groups
        )
        hashes = tuple(item["parameter_names_sha256"] for item in groups)
        if counts != EXPECTED_MUON_GROUPS or hashes != EXPECTED_MUON_NAME_HASHES:
            raise ValueError("exact Muon/fallback grouping changed")
    elif len(groups) != 1 or groups[0]["parameter_count"] != 55:
        raise ValueError("non-Muon optimizer must have one all-parameter group")
    return groups


def option_contract(bundle, kind, cuda):
    children = optimizer_children(bundle.optimizer)
    group = children[0].param_groups[0]
    if kind == "fused_adamw":
        observed = {
            "capturable": bool(group["capturable"]),
            "fused": bool(group["fused"]),
        }
        expected = {"capturable": cuda, "fused": cuda}
    elif kind == "schedule_free_adamw":
        observed = {
            "foreach": bool(group["foreach"]),
            "train_mode": bool(group["train_mode"]),
            "external_scheduler": bundle.scheduler is not None,
        }
        expected = {"foreach": cuda, "train_mode": True, "external_scheduler": False}
    elif kind == "bounded_soap":
        observed = {
            "max_preconditioner_dim": int(group["max_preconditioner_dim"]),
            "precondition_frequency": int(group["precondition_frequency"]),
        }
        expected = {"max_preconditioner_dim": 512, "precondition_frequency": 20}
    elif kind == "device_safe_adafactor":
        observed = {
            "capturable": bool(group["capturable"]),
            "device_safe_group_step": bool(group["device_safe_group_step"]),
        }
        expected = {"capturable": False, "device_safe_group_step": True}
    elif kind == "capturable_nadam":
        observed = {
            "capturable": bool(group["capturable"]),
            "foreach": bool(group["foreach"]),
            "decoupled_weight_decay": bool(group["decoupled_weight_decay"]),
        }
        expected = {"capturable": cuda, "foreach": cuda, "decoupled_weight_decay": True}
    elif kind == "native_muon":
        fallback = children[1].param_groups[0]
        observed = {
            "fallback_capturable": bool(fallback["capturable"]),
            "fallback_fused": bool(fallback["fused"]),
            "ns_steps": int(children[0].param_groups[0]["ns_steps"]),
        }
        expected = {
            "fallback_capturable": cuda,
            "fallback_fused": cuda,
            "ns_steps": int(children[0].param_groups[0]["ns_steps"]),
        }
    elif kind == "ademamix":
        observed = {
            "alpha_warmup": int(group["alpha_warmup"]),
            "beta3_warmup": int(group["beta3_warmup"]),
        }
        expected = {"alpha_warmup": 250, "beta3_warmup": 250}
    else:
        raise ValueError(f"unknown kind {kind}")
    if observed != expected:
        raise ValueError(f"optimizer option contract changed: {observed} != {expected}")
    return observed


def schedule_free_lifecycle(model, bundle, device):
    optimizer = bundle.optimizer
    before = [parameter.detach().clone() for parameter in model.parameters()]
    returned = model.eval()
    if (
        returned is not model
        or model.training
        or any(group["train_mode"] for group in optimizer.param_groups)
    ):
        raise ValueError("model.eval did not synchronize Schedule-Free optimizer")
    eval_values = [parameter.detach().clone() for parameter in model.parameters()]
    if not any(not torch.equal(a, b) for a, b in zip(before, eval_values, strict=True)):
        raise ValueError("Schedule-Free eval interpolation did not occur")
    returned = model.train()
    if (
        returned is not model
        or not model.training
        or not all(group["train_mode"] for group in optimizer.param_groups)
    ):
        raise ValueError("model.train did not synchronize Schedule-Free optimizer")
    maximum_error = max(
        float((parameter - expected).abs().max().item())
        for parameter, expected in zip(model.parameters(), before, strict=True)
    )
    if maximum_error > 2e-6:
        raise ValueError(
            f"Schedule-Free train/eval round trip error too large: {maximum_error}"
        )
    recursive_state_contract(optimizer, device)
    return {"status": "passed", "maximum_parameter_roundtrip_error": maximum_error}


def validate_one_source(
    source: Path,
    expected_config: str,
    expected_kind: str,
    expected_batch: int,
    expected_lr: float,
    device_name: str,
):
    started = time.monotonic()
    if device_name == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("CUDA preflight requires exactly one visible GPU")
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
    elif device_name == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError("device must be cpu or cuda")
    lint_submission_source(source)
    module = load_module(
        source, f"batch_optimizer_confirmation_{expected_config}_{os.getpid()}"
    )
    if (
        module.OPTIMIZER_VARIANT != expected_config
        or module.OPTIMIZER_KIND != expected_kind
        or module.TRAIN_BATCH_SIZE != expected_batch
        or abs(module.LEARNING_RATE - expected_lr) > 1e-12
        or module.WEIGHT_DECAY != 0.03
        or module.DECODER_KL_WEIGHT not in (0.0, 0.1)
    ):
        raise ValueError("source identity differs")
    model = module.build_model(ModelSpec(17, 4, 500_000_000)).to(device)
    bundle = module.build_optimizer(model, OptimizerSpec(60.0, device_name))
    groups = parameter_group_contract(bundle, model, expected_kind)
    options = option_contract(bundle, expected_kind, device_name == "cuda")
    initial_official = validate_optimizer(bundle, model, device)
    initial_recursive = recursive_state_contract(bundle.optimizer, device)
    if initial_official or initial_recursive["tensor_elements"]:
        raise ValueError("optimizer created eager tensor state")
    if device_name == "cpu":
        wiring_model = module.build_model(ModelSpec(17, 4, 500_000_000))
        wiring_bundle = module.build_optimizer(
            wiring_model, OptimizerSpec(60.0, "cuda")
        )
        cuda_wiring = option_contract(wiring_bundle, expected_kind, True)
        del wiring_bundle, wiring_model
    else:
        cuda_wiring = options
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 1e-4)
    bundle.optimizer.step()
    if bundle.scheduler is not None:
        bundle.scheduler.step()
    post_official = validate_optimizer(bundle, model, device)
    post_recursive = recursive_state_contract(bundle.optimizer, device)
    expected_official, expected_recursive = EXPECTED_STATE[expected_kind]
    if (
        post_official != expected_official
        or post_recursive["tensor_elements"] != expected_recursive
    ):
        raise ValueError(
            f"post-step state differs: official={post_official}/{expected_official}, recursive={post_recursive['tensor_elements']}/{expected_recursive}"
        )
    for name, parameter in model.named_parameters():
        if not bool(torch.isfinite(parameter).all().item()):
            raise FloatingPointError(f"post-step parameter is non-finite: {name}")
    lifecycle = None
    if expected_kind == "schedule_free_adamw":
        # At k=1 the schedule-free x/y/z sequences coincide by construction.
        # A second distinct update is required to exercise evaluator mode interpolation.
        for parameter in model.parameters():
            parameter.grad = torch.full_like(parameter, 2e-4)
        bundle.optimizer.step()
        lifecycle = schedule_free_lifecycle(model, bundle, device)
    state_roundtrip(bundle.optimizer, device)
    if validate_optimizer(bundle, model, device) != expected_official:
        raise ValueError("official state changed after round trip")
    return {
        "schema_version": 1,
        "status": "passed",
        "source": str(source),
        "source_sha256": sha256(source),
        "config_id": expected_config,
        "optimizer_kind": expected_kind,
        "device": device_name,
        "parameter_groups": groups,
        "options": options,
        "cuda_wiring": cuda_wiring,
        "initial_official_state_elements": initial_official,
        "initial_recursive_state_elements": initial_recursive["tensor_elements"],
        "post_step_official_state_elements": post_official,
        "post_step_recursive_state_elements": post_recursive["tensor_elements"],
        "post_step_recursive_state_bytes": post_recursive["tensor_bytes"],
        "post_step_recursive_state_tensor_count": post_recursive["tensor_count"],
        "state_roundtrip": "passed",
        "schedule_free_lifecycle": lifecycle,
        "all_state_on_device": True,
        "all_state_finite": True,
        "elapsed_seconds": time.monotonic() - started,
    }


def check_source(args):
    output = Path(args.output).resolve()
    try:
        result = validate_one_source(
            Path(args.source).resolve(),
            args.expected_config,
            args.expected_kind,
            args.expected_batch,
            args.expected_lr,
            args.device,
        )
    except Exception as error:
        result = {
            "schema_version": 1,
            "status": "failed",
            "source": str(Path(args.source).resolve()),
            "config_id": args.expected_config,
            "optimizer_kind": args.expected_kind,
            "device": args.device,
            "error": f"{type(error).__name__}: {error}",
        }
        atomic_json(output, result)
        print(json.dumps(result, sort_keys=True), file=sys.stderr)
        raise
    atomic_json(output, result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


def check_run_root(args):
    root = Path(args.run_root).resolve()
    output = Path(args.output).resolve()
    task_path = root / "configs/batch-optimizer-confirmation-tasks.tsv"
    with task_path.open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    if len(tasks) != 8 or len({task["run_id"] for task in tasks}) != 8:
        raise ValueError("confirmation preflight requires eight unique tasks")
    expected = {
        (seed, variant)
        for seed in (887, 907, 911, 919)
        for variant in ("nextlat-full", "nextlat-zero")
    }
    if {(int(task["seed"]), task["variant"]) for task in tasks} != expected:
        raise ValueError("fresh-seed/full-zero confirmation coverage changed")
    tasks_by_source = {}
    for task in tasks:
        previous = tasks_by_source.setdefault(task["source_id"], task)
        if (
            task["source"] != previous["source"]
            or task["optimizer_kind"] != previous["optimizer_kind"]
            or task["config_id"] != previous["config_id"]
            or task["batch_size"] != previous["batch_size"]
            or task["learning_rate"] != previous["learning_rate"]
        ):
            raise ValueError(f"source identity differs: {task['source_id']}")
    if len(tasks_by_source) != 2:
        raise ValueError("confirmation paired source coverage is not exactly two")
    if {task["config_id"] for task in tasks_by_source.values()} != set(EXPECTED_IDS):
        raise ValueError("sole confirmation cell identity changed")
    if any(
        task["optimizer_kind"] != "native_muon"
        or int(task["batch_size"]) != 128
        or abs(float(task["learning_rate"]) - 0.0006) > 1e-12
        for task in tasks_by_source.values()
    ):
        raise ValueError("pinned Muon/batch/LR source contract changed")
    records, failures = [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="batch-optimizer-confirmation-contracts-", dir=output.parent
    ) as temporary:
        temporary_root = Path(temporary)
        for index, (source_id, task) in enumerate(tasks_by_source.items()):
            child_output = temporary_root / f"{source_id}-{index}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "check-source",
                "--source",
                str(root / task["source"]),
                "--expected-config",
                task["config_id"],
                "--expected-kind",
                task["optimizer_kind"],
                "--expected-batch",
                task["batch_size"],
                "--expected-lr",
                task["learning_rate"],
                "--device",
                args.device,
                "--output",
                str(child_output),
            ]
            completed = subprocess.run(
                command, text=True, capture_output=True, check=False
            )
            if child_output.is_file():
                record = json.loads(child_output.read_text())
            else:
                record = {
                    "status": "failed",
                    "config_id": task["config_id"],
                    "source_id": source_id,
                    "error": "isolated process emitted no record",
                }
            record["source_id"] = source_id
            record["isolated_process_exit_code"] = completed.returncode
            records.append(record)
            if completed.returncode or record.get("status") != "passed":
                failures.append(
                    {
                        "source_id": source_id,
                        "config_id": task["config_id"],
                        "error": record.get("error", completed.stderr[-2000:]),
                    }
                )
    result = {
        "schema_version": 1,
        "status": "passed" if not failures else "failed",
        "launch_eligible": not failures,
        "device": args.device,
        "required_configuration_count": 1,
        "required_source_count": 2,
        "passed_source_count": sum(
            record.get("status") == "passed" for record in records
        ),
        "failed_source_count": len(failures),
        "isolation": "one fresh Python process per standalone paired source",
        "records": records,
        "failures": failures,
    }
    atomic_json(output, result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if failures:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    source = subparsers.add_parser("check-source")
    source.add_argument("--source", required=True)
    source.add_argument("--expected-config", required=True)
    source.add_argument("--expected-kind", required=True)
    source.add_argument("--expected-batch", required=True, type=int)
    source.add_argument("--expected-lr", required=True, type=float)
    source.add_argument("--device", choices=("cpu", "cuda"), required=True)
    source.add_argument("--output", required=True)
    source.set_defaults(function=check_source)
    root = subparsers.add_parser("check-run-root")
    root.add_argument("--run-root", required=True)
    root.add_argument("--device", choices=("cpu", "cuda"), required=True)
    root.add_argument("--output", required=True)
    root.set_defaults(function=check_run_root)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
