#!/usr/bin/env python3
"""Isolated official optimizer coverage, device, step, and round-trip checks."""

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

EXPECTED_PARAMETER_TENSORS = 55
EXPECTED_PARAMETER_ELEMENTS = 15_500_052
EXPECTED_STATE_ELEMENTS = {
    "fused_adamw": 31_000_159,
    "muon": 15_550_020,
    "lion": 15_500_052,
    "radam": 31_000_159,
}
EXPECTED_MUON_GROUPS = ((27, 15_450_112), (28, 49_940))
EXPECTED_MUON_NAME_HASHES = (
    "62cc1e6e305a3c7fe34eef52304bcaee2cf67d2b5ea46fcfe227aa40f355e368",
    "02b7805af7561368e042cbd70795d265b40dbcfab7ecdd74c4eb70c93310f55a",
)
EXPECTED_CONFIG_IDS = ("A0", "A1", "M0", "M1", "L0", "L1", "R0", "R1")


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
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load generated source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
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
        nonparameter_groups = [
            {key: value for key, value in group.items() if key != "params"}
            for group in child.param_groups
        ]
        records.extend(
            walk_tensors(nonparameter_groups, f"child[{child_index}].groups")
        )
    wrong_device = [path for path, value in records if value.device != device]
    nonfinite = [
        path
        for path, value in records
        if (value.is_floating_point() or value.is_complex())
        and not bool(torch.isfinite(value).all().item())
    ]
    if wrong_device:
        raise ValueError(f"optimizer state is not on {device}: {wrong_device[:5]}")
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


def assert_structures_equal(left, right, path="root") -> None:
    if torch.is_tensor(left) or torch.is_tensor(right):
        if not (torch.is_tensor(left) and torch.is_tensor(right)):
            raise ValueError(f"round-trip tensor type differs at {path}")
        if (
            left.shape != right.shape
            or left.dtype != right.dtype
            or left.device != right.device
            or not torch.equal(left, right)
        ):
            raise ValueError(f"round-trip tensor differs at {path}")
        return
    if type(left) is not type(right):
        raise ValueError(f"round-trip type differs at {path}")
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f"round-trip keys differ at {path}")
        for key in left:
            assert_structures_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise ValueError(f"round-trip length differs at {path}")
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            assert_structures_equal(a, b, f"{path}[{index}]")
    elif left != right:
        raise ValueError(f"round-trip value differs at {path}")


def state_roundtrip(optimizer, device: torch.device) -> dict:
    before = copy.deepcopy(optimizer.state_dict())
    optimizer.load_state_dict(copy.deepcopy(before))
    after = optimizer.state_dict()
    assert_structures_equal(before, after)
    recursive = recursive_state_contract(optimizer, device)
    return {
        "status": "passed",
        "top_level_keys": sorted(before),
        "post_load_recursive_state": recursive,
    }


def parameter_group_contract(bundle, model, optimizer_kind: str) -> list[dict]:
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = []
    flattened = []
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
    if len(flattened) != EXPECTED_PARAMETER_TENSORS:
        raise ValueError("optimizer parameter-tensor coverage changed")
    if len({id(parameter) for parameter in flattened}) != len(flattened):
        raise ValueError("optimizer contains duplicate parameters")
    if sum(parameter.numel() for parameter in flattened) != EXPECTED_PARAMETER_ELEMENTS:
        raise ValueError("optimizer parameter-element coverage changed")
    if optimizer_kind == "muon":
        observed = tuple(
            (group["parameter_count"], group["parameter_elements"]) for group in groups
        )
        hashes = tuple(group["parameter_names_sha256"] for group in groups)
        if observed != EXPECTED_MUON_GROUPS or hashes != EXPECTED_MUON_NAME_HASHES:
            raise ValueError(
                f"exact Muon/fallback grouping changed: groups={observed}, hashes={hashes}"
            )
    elif len(groups) != 1 or groups[0]["parameter_count"] != 55:
        raise ValueError("non-Muon optimizer must have one all-parameter group")
    return groups


def cuda_option_contract(bundle, optimizer_kind: str, expected: bool) -> dict:
    children = optimizer_children(bundle.optimizer)
    if optimizer_kind == "fused_adamw":
        group = children[0].param_groups[0]
        observed = {
            "capturable": bool(group["capturable"]),
            "fused": bool(group["fused"]),
        }
        required = {"capturable": expected, "fused": expected}
    elif optimizer_kind == "muon":
        if len(children) != 2:
            raise ValueError("Muon hybrid child coverage changed")
        group = children[1].param_groups[0]
        observed = {
            "fallback_capturable": bool(group["capturable"]),
            "fallback_fused": bool(group["fused"]),
        }
        required = {
            "fallback_capturable": expected,
            "fallback_fused": expected,
        }
    elif optimizer_kind == "radam":
        group = children[0].param_groups[0]
        observed = {
            "capturable": bool(group["capturable"]),
            "foreach": bool(group["foreach"]),
            "decoupled_weight_decay": bool(group["decoupled_weight_decay"]),
        }
        required = {
            "capturable": expected,
            "foreach": expected,
            "decoupled_weight_decay": True,
        }
    else:
        observed = {"capturable_not_applicable": True}
        required = observed
    if observed != required:
        raise ValueError(f"CUDA optimizer options differ: {observed} != {required}")
    return observed


def validate_one_source(
    source: Path,
    expected_config: str,
    expected_kind: str,
    device_name: str,
) -> dict:
    started = time.monotonic()
    if device_name not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA preflight requested but CUDA is unavailable")
        if torch.cuda.device_count() != 1:
            raise RuntimeError(
                "isolated CUDA preflight requires exactly one visible GPU"
            )
        torch.cuda.set_device(0)
        # Match the pinned official runner, whose manifest resolves to cuda:0.
        # A generic torch.device("cuda") does not compare equal to state tensors
        # materialized on torch.device("cuda:0"), despite targeting the same GPU.
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    lint_submission_source(source)
    module_name = f"nextlat_optimizer_contract_{expected_config}_{os.getpid()}"
    module = load_module(source, module_name)
    if module.OPTIMIZER_VARIANT != expected_config:
        raise ValueError("source config ID differs")
    if module.OPTIMIZER_KIND != expected_kind:
        raise ValueError("source optimizer kind differs")

    model = module.build_model(ModelSpec(17, 4, 500_000_000)).to(device)
    bundle = module.build_optimizer(model, OptimizerSpec(60.0, device_name))
    groups = parameter_group_contract(bundle, model, expected_kind)
    options = cuda_option_contract(bundle, expected_kind, device_name == "cuda")
    initial_official = validate_optimizer(bundle, model, device)
    initial_recursive = recursive_state_contract(bundle.optimizer, device)
    if initial_official != 0 or initial_recursive["tensor_elements"] != 0:
        raise ValueError(
            "optimizer created unexpected eager tensor state: "
            f"official={initial_official}, recursive={initial_recursive['tensor_elements']}"
        )

    # Even the login-node CPU preflight verifies that a CUDA OptimizerSpec wires
    # capturable/fused/foreach options. The allocation preflight below executes
    # the same contract and one actual step on each isolated GPU.
    cuda_wiring = options
    if device_name == "cpu":
        cuda_probe = module.build_optimizer(model, OptimizerSpec(60.0, "cuda"))
        cuda_wiring = cuda_option_contract(cuda_probe, expected_kind, True)
        del cuda_probe

    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 1e-4)
    bundle.optimizer.step()
    if bundle.scheduler is not None:
        bundle.scheduler.step()

    post_official = validate_optimizer(bundle, model, device)
    post_recursive = recursive_state_contract(bundle.optimizer, device)
    expected_state = EXPECTED_STATE_ELEMENTS[expected_kind]
    if post_official != expected_state:
        raise ValueError(
            f"official post-step state {post_official} != {expected_state}"
        )
    if post_recursive["tensor_elements"] != expected_state:
        raise ValueError(
            "recursive post-step state "
            f"{post_recursive['tensor_elements']} != {expected_state}"
        )
    for name, parameter in model.named_parameters():
        if not bool(torch.isfinite(parameter).all().item()):
            raise FloatingPointError(f"post-step parameter is non-finite: {name}")
    roundtrip = state_roundtrip(bundle.optimizer, device)
    revalidated_official = validate_optimizer(bundle, model, device)
    if revalidated_official != expected_state:
        raise ValueError("official state count changed after state_dict round-trip")

    return {
        "schema_version": 1,
        "status": "passed",
        "source": str(source),
        "source_sha256": sha256(source),
        "config_id": expected_config,
        "optimizer_kind": expected_kind,
        "device": device_name,
        "parameter_groups": groups,
        "cuda_wiring": cuda_wiring,
        "initial_official_state_elements": initial_official,
        "initial_recursive_state_elements": initial_recursive["tensor_elements"],
        "post_step_official_state_elements": post_official,
        "post_step_recursive_state_elements": post_recursive["tensor_elements"],
        "post_step_recursive_state_bytes": post_recursive["tensor_bytes"],
        "state_roundtrip": roundtrip["status"],
        "all_state_on_device": True,
        "all_state_finite": True,
        "elapsed_seconds": time.monotonic() - started,
    }


def check_source(args) -> None:
    output = Path(args.output).resolve()
    try:
        result = validate_one_source(
            Path(args.source).resolve(),
            args.expected_config,
            args.expected_kind,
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


def check_run_root(args) -> None:
    root = Path(args.run_root).resolve()
    output = Path(args.output).resolve()
    stage2_path = root / "configs" / "stage2-tasks.tsv"
    stage1_path = root / "configs" / "stage1-tasks.tsv"
    stage0_path = root / "configs" / "stage0-tasks.tsv"
    task_path = next(
        path for path in (stage2_path, stage1_path, stage0_path) if path.is_file()
    )
    with task_path.open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    expected_task_count = 8 if task_path == stage2_path else 16
    if (
        len(tasks) != expected_task_count
        or len({task["run_id"] for task in tasks}) != expected_task_count
    ):
        raise ValueError(
            f"preflight requires exactly {expected_task_count} unique tasks"
        )
    prespecification = json.loads(
        (root / "configs" / "prespecification.json").read_text()
    )
    if task_path == stage2_path:
        representative_ids = (prespecification["stage2"]["configuration"],)
        if representative_ids != ("L1",):
            raise ValueError("Stage-2 preflight requires sole L1 coverage")
        configuration_map = {
            item["id"]: item for item in prespecification["stage0_configurations"]
        }
        configurations = [configuration_map["L1"]]
        task_by_source = {}
        for task in tasks:
            key = (task["config_id"], task["variant"])
            previous = task_by_source.setdefault(key, task)
            if task["source"] != previous["source"]:
                raise ValueError(f"{key}: source differs between Stage-2 seeds")
        expected_keys = {
            ("L1", "nextlat-full"),
            ("L1", "nextlat-zero"),
        }
        if set(task_by_source) != expected_keys:
            raise ValueError("Stage-2 preflight paired source coverage changed")
        source_items = [
            (configuration_map["L1"], task_by_source[("L1", variant)])
            for variant in ("nextlat-full", "nextlat-zero")
        ]
    elif task_path == stage1_path:
        representative_ids = tuple(prespecification["stage1"]["representatives"])
        if representative_ids != ("A1", "M1", "L1", "R0"):
            raise ValueError("Stage-1 preflight representative coverage/order changed")
        configuration_map = {
            item["id"]: item for item in prespecification["stage0_configurations"]
        }
        configurations = [configuration_map[item] for item in representative_ids]
        task_by_source = {}
        for task in tasks:
            key = (task["config_id"], task["variant"])
            previous = task_by_source.setdefault(key, task)
            if task["source"] != previous["source"]:
                raise ValueError(f"{key}: source differs between seeds")
        expected_keys = {
            (config_id, variant)
            for config_id in representative_ids
            for variant in ("nextlat-full", "nextlat-zero")
        }
        if set(task_by_source) != expected_keys:
            raise ValueError("Stage-1 preflight paired source coverage changed")
        source_items = [
            (configuration_map[config_id], task_by_source[(config_id, variant)])
            for config_id in representative_ids
            for variant in ("nextlat-full", "nextlat-zero")
        ]
    else:
        configurations = prespecification["stage0_configurations"]
        if tuple(item["id"] for item in configurations) != EXPECTED_CONFIG_IDS:
            raise ValueError("preflight configuration coverage/order changed")
        task_by_config = {}
        for task in tasks:
            previous = task_by_config.setdefault(task["config_id"], task)
            if task["source"] != previous["source"]:
                raise ValueError(f"{task['config_id']}: source differs between seeds")
        if set(task_by_config) != set(EXPECTED_CONFIG_IDS):
            raise ValueError("preflight task configuration coverage changed")
        source_items = [(item, task_by_config[item["id"]]) for item in configurations]

    records = []
    failures = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="optimizer-contracts-", dir=output.parent
    ) as tmp:
        temporary_root = Path(tmp)
        for source_index, (item, task) in enumerate(source_items):
            source = root / task["source"]
            child_output = temporary_root / f"{item['id']}-{source_index}.json"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "check-source",
                "--source",
                str(source),
                "--expected-config",
                item["id"],
                "--expected-kind",
                item["kind"],
                "--device",
                args.device,
                "--output",
                str(child_output),
            ]
            completed = subprocess.run(
                command,
                text=True,
                capture_output=True,
                check=False,
            )
            if child_output.is_file():
                record = json.loads(child_output.read_text())
            else:
                record = {
                    "status": "failed",
                    "config_id": item["id"],
                    "optimizer_kind": item["kind"],
                    "device": args.device,
                    "error": "isolated process produced no contract record",
                }
            record["isolated_process_exit_code"] = completed.returncode
            records.append(record)
            if completed.returncode != 0 or record.get("status") != "passed":
                failures.append(
                    {
                        "config_id": item["id"],
                        "source": task["source"],
                        "error": record.get("error", completed.stderr[-2000:]),
                    }
                )
    result = {
        "schema_version": 1,
        "status": "passed" if not failures else "failed",
        "launch_eligible": not failures,
        "device": args.device,
        "isolation": "one fresh Python process per standalone source",
        "required_configuration_count": len(configurations),
        "required_source_count": len(source_items),
        "passed_configuration_count": len(records) - len(failures),
        "failed_configuration_count": len(failures),
        "failures": failures,
        "task_file_sha256": sha256(task_path),
        "configurations": records,
    }
    atomic_json(output, result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if failures:
        raise SystemExit("optimizer contract preflight failed closed")


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    source = subparsers.add_parser("check-source")
    source.add_argument("--source", required=True)
    source.add_argument("--expected-config", required=True)
    source.add_argument(
        "--expected-kind", choices=sorted(EXPECTED_STATE_ELEMENTS), required=True
    )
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
