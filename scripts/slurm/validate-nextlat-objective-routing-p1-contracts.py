#!/usr/bin/env python3
"""Official, optimizer, objective, and gradient-route contracts for routing sources."""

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
import time
from pathlib import Path

import torch

from benchmark import ModelSpec, OptimizerSpec
from benchmark.validation import lint_submission_source, validate_optimizer

METHOD_IDS = tuple(f"M{i}" for i in range(7))
BASE_PARAMETER_TENSORS = 55
BASE_PARAMETER_ELEMENTS = 15_500_052
BASE_MODEL_STATE_ELEMENTS = 15_500_084
BASE_OPTIMIZER_STATE_ELEMENTS = 31_000_159


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def walk_tensors(value, prefix="root"):
    if torch.is_tensor(value):
        yield prefix, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from walk_tensors(item, f"{prefix}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from walk_tensors(item, f"{prefix}[{index}]")


def state_contract(optimizer, device: torch.device) -> dict:
    records = list(walk_tensors(optimizer.state, "state"))
    records += list(
        walk_tensors(
            [
                {k: v for k, v in group.items() if k != "params"}
                for group in optimizer.param_groups
            ],
            "groups",
        )
    )
    wrong = [name for name, tensor in records if tensor.device != device]
    nonfinite = [
        name
        for name, tensor in records
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all().item())
    ]
    if wrong or nonfinite:
        raise ValueError(
            f"optimizer recursive state invalid: off-device={wrong[:4]}, nonfinite={nonfinite[:4]}"
        )
    return {
        "tensor_count": len(records),
        "tensor_elements": sum(tensor.numel() for _, tensor in records),
        "tensor_bytes": sum(
            tensor.numel() * tensor.element_size() for _, tensor in records
        ),
    }


def structures_equal(left, right, path="root") -> None:
    if torch.is_tensor(left) or torch.is_tensor(right):
        if not (
            torch.is_tensor(left)
            and torch.is_tensor(right)
            and left.shape == right.shape
            and left.dtype == right.dtype
            and left.device == right.device
            and torch.equal(left, right)
        ):
            raise ValueError(f"state round trip changed at {path}")
    elif type(left) is not type(right):
        raise ValueError(f"state round trip type changed at {path}")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f"state keys changed at {path}")
        for key in left:
            structures_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (tuple, list)):
        if len(left) != len(right):
            raise ValueError(f"state length changed at {path}")
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            structures_equal(a, b, f"{path}[{index}]")
    elif left != right:
        raise ValueError(f"state scalar changed at {path}")


def route_contract(
    module, model, device: torch.device, method_id: str, variant: str
) -> dict:
    torch.manual_seed(12345)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(12345)
    model.train()
    model.zero_grad(set_to_none=True)
    prompt = torch.tensor([[7, 8]], dtype=torch.long, device=device)
    prompt_mask = torch.ones_like(prompt, dtype=torch.bool)
    labels = torch.tensor([[9, 10]], dtype=torch.long, device=device)
    valid = torch.ones_like(labels, dtype=torch.bool)
    _, deferred = model(prompt, attention_mask=prompt_mask)
    loss, debug = deferred.compute(labels, valid)
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("objective is non-finite")
    reconstructed = debug["diffusion_loss"] + debug["weighted_auxiliary_loss"]
    error = float((debug["total_loss"] - reconstructed).detach().abs().item())
    if error > 1e-6 or float((loss - debug["total_loss"]).detach().abs().item()) > 1e-6:
        raise ValueError(f"objective identity changed: {error}")
    multiplier = float(debug["effective_auxiliary_multiplier"])
    if abs(multiplier - 1 / 250) > 1e-12:
        raise ValueError("first-call linear ramp changed")
    target_gradient = torch.autograd.grad(
        debug["decoder_kl_loss"],
        debug["target_token_embeddings"],
        retain_graph=True,
        allow_unused=True,
    )[0]
    source_gradient = torch.autograd.grad(
        debug["decoder_kl_loss"],
        debug["source_latent"],
        retain_graph=True,
        allow_unused=True,
    )[0]
    target_active = target_gradient is not None and bool(
        target_gradient.detach().abs().sum().gt(0).item()
    )
    source_active = source_gradient is not None and bool(
        source_gradient.detach().abs().sum().gt(0).item()
    )
    expected_target = method_id in {"M0", "M1"}
    expected_source = method_id != "M3"
    if target_active != expected_target or source_active != expected_source:
        raise ValueError(
            f"{method_id}: gradient route changed: source={source_active}/{expected_source}, target={target_active}/{expected_target}"
        )
    if method_id == "M4":
        before = float(debug["pcgrad_dot_before"])
        after = float(debug["pcgrad_dot_after"])
        tolerance = 2e-5 * max(1.0, abs(before))
        if after < -tolerance or (before >= 0 and abs(after - before) > tolerance):
            raise ValueError(
                f"priority PCGrad projection identity failed: {before}, {after}"
            )
    if method_id == "M5":
        ratio = float(debug["detached_loss_ratio"])
        expected = min(
            max(
                float(debug["diffusion_loss"].detach())
                / max(float(debug["decoder_kl_loss"].detach()), 1e-8),
                0.25,
            ),
            4.0,
        )
        if not 0.25 <= ratio <= 4.0 or abs(ratio - expected) > 2e-5:
            raise ValueError("clipped ratio identity failed")
    loss.backward()
    uncertainty_grad = None
    if method_id == "M6":
        parameter = dict(model.named_parameters()).get("uncertainty_log_scale")
        if (
            parameter is None
            or parameter.grad is None
            or not bool(torch.isfinite(parameter.grad).item())
        ):
            raise ValueError("learned uncertainty parameter lacks a finite gradient")
        uncertainty_grad = float(parameter.grad)
        if variant == "nextlat-zero" and abs(uncertainty_grad) > 1e-12:
            raise ValueError("zero control trains learned uncertainty")
    return {
        "objective_identity_error": error,
        "first_call_multiplier": multiplier,
        "source_latent_route_active": source_active,
        "target_action_route_active": target_active,
        "uncertainty_gradient": uncertainty_grad,
    }


def validate_one(source: Path, method_id: str, variant: str, device_name: str) -> dict:
    started = time.monotonic()
    if device_name == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("CUDA preflight requires one visible GPU")
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
    elif device_name == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(device_name)
    lint_submission_source(source)
    module = load_module(source, f"routing_{method_id}_{variant}_{os.getpid()}")
    if (
        module.OBJECTIVE_ROUTING_METHOD != method_id
        or module.OPTIMIZER_VARIANT != "A1_fused_adamw"
    ):
        raise ValueError("source identity differs")
    expected_weight = 0.1 if variant == "nextlat-full" else 0.0
    if module.DECODER_KL_WEIGHT != expected_weight or module.LEARNING_RATE != 0.0006:
        raise ValueError("source treatment/optimizer constants differ")
    model = module.build_model(ModelSpec(17, 4, 500_000_000)).to(device)
    named = list(model.named_parameters())
    learned = method_id == "M6"
    expected_tensors = BASE_PARAMETER_TENSORS + int(learned)
    expected_elements = BASE_PARAMETER_ELEMENTS + int(learned)
    if (
        len(named) != expected_tensors
        or sum(p.numel() for _, p in named) != expected_elements
    ):
        raise ValueError("model parameter contract differs")
    if sum(
        t.numel() for t in model.state_dict().values()
    ) != BASE_MODEL_STATE_ELEMENTS + int(learned):
        raise ValueError("model persistent-state contract differs")
    uncertainty_names = [name for name, _ in named if name == "uncertainty_log_scale"]
    if uncertainty_names != (["uncertainty_log_scale"] if learned else []):
        raise ValueError("learned uncertainty parameter registration differs")
    route = route_contract(module, model, device, method_id, variant)
    model.zero_grad(set_to_none=True)
    bundle = module.build_optimizer(model, OptimizerSpec(60.0, device_name))
    groups = bundle.optimizer.param_groups
    flattened = [parameter for group in groups for parameter in group["params"]]
    if (
        len(groups) != 1
        or len(flattened) != expected_tensors
        or len({id(p) for p in flattened}) != expected_tensors
        or {id(p) for p in flattened} != {id(p) for _, p in named}
    ):
        raise ValueError(
            "optimizer does not include every model parameter exactly once"
        )
    group = groups[0]
    options = {"capturable": bool(group["capturable"]), "fused": bool(group["fused"])}
    if options != {"capturable": device.type == "cuda", "fused": device.type == "cuda"}:
        raise ValueError("fused AdamW device wiring differs")
    if (
        validate_optimizer(bundle, model, device) != 0
        or state_contract(bundle.optimizer, device)["tensor_elements"] != 0
    ):
        raise ValueError("optimizer created eager state")
    for parameter in flattened:
        parameter.grad = torch.full_like(parameter, 1e-4)
    bundle.optimizer.step()
    bundle.scheduler.step()
    official_state = validate_optimizer(bundle, model, device)
    recursive = state_contract(bundle.optimizer, device)
    expected_state = BASE_OPTIMIZER_STATE_ELEMENTS + (3 if learned else 0)
    if (
        official_state != expected_state
        or recursive["tensor_elements"] != expected_state
    ):
        raise ValueError(
            f"post-step state differs: {official_state}/{recursive['tensor_elements']}/{expected_state}"
        )
    before = copy.deepcopy(bundle.optimizer.state_dict())
    bundle.optimizer.load_state_dict(copy.deepcopy(before))
    after = bundle.optimizer.state_dict()
    structures_equal(before, after)
    state_contract(bundle.optimizer, device)
    return {
        "schema_version": 1,
        "status": "passed",
        "source": str(source),
        "source_sha256": sha256(source),
        "method_id": method_id,
        "variant": variant,
        "device": device_name,
        "parameter_tensors": expected_tensors,
        "parameter_elements": expected_elements,
        "model_state_elements": BASE_MODEL_STATE_ELEMENTS + int(learned),
        "optimizer_options": options,
        "optimizer_parameter_inclusion": "exactly-once",
        "initial_optimizer_state_elements": 0,
        "post_step_optimizer_state_elements": official_state,
        "recursive_optimizer_state": recursive,
        "state_round_trip": "passed",
        "objective_and_gradient_route": route,
        "elapsed_seconds": time.monotonic() - started,
    }


def check_source(args) -> None:
    result = validate_one(
        Path(args.source).resolve(), args.method_id, args.variant, args.device
    )
    atomic_json(Path(args.output).resolve(), result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


def check_run_root(args) -> None:
    root = Path(args.run_root).resolve()
    with (root / "configs/objective-routing-tasks.tsv").open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    unique = {}
    for task in tasks:
        unique[task["source"]] = (task["method_id"], task["variant"])
    if len(tasks) != 28 or len(unique) != 14:
        raise ValueError("expected exact 28 tasks / 14 sources")
    output_root = (
        Path(args.output).resolve().parent / f".{Path(args.output).name}.sources"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    for index, (relative, (method_id, variant)) in enumerate(sorted(unique.items())):
        output = output_root / f"{index:02d}-{method_id}-{variant}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "check-source",
            "--source",
            str(root / relative),
            "--method-id",
            method_id,
            "--variant",
            variant,
            "--device",
            args.device,
            "--output",
            str(output),
        ]
        process = subprocess.run(command, text=True, capture_output=True, check=False)
        if process.returncode:
            failures.append(
                {
                    "source": relative,
                    "returncode": process.returncode,
                    "stdout": process.stdout[-2000:],
                    "stderr": process.stderr[-4000:],
                }
            )
        else:
            results.append(json.loads(output.read_text()))
    payload = {
        "schema_version": 1,
        "status": "passed" if not failures else "failed",
        "launch_eligible": not failures,
        "device": args.device,
        "required_method_count": 7,
        "required_source_count": 14,
        "passed_source_count": len(results),
        "failed_source_count": len(failures),
        "results": results,
        "failures": failures,
    }
    atomic_json(Path(args.output).resolve(), payload)
    print(json.dumps(payload, sort_keys=True, allow_nan=False))
    if failures:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    one = sub.add_parser("check-source")
    one.add_argument("--source", required=True)
    one.add_argument("--method-id", choices=METHOD_IDS, required=True)
    one.add_argument(
        "--variant", choices=("nextlat-full", "nextlat-zero"), required=True
    )
    one.add_argument("--device", choices=("cpu", "cuda"), required=True)
    one.add_argument("--output", required=True)
    one.set_defaults(func=check_source)
    root = sub.add_parser("check-run-root")
    root.add_argument("--run-root", required=True)
    root.add_argument("--device", choices=("cpu", "cuda"), required=True)
    root.add_argument("--output", required=True)
    root.set_defaults(func=check_run_root)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
