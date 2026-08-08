#!/usr/bin/env python3
"""Fail-closed mathematical, routing, source, optimizer, and CUDA contracts."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmark import ModelSpec, OptimizerSpec
from benchmark.validation import lint_submission_source, validate_optimizer

SEED = 827
SEEDS = (827, 829)
VARIANTS = ("nextlat-full", "nextlat-zero")
IDS = ("F20", "F13", "F09", "F11", "F24", "F14")
HEAD_CONTRACTS = {
    "H0": {
        "parameter_tensors": 53,
        "parameter_elements": 15_041_300,
        "model_state_elements": 15_041_332,
    },
    "H1": {
        "parameter_tensors": 55,
        "parameter_elements": 17_138_452,
        "model_state_elements": 17_138_484,
    },
    "H2": {
        "parameter_tensors": 60,
        "parameter_elements": 15_435_028,
        "model_state_elements": 15_435_060,
    },
    "LEGACY": {
        "parameter_tensors": 55,
        "parameter_elements": 15_500_052,
        "model_state_elements": 15_500_084,
    },
}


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
            raise ValueError(f"checkpoint/state changed at {path}")
    elif type(left) is not type(right):
        raise ValueError(f"checkpoint/state type changed at {path}")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f"checkpoint/state keys changed at {path}")
        for key in left:
            structures_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (tuple, list)):
        if len(left) != len(right):
            raise ValueError(f"checkpoint/state length changed at {path}")
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            structures_equal(a, b, f"{path}[{index}]")
    elif left != right:
        raise ValueError(f"checkpoint/state scalar changed at {path}")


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
        "tensor_elements": sum(t.numel() for _, t in records),
        "tensor_bytes": sum(t.numel() * t.element_size() for _, t in records),
    }


def masked_average(pointwise: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(pointwise.dtype)
    return (pointwise * weights).sum() / weights.sum().clamp_min(1.0)


def independent_auxiliary_identities(module, debug, task: dict[str, str]) -> dict:
    mask = (
        debug["generation_mask"]
        if task["auxiliary_mask"] == "M0"
        else debug["packed_attention"]
    )
    if not torch.equal(mask, debug["auxiliary_mask"]):
        raise ValueError("selected auxiliary mask differs")
    prediction = debug["predicted_target_latent"].float()
    target = debug["target_latent"].detach().float()
    source = debug["source_latent_aux"]
    if task["latent_loss"] == "L0":
        pointwise = F.smooth_l1_loss(prediction, target, reduction="none")
        weights = mask.unsqueeze(-1).to(pointwise.dtype)
        expected_latent = (pointwise * weights).sum() / weights.expand_as(
            pointwise
        ).sum().clamp_min(1.0)
        active_count = int(mask.sum().item())
    else:
        target_delta = (target - source.detach().float()).detach()
        predicted_delta = prediction - source.float()
        energy = target_delta.square().mean(dim=-1).detach()
        if task["latent_loss"] == "L1":
            pointwise = (predicted_delta - target_delta).square().mean(
                dim=-1
            ) / energy.clamp_min(1e-8)
            active = mask
        elif task["latent_loss"] == "L2":
            pointwise = 1 - F.cosine_similarity(
                predicted_delta, target_delta, dim=-1, eps=1e-8
            )
            active = mask & energy.gt(1e-12)
        else:
            raise ValueError(task["latent_loss"])
        expected_latent = masked_average(pointwise, active)
        active_count = int(active.sum().item())
    temperature = float(task["temperature"])
    teacher = (
        debug["teacher_logits"].float()[
            ..., module.ANSWER_TOKEN_START : debug["teacher_logits"].shape[-1] - 1
        ]
        / temperature
    )
    # Internal support ends at model.mask_id; infer it from student width minus one.
    support_stop = debug["predicted_target_logits"].shape[-1] - 1
    teacher = (
        debug["teacher_logits"].float()[..., module.ANSWER_TOKEN_START : support_stop]
        / temperature
    )
    student = (
        debug["predicted_target_logits"].float()[
            ..., module.ANSWER_TOKEN_START : support_stop
        ]
        / temperature
    )
    teacher_log = F.log_softmax(teacher.detach(), dim=-1)
    student_log = F.log_softmax(student, dim=-1)
    pointwise_kl = (
        F.kl_div(student_log, teacher_log, reduction="none", log_target=True).sum(
            dim=-1
        )
        * temperature**2
    )
    expected_kl = masked_average(pointwise_kl, mask)
    latent_error = float((debug["latent_loss"] - expected_latent).detach().abs().item())
    kl_error = float((debug["decoder_kl_loss"] - expected_kl).detach().abs().item())
    if latent_error > 1e-6 or kl_error > 1e-6 or active_count <= 0:
        raise ValueError(
            f"analytical auxiliary identity failed: latent={latent_error}, kl={kl_error}, active={active_count}"
        )
    return {
        "latent_identity_error": latent_error,
        "temperature_squared_kl_identity_error": kl_error,
        "active_latent_tokens": active_count,
    }


def time_contract(module, model, debug, task: dict[str, str]) -> dict:
    source, target = (
        debug["time"].detach().float(),
        debug["target_time"].detach().float(),
    )
    if (
        bool((source < target).any().item())
        or bool((target < 0).any().item())
        or bool((source > 1 - module.T_EPS + 1e-6).any().item())
    ):
        raise ValueError("time ordering/range differs")
    stride = (1 - module.T_EPS) / model.sampling_steps
    horizon = debug["time_horizon"].detach().long()
    grid_index = debug["inference_grid_index"].detach().long()
    if task["time_pairing"] == "P0":
        expected = (source - stride).clamp_min(0)
        if (
            not bool(horizon.eq(1).all().item())
            or not bool(grid_index.eq(-1).all().item())
            or not torch.allclose(target, expected, atol=2e-7, rtol=0)
        ):
            raise ValueError("P0 one-stride identity failed")
    elif task["time_pairing"] == "P1":
        counts = torch.bincount(horizon, minlength=5)[1:5].cpu().tolist()
        if (
            len(set(counts)) != 1
            or any(count <= 0 for count in counts)
            or not bool(grid_index.eq(-1).all().item())
        ):
            raise ValueError(f"P1 balanced horizon identity failed: {counts}")
        expected = (source - horizon.float() * stride).clamp_min(0)
        if not torch.allclose(target, expected, atol=2e-7, rtol=0):
            raise ValueError("P1 horizon time identity failed")
    elif task["time_pairing"] == "P2":
        grid = torch.linspace(
            1 - module.T_EPS, 0.0, model.sampling_steps + 1, device=source.device
        )
        if (
            not bool(horizon.eq(1).all().item())
            or bool((grid_index < 0).any().item())
            or bool((grid_index >= model.sampling_steps).any().item())
        ):
            raise ValueError("P2 grid index identity failed")
        if not torch.equal(source, grid[grid_index]) or not torch.equal(
            target, grid[grid_index + 1]
        ):
            raise ValueError("P2 exact inference-grid membership failed")
        counts = None
    else:
        raise ValueError(task["time_pairing"])
    generation = debug["generation_mask"].bool()
    target_reset, source_reset = (
        debug["target_reset_mask"].bool(),
        debug["source_reset_mask"].bool(),
    )
    if bool((target_reset & ~generation).any().item()) or bool(
        (source_reset & ~generation).any().item()
    ):
        raise ValueError("coupled Markov reset escaped generated suffix")
    if not torch.equal(
        debug["noisy"][~source_reset], debug["target_noisy"][~source_reset]
    ):
        raise ValueError(
            "coupled Markov source failed to retain target outside source resets"
        )
    if bool(
        (
            debug["target_corruption_probability"]
            > debug["corruption_probability"] + 2e-6
        )
        .any()
        .item()
    ):
        raise ValueError("coupled Markov alpha ordering differs")
    return {
        "source_min": float(source.min()),
        "source_max": float(source.max()),
        "target_min": float(target.min()),
        "target_max": float(target.max()),
        "balanced_horizon_counts": counts if task["time_pairing"] == "P1" else None,
        "coupled_markov_sampling": "passed",
    }


def bidirectional_contract(model, device: torch.device) -> dict:
    transition = model.transition
    torch.manual_seed(4001)
    source = torch.randn(1, 4, 512, device=device, requires_grad=True)
    action = torch.randn(1, 4, 512, device=device, requires_grad=True)
    source_condition = torch.randn(1, 128, device=device)
    target_condition = torch.randn(1, 128, device=device)
    mask = torch.tensor([[True, True, True, False]], device=device)
    output = transition(source, action, source_condition, target_condition, mask)
    perturbed_bidirectional = action.detach().clone()
    perturbed_bidirectional[:, 1].add_(0.75)
    changed = transition(
        source.detach(),
        perturbed_bidirectional,
        source_condition,
        target_condition,
        mask,
    )
    cross_position = float((changed[:, 0] - output.detach()[:, 0]).abs().max().item())
    perturbed_masked = action.detach().clone()
    perturbed_masked[:, 3].add_(100.0)
    masked = transition(
        source.detach(), perturbed_masked, source_condition, target_condition, mask
    )
    key_mask_error = float((masked[:, :3] - output.detach()[:, :3]).abs().max().item())
    gradient = torch.autograd.grad(output[:, 0].sum(), action, retain_graph=False)[0]
    cross_gradient = float(gradient[:, 1].abs().sum().item())
    if cross_position <= 1e-7 or cross_gradient <= 1e-7 or key_mask_error > 2e-5:
        raise ValueError(
            f"bidirectional/key-mask contract failed: {cross_position}/{cross_gradient}/{key_mask_error}"
        )
    return {
        "bidirectional_perturbation": cross_position,
        "bidirectional_cross_gradient": cross_gradient,
        "masked_key_invariance_error": key_mask_error,
    }


def objective_contract(
    module, model, device: torch.device, task: dict[str, str]
) -> tuple[dict, torch.Tensor]:
    torch.manual_seed(12345)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(12345)
    model.train()
    model.zero_grad(set_to_none=True)
    batch = 8
    prompt = torch.tensor([[7, 8]] * batch, dtype=torch.long, device=device)
    prompt_mask = torch.ones_like(prompt, dtype=torch.bool)
    labels = torch.tensor([[9, 10]] * batch, dtype=torch.long, device=device)
    valid = torch.ones_like(labels, dtype=torch.bool)
    _, deferred = model(prompt, attention_mask=prompt_mask)
    loss, debug = deferred.compute(labels, valid)
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("objective is non-finite")
    reconstructed = debug["diffusion_loss"] + debug["weighted_auxiliary_loss"]
    identity_error = float((debug["total_loss"] - reconstructed).detach().abs().item())
    if (
        identity_error > 1e-6
        or float((loss - debug["total_loss"]).detach().abs().item()) > 1e-6
    ):
        raise ValueError(f"objective reconstruction differs: {identity_error}")
    multiplier = float(debug["effective_auxiliary_multiplier"])
    if abs(multiplier - 1 / 250) > 1e-12:
        raise ValueError("first-call linear ramp changed")
    expected_latent = (
        0.1
        if task["variant"] == "nextlat-full" and task["formulation_id"] != "A0"
        else 0.0
    ) * multiplier
    expected_decoder = (
        float(task["decoder_weight"]) if task["variant"] == "nextlat-full" else 0.0
    ) * multiplier
    if (
        abs(float(debug["effective_latent_weight"]) - expected_latent) > 1e-9
        or abs(float(debug["effective_kl_weight"]) - expected_decoder) > 1e-9
    ):
        raise ValueError("effective treatment coefficients differ")
    auxiliary = debug["latent_loss"] + debug["decoder_kl_loss"]
    source_gradient = torch.autograd.grad(
        auxiliary, debug["source_latent"], retain_graph=True, allow_unused=True
    )[0]
    action_gradient = torch.autograd.grad(
        auxiliary,
        debug["target_token_embeddings"],
        retain_graph=True,
        allow_unused=True,
    )[0]
    if (
        source_gradient is None
        or action_gradient is None
        or not bool(source_gradient.abs().sum().gt(0).item())
        or not bool(action_gradient.abs().sum().gt(0).item())
    ):
        raise ValueError("fixed M0 source/action routes are inactive")
    teacher_keys = (
        ("teacher_logits", "target_latent")
        if task["formulation_id"] == "A0"
        else ("teacher_logits", "target_latent", "target_condition")
    )
    teacher_detached = not any(debug[key].requires_grad for key in teacher_keys)
    decoder_parameters = tuple(
        model.backbone.output_layer.adaLN_modulation.parameters()
    ) + tuple(model.backbone.output_layer.linear.parameters())
    decoder_gradients = torch.autograd.grad(
        debug["decoder_kl_loss"],
        decoder_parameters,
        retain_graph=True,
        allow_unused=True,
    )
    decoder_detached = all(gradient is None for gradient in decoder_gradients)
    if not teacher_detached or not decoder_detached:
        raise ValueError("teacher or decoder detach contract changed")
    aux_parameters = tuple(model.transition.parameters())
    aux_gradients = torch.autograd.grad(
        auxiliary, aux_parameters, retain_graph=True, allow_unused=True
    )
    if any(
        g is None or not bool(torch.isfinite(g).all().item()) for g in aux_gradients
    ) or not any(bool(g.abs().sum().gt(0).item()) for g in aux_gradients):
        raise ValueError("transition head lacks finite active auxiliary gradients")
    analytical = None
    timing = None
    if task["formulation_id"] != "A0":
        analytical = independent_auxiliary_identities(module, debug, task)
        timing = time_contract(module, model, debug, task)
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    if any(
        gradient is None or not bool(torch.isfinite(gradient).all().item())
        for gradient in gradients
    ):
        missing = [
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is None
        ]
        raise ValueError(f"objective backward lacks finite gradients: {missing[:5]}")
    return {
        "objective_identity_error": identity_error,
        "first_call_multiplier": multiplier,
        "effective_latent_weight": float(debug["effective_latent_weight"]),
        "effective_decoder_weight": float(debug["effective_kl_weight"]),
        "source_latent_route_active": True,
        "target_action_route_active": True,
        "teacher_detached": teacher_detached,
        "decoder_parameters_detached": decoder_detached,
        "analytical_auxiliary": analytical,
        "time_and_coupling": timing,
    }, loss


def validate_one(source: Path, task: dict[str, str], device_name: str) -> dict:
    started = time.monotonic()
    if device_name == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("CUDA preflight requires exactly one visible GPU")
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
    elif device_name == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(device_name)
    lint_submission_source(source)
    module = load_module(
        source, f"formulation_{task['formulation_id']}_{task['variant']}_{os.getpid()}"
    )
    if (
        module.OPTIMIZER_VARIANT != "A1_fused_adamw"
        or module.OBJECTIVE_ROUTING_METHOD != "M0"
        or module.LEARNING_RATE != 0.0006
    ):
        raise ValueError("fixed optimizer/routing identity differs")
    head = task["transition_head"]
    if task["formulation_id"] != "A0":
        expected_constants = {
            "FORMULATION_ID": task["formulation_id"],
            "TRANSITION_HEAD": head,
            "LATENT_TARGET_LOSS": task["latent_loss"],
            "AUXILIARY_MASK": task["auxiliary_mask"],
            "TIME_PAIRING": task["time_pairing"],
            "DISTILLATION_TEMPERATURE": float(task["temperature"]),
        }
        if any(
            getattr(module, key, None) != value
            for key, value in expected_constants.items()
        ):
            raise ValueError(f"formulation constants differ: {expected_constants}")
    expected_latent = (
        0.1
        if task["variant"] == "nextlat-full" and task["formulation_id"] != "A0"
        else 0.0
    )
    expected_decoder = (
        float(task["decoder_weight"]) if task["variant"] == "nextlat-full" else 0.0
    )
    if (
        module.LATENT_LOSS_WEIGHT != expected_latent
        or module.DECODER_KL_WEIGHT != expected_decoder
    ):
        raise ValueError("full/zero treatment constants differ")
    model = module.build_model(ModelSpec(17, 4, 500_000_000)).to(device)
    contract = HEAD_CONTRACTS[head]
    named = list(model.named_parameters())
    if (
        len(named) != contract["parameter_tensors"]
        or sum(parameter.numel() for _, parameter in named)
        != contract["parameter_elements"]
        or sum(tensor.numel() for tensor in model.state_dict().values())
        != contract["model_state_elements"]
    ):
        raise ValueError("model parameter/state contract differs")
    bidirectional = bidirectional_contract(model, device) if head == "H2" else None
    objective, _ = objective_contract(module, model, device, task)
    bundle = module.build_optimizer(model, OptimizerSpec(60.0, device_name))
    groups = bundle.optimizer.param_groups
    flattened = [parameter for group in groups for parameter in group["params"]]
    if (
        len(groups) != 1
        or len(flattened) != len(named)
        or len({id(parameter) for parameter in flattened}) != len(named)
        or {id(parameter) for parameter in flattened}
        != {id(parameter) for _, parameter in named}
    ):
        raise ValueError(
            "optimizer does not include every model parameter exactly once"
        )
    options = {
        "capturable": bool(groups[0]["capturable"]),
        "fused": bool(groups[0]["fused"]),
    }
    if options != {"capturable": device.type == "cuda", "fused": device.type == "cuda"}:
        raise ValueError("fused AdamW device wiring differs")
    if (
        validate_optimizer(bundle, model, device) != 0
        or state_contract(bundle.optimizer, device)["tensor_elements"] != 0
    ):
        raise ValueError("optimizer created eager state")
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not bool(torch.isfinite(gradient_norm).item()):
        raise ValueError("gradient clipping returned non-finite norm")
    bundle.optimizer.step()
    bundle.scheduler.step()
    official_state = validate_optimizer(bundle, model, device)
    recursive = state_contract(bundle.optimizer, device)
    expected_state = 2 * contract["parameter_elements"] + contract["parameter_tensors"]
    if (
        official_state != expected_state
        or recursive["tensor_elements"] != expected_state
    ):
        raise ValueError(
            f"post-step optimizer state differs: {official_state}/{recursive['tensor_elements']}/{expected_state}"
        )
    before_model = copy.deepcopy(model.state_dict())
    before_optimizer = copy.deepcopy(bundle.optimizer.state_dict())
    before_scheduler = copy.deepcopy(bundle.scheduler.state_dict())
    buffer = io.BytesIO()
    torch.save(
        {
            "model": before_model,
            "optimizer": before_optimizer,
            "scheduler": before_scheduler,
        },
        buffer,
    )
    buffer.seek(0)
    restored = torch.load(buffer, map_location=device, weights_only=False)
    model.load_state_dict(restored["model"])
    bundle.optimizer.load_state_dict(restored["optimizer"])
    bundle.scheduler.load_state_dict(restored["scheduler"])
    structures_equal(before_model, model.state_dict())
    structures_equal(before_optimizer, bundle.optimizer.state_dict())
    structures_equal(before_scheduler, bundle.scheduler.state_dict())
    state_contract(bundle.optimizer, device)
    return {
        "schema_version": 1,
        "status": "passed",
        "source": str(source),
        "source_sha256": sha256(source),
        "formulation_id": task["formulation_id"],
        "variant": task["variant"],
        "device": device_name,
        **contract,
        "optimizer_options": options,
        "optimizer_parameter_inclusion": "exactly-once",
        "initial_optimizer_state_elements": 0,
        "post_step_optimizer_state_elements": official_state,
        "recursive_optimizer_state": recursive,
        "objective_backward_clip_step_scheduler": "passed",
        "checkpoint_round_trip": "passed",
        "objective_and_routes": objective,
        "bidirectional_contract": bidirectional,
        "elapsed_seconds": time.monotonic() - started,
    }


def task_argument(args) -> dict[str, str]:
    return {
        "formulation_id": args.formulation_id,
        "variant": args.variant,
        "transition_head": args.transition_head,
        "latent_loss": args.latent_loss,
        "auxiliary_mask": args.auxiliary_mask,
        "time_pairing": args.time_pairing,
        "temperature": args.temperature,
        "decoder_weight": args.decoder_weight,
    }


def check_source(args) -> None:
    result = validate_one(Path(args.source).resolve(), task_argument(args), args.device)
    atomic_json(Path(args.output).resolve(), result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


def source_command(
    script: Path,
    root: Path,
    relative: str,
    task: dict[str, str],
    device: str,
    output: Path,
) -> list[str]:
    return [
        sys.executable,
        str(script),
        "check-source",
        "--source",
        str(root / relative),
        "--formulation-id",
        task["formulation_id"],
        "--variant",
        task["variant"],
        "--transition-head",
        task["transition_head"],
        "--latent-loss",
        task["latent_loss"],
        "--auxiliary-mask",
        task["auxiliary_mask"],
        "--time-pairing",
        task["time_pairing"],
        "--temperature",
        task["temperature"],
        "--decoder-weight",
        task["decoder_weight"],
        "--device",
        device,
        "--output",
        str(output),
    ]


def check_run_root(args) -> None:
    root = Path(args.run_root).resolve()
    with (root / "configs/stage2a-tasks.tsv").open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    expected = Counter(
        {
            (formulation_id, seed, variant): 1
            for formulation_id in IDS
            for seed in SEEDS
            for variant in VARIANTS
        }
    )
    if (
        len(tasks) != 24
        or len({task["run_id"] for task in tasks}) != 24
        or len({task["source"] for task in tasks}) != 12
        or Counter(
            (task["formulation_id"], int(task["seed"]), task["variant"])
            for task in tasks
        )
        != expected
    ):
        raise ValueError("expected exact 24 tasks / 12 standalone sources / 12 pairs")
    unique = {}
    for task in tasks:
        unique.setdefault((task["formulation_id"], task["variant"]), task)
    if len(unique) != 12:
        raise ValueError("exact paired standalone-source coverage changed")
    output_path = Path(args.output).resolve()
    output_root = output_path.parent / f".{output_path.name}.sources"
    output_root.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    for index, task in enumerate(unique.values()):
        output = (
            output_root / f"{index:02d}-{task['formulation_id']}-{task['variant']}.json"
        )
        command = source_command(
            Path(__file__).resolve(), root, task["source"], task, args.device, output
        )
        process = subprocess.run(command, text=True, capture_output=True, check=False)
        if process.returncode:
            failures.append(
                {
                    "source": task["source"],
                    "returncode": process.returncode,
                    "stdout": process.stdout[-2000:],
                    "stderr": process.stderr[-5000:],
                }
            )
        else:
            results.append(json.loads(output.read_text()))
    payload = {
        "schema_version": 1,
        "status": "passed" if not failures else "failed",
        "launch_eligible": not failures,
        "device": args.device,
        "execution_order": "sequential",
        "required_formulation_count": 6,
        "required_source_count": 12,
        "passed_source_count": len(results),
        "failed_source_count": len(failures),
        "results": results,
        "failures": failures,
    }
    atomic_json(output_path, payload)
    print(json.dumps(payload, sort_keys=True, allow_nan=False))
    if failures:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    one = sub.add_parser("check-source")
    one.add_argument("--source", required=True)
    one.add_argument("--formulation-id", choices=IDS, required=True)
    one.add_argument("--variant", choices=VARIANTS, required=True)
    one.add_argument("--transition-head", choices=tuple(HEAD_CONTRACTS), required=True)
    one.add_argument("--latent-loss", required=True)
    one.add_argument("--auxiliary-mask", required=True)
    one.add_argument("--time-pairing", required=True)
    one.add_argument("--temperature", required=True)
    one.add_argument("--decoder-weight", required=True)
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
