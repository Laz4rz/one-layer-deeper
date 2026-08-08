#!/usr/bin/env python3
"""Materialize the prespecified 28-run A1 objective-routing campaign."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

BASE_SHA256 = "884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f"
PARTITION_SHA256 = "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7"
METHOD_IDS = tuple(f"M{i}" for i in range(7))
SEEDS = (809, 811)
VARIANTS = ("nextlat-full", "nextlat-zero")
TASK_FIELDS = (
    "run_id",
    "method_id",
    "method_slug",
    "method_eligible",
    "seed",
    "variant",
    "pair_id",
    "kl_weight",
    "learning_rate",
    "beta1",
    "beta2",
    "weight_decay",
    "source",
    "manifest",
    "grid_order",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, payload: Any) -> None:
    atomic_text(
        path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"expected one source fragment, found {count}: {old[:100]!r}")
    return text.replace(old, new)


def method_contracts() -> dict[str, dict[str, Any]]:
    return {
        "M0": {
            "slug": "baseline",
            "eligible": True,
            "source_scale": 1.0,
            "target_scale": 1.0,
            "weighting": "fixed",
        },
        "M1": {
            "slug": "shared-scale-01",
            "eligible": True,
            "source_scale": 0.1,
            "target_scale": 0.1,
            "weighting": "fixed",
        },
        "M2": {
            "slug": "target-detach",
            "eligible": True,
            "source_scale": 1.0,
            "target_scale": 0.0,
            "weighting": "fixed",
        },
        "M3": {
            "slug": "head-only",
            "eligible": False,
            "source_scale": 0.0,
            "target_scale": 0.0,
            "weighting": "fixed",
        },
        "M4": {
            "slug": "priority-pcgrad",
            "eligible": True,
            "source_scale": 1.0,
            "target_scale": 0.0,
            "weighting": "priority_pcgrad",
        },
        "M5": {
            "slug": "clipped-ratio",
            "eligible": True,
            "source_scale": 1.0,
            "target_scale": 0.0,
            "weighting": "clipped_ratio",
        },
        "M6": {
            "slug": "learned-uncertainty",
            "eligible": True,
            "source_scale": 1.0,
            "target_scale": 0.0,
            "weighting": "learned_uncertainty",
        },
    }


def routing_expression(scale: float, variable: str) -> str:
    if scale == 0.0:
        return f"{variable}.detach()"
    if scale == 1.0:
        return variable
    return f"{variable}.detach() + {scale!r} * ({variable} - {variable}.detach())"


def objective_weighting(method_id: str) -> str:
    fixed = """    effective_kl_weight = effective_auxiliary_multiplier * DECODER_KL_WEIGHT
    weighted_auxiliary_loss = effective_kl_weight * decoder_kl_loss
    loss = diffusion_loss + weighted_auxiliary_loss"""
    if method_id in {"M0", "M1", "M2", "M3"}:
        return fixed
    if method_id == "M4":
        return """    effective_kl_weight = effective_auxiliary_multiplier * DECODER_KL_WEIGHT
    main_gradient = torch.autograd.grad(
        diffusion_loss, source_latent, retain_graph=True, create_graph=False
    )[0].detach().float()
    auxiliary_gradient = torch.autograd.grad(
        decoder_kl_loss, source_latent, retain_graph=True, create_graph=False
    )[0].detach().float()
    pcgrad_dot_before = (main_gradient * auxiliary_gradient).sum()
    main_gradient_norm_sq = main_gradient.square().sum().clamp_min(1e-20)
    projection_coefficient = torch.minimum(
        pcgrad_dot_before / main_gradient_norm_sq,
        torch.zeros_like(pcgrad_dot_before),
    )
    projected_auxiliary_gradient = (
        auxiliary_gradient - projection_coefficient * main_gradient
    )
    pcgrad_dot_after = (main_gradient * projected_auxiliary_gradient).sum()
    gradient_correction = (
        source_latent.float()
        * (projected_auxiliary_gradient - auxiliary_gradient).detach()
    ).sum()
    pcgrad_surrogate = gradient_correction - gradient_correction.detach()
    weighted_auxiliary_loss = effective_kl_weight * (
        decoder_kl_loss + pcgrad_surrogate
    )
    loss = diffusion_loss + weighted_auxiliary_loss"""
    if method_id == "M5":
        return """    detached_loss_ratio = (
        diffusion_loss.detach().float()
        / decoder_kl_loss.detach().float().clamp_min(1e-8)
    ).clamp(0.25, 4.0)
    effective_kl_weight = (
        effective_auxiliary_multiplier * DECODER_KL_WEIGHT * detached_loss_ratio
    )
    weighted_auxiliary_loss = effective_kl_weight * decoder_kl_loss
    loss = diffusion_loss + weighted_auxiliary_loss"""
    if method_id == "M6":
        return """    uncertainty_log_scale = model.uncertainty_log_scale
    uncertainty_precision = torch.exp(-uncertainty_log_scale)
    effective_kl_weight = (
        effective_auxiliary_multiplier * DECODER_KL_WEIGHT * uncertainty_precision
    )
    uncertainty_regularizer = (
        effective_auxiliary_multiplier
        * DECODER_KL_WEIGHT
        * uncertainty_log_scale
    )
    weighted_auxiliary_loss = (
        effective_kl_weight * decoder_kl_loss + uncertainty_regularizer
    )
    loss = diffusion_loss + weighted_auxiliary_loss"""
    raise ValueError(method_id)


def transform_source(base: str, method_id: str, variant: str) -> str:
    contracts = method_contracts()
    contract = contracts[method_id]
    if variant not in VARIANTS:
        raise ValueError(variant)
    weight = 0.1 if variant == "nextlat-full" else 0.0
    text = base
    for old, new in (
        ("LEARNING_RATE = 0.0003", "LEARNING_RATE = 0.0006"),
        ("DECODER_KL_WEIGHT = 0.1", f"DECODER_KL_WEIGHT = {weight!r}"),
        ('OPTIMIZER_VARIANT = "adamw"', 'OPTIMIZER_VARIANT = "A1_fused_adamw"'),
        ('LR_SCHEDULE = "cosine"', 'LR_SCHEDULE = "constant"'),
        ("SCHEDULER_TOTAL_STEPS = 555", "SCHEDULER_TOTAL_STEPS = 1000000"),
        (
            "AUXILIARY_GRADIENT_SCALE = 1.0",
            f"AUXILIARY_GRADIENT_SCALE = {contract['source_scale']!r}",
        ),
        (
            "OBJECTIVE_CALLS = 0",
            f'OBJECTIVE_ROUTING_METHOD = "{method_id}"\nTARGET_ACTION_GRADIENT_SCALE = {contract["target_scale"]!r}\nOBJECTIVE_CALLS = 0',
        ),
    ):
        text = replace_once(text, old, new)

    if method_id == "M6":
        text = replace_once(
            text,
            "        self.transition = NextLatTransition()",
            "        self.transition = NextLatTransition()\n        self.uncertainty_log_scale = nn.Parameter(torch.zeros(()))",
        )

    old_routing = """    target_token_embeddings = model.backbone.vocab_embed(coupled.target)
    source_latent_aux = source_latent.detach() + AUXILIARY_GRADIENT_SCALE * (
        source_latent - source_latent.detach()
    )
    target_token_embeddings_aux = (
        target_token_embeddings.detach()
        + AUXILIARY_GRADIENT_SCALE
        * (target_token_embeddings - target_token_embeddings.detach())
    )
    predicted_target_latent = model.transition(
        source_latent_aux, target_token_embeddings_aux, target_condition
    )"""
    source_expr = routing_expression(float(contract["source_scale"]), "source_latent")
    target_expr = routing_expression(
        float(contract["target_scale"]), "target_token_embeddings"
    )
    new_routing = f"""    target_token_embeddings = model.backbone.vocab_embed(coupled.target)
    source_latent_aux = {source_expr}
    target_token_embeddings_aux = {target_expr}
    predicted_target_latent = model.transition(
        source_latent_aux, target_token_embeddings_aux, target_condition
    )"""
    text = replace_once(text, old_routing, new_routing)

    old_loss = """    effective_latent_weight = (
        effective_auxiliary_multiplier * LATENT_LOSS_WEIGHT
    )
    effective_kl_weight = effective_auxiliary_multiplier * DECODER_KL_WEIGHT
    loss = (
        diffusion_loss
        + effective_latent_weight * latent_loss
        + effective_kl_weight * decoder_kl_loss
    )"""
    new_loss = """    effective_latent_weight = (
        effective_auxiliary_multiplier * LATENT_LOSS_WEIGHT
    )
""" + objective_weighting(method_id)
    text = replace_once(text, old_loss, new_loss)

    debug_extra = """        "effective_kl_weight": effective_kl_weight,
        "weighted_auxiliary_loss": weighted_auxiliary_loss,
        "objective_routing_method": OBJECTIVE_ROUTING_METHOD,
        "target_action_gradient_scale": TARGET_ACTION_GRADIENT_SCALE,"""
    text = replace_once(
        text, '        "effective_kl_weight": effective_kl_weight,', debug_extra
    )
    text = replace_once(
        text,
        '        "source_latent": source_latent,',
        '        "source_latent": source_latent,\n        "source_latent_aux": source_latent_aux,\n        "target_token_embeddings": target_token_embeddings,\n        "target_token_embeddings_aux": target_token_embeddings_aux,',
    )
    if method_id == "M4":
        text = replace_once(
            text,
            '        "target_action_gradient_scale": TARGET_ACTION_GRADIENT_SCALE,',
            '        "target_action_gradient_scale": TARGET_ACTION_GRADIENT_SCALE,\n        "pcgrad_dot_before": pcgrad_dot_before.detach(),\n        "pcgrad_dot_after": pcgrad_dot_after.detach(),',
        )
    if method_id == "M5":
        text = replace_once(
            text,
            '        "target_action_gradient_scale": TARGET_ACTION_GRADIENT_SCALE,',
            '        "target_action_gradient_scale": TARGET_ACTION_GRADIENT_SCALE,\n        "detached_loss_ratio": detached_loss_ratio.detach(),',
        )
    if method_id == "M6":
        text = replace_once(
            text,
            '        "target_action_gradient_scale": TARGET_ACTION_GRADIENT_SCALE,',
            '        "target_action_gradient_scale": TARGET_ACTION_GRADIENT_SCALE,\n        "uncertainty_log_scale": uncertainty_log_scale.detach(),\n        "uncertainty_regularizer": uncertainty_regularizer.detach(),',
        )

    start = text.index("def build_optimizer(model, spec: OptimizerSpec):")
    end = text.index("\n\nSUBMISSION = Submission(", start)
    optimizer = """def build_optimizer(model, spec: OptimizerSpec):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=LEARNING_RATE,
        betas=BETAS,
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
        capturable=spec.device_type == "cuda",
        fused=spec.device_type == "cuda",
    )
    return OptimizerBundle(
        optimizer=optimizer,
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor),
    )"""
    text = text[:start] + optimizer + text[end:]
    required = (
        "LATENT_LOSS_WEIGHT = 0.0",
        "DECODER_KL_WEIGHT",
        'AUXILIARY_SCHEDULE = "linear_1_250"',
        "return min(max(call / 250, 0.0), 1.0)",
        'LR_SCHEDULE = "constant"',
        'OPTIMIZER_VARIANT = "A1_fused_adamw"',
        f'OBJECTIVE_ROUTING_METHOD = "{method_id}"',
        "weighted_auxiliary_loss",
    )
    if any(fragment not in text for fragment in required):
        raise ValueError(f"{method_id}: generated contract missing")
    ast.parse(text)
    if len(text.encode()) > 256 * 1024:
        raise ValueError("submission exceeds 256 KiB")
    return text


def validate_pair(full: str, zero: str, method_id: str) -> None:
    differences = [
        (left, right)
        for left, right in zip(zero.splitlines(), full.splitlines(), strict=True)
        if left != right
    ]
    if differences != [("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 0.1")]:
        raise ValueError(
            f"{method_id}: matched sources differ beyond treatment switch: {differences}"
        )


def materialize_partition(
    root: Path, source_root: Path, spec: dict, attestation: Path
) -> dict:
    if sha256(attestation) != PARTITION_SHA256:
        raise ValueError("frozen partition attestation changed")
    expected = spec["frozen_development_partition"]["source_files_sha256"]
    observed = sorted(path.name for path in source_root.iterdir() if path.is_file())
    if observed != ["dataset_config.json", "test.jsonl", "train.jsonl"]:
        raise ValueError(f"development source files differ: {observed}")
    destination = root / "data/development-id"
    destination.mkdir(parents=True, exist_ok=True)
    for name, digest in expected.items():
        if sha256(source_root / name) != digest:
            raise ValueError(f"frozen development file changed: {name}")
        shutil.copyfile(source_root / name, destination / name)
    if sum(1 for _ in (destination / "train.jsonl").open()) != 600:
        raise ValueError("train count differs")
    if sum(1 for _ in (destination / "test.jsonl").open()) != 100:
        raise ValueError("development count differs")
    return {
        "schema_version": 1,
        "status": "frozen-reused",
        "outcomes_consulted_for_partition": False,
        "predecessor_partition_attestation_sha256": sha256(attestation),
        "runtime_data_root": str(destination),
        "runtime_data_root_files": observed,
        "train_examples": 600,
        "development_examples": 100,
        "confirmation_files_present": 0,
        "ood_files_present": 0,
        "loaded_splits": ["train", "development_id"],
        "evaluated_splits": ["development_id"],
        "confirmation_access": "prohibited-not-materialized",
        "ood_access": "prohibited-not-materialized",
        "runtime_file_sha256": {name: sha256(destination / name) for name in observed},
    }


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, TASK_FIELDS, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def initialize(args) -> dict:
    root = Path(args.run_root).resolve()
    spec_path = Path(args.spec).resolve()
    base_path = Path(args.base_source).resolve()
    manifest_path = Path(args.base_manifest).resolve()
    frozen_root = Path(args.frozen_development_root).resolve()
    attestation = Path(args.frozen_partition_attestation).resolve()
    spec = json.loads(spec_path.read_text())
    if (
        sha256(base_path) != BASE_SHA256
        or spec.get("base_source_sha256") != BASE_SHA256
    ):
        raise ValueError("fixed base source changed")
    methods = spec.get("methods", [])
    contracts = method_contracts()
    if tuple(item["id"] for item in methods) != METHOD_IDS:
        raise ValueError("method IDs/order changed")
    for item in methods:
        expected = contracts[item["id"]]
        if (
            item["slug"] != expected["slug"]
            or bool(item["eligible"]) != expected["eligible"]
        ):
            raise ValueError(f"method contract differs: {item['id']}")
    if tuple(spec.get("seeds", [])) != SEEDS or spec.get("expected") != {
        "method_count": 7,
        "standalone_source_count": 14,
        "pair_count": 14,
        "task_count": 28,
        "gpu_count": 8,
        "maximum_concurrent_tasks": 8,
    }:
        raise ValueError("bounded graph contract changed")
    partition = materialize_partition(root, frozen_root, spec, attestation)
    atomic_json(root / "configs/development-partition-attestation.json", partition)
    base = base_path.read_text()
    source_paths: dict[tuple[str, str], str] = {}
    source_hashes = {}
    for item in methods:
        method_id, slug = item["id"], item["slug"]
        generated = {
            variant: transform_source(base, method_id, variant) for variant in VARIANTS
        }
        validate_pair(generated["nextlat-full"], generated["nextlat-zero"], method_id)
        source_hashes[method_id] = {}
        for variant in VARIANTS:
            short = "full" if variant == "nextlat-full" else "zero"
            relative = (
                f"submissions/objective-routing/{method_id.lower()}-{slug}-{short}.py"
            )
            atomic_text(root / relative, generated[variant])
            source_paths[(method_id, variant)] = relative
            source_hashes[method_id][variant] = sha256(root / relative)
    base_manifest = json.loads(manifest_path.read_text())
    if (
        base_manifest["runtime"]["device"] != "cuda:0"
        or float(base_manifest["runtime"]["total_training_time_seconds"]) != 60.0
    ):
        raise ValueError("official manifest runtime changed")
    for seed in SEEDS:
        manifest = json.loads(json.dumps(base_manifest))
        manifest["name"] = f"nextlat-objective-routing-development-seed{seed}"
        manifest["data"]["data_root"] = partition["runtime_data_root"]
        manifest["runtime"]["seeds"] = [seed]
        atomic_json(
            root / f"manifests/h100_easy_e1-development-seed{seed}.json", manifest
        )
    rows = []
    order = 0
    for seed_index, seed in enumerate(SEEDS):
        wave = methods if seed_index == 0 else list(reversed(methods))
        for method_index, item in enumerate(wave):
            variants = (
                VARIANTS
                if (seed_index + method_index) % 2 == 0
                else tuple(reversed(VARIANTS))
            )
            for variant in variants:
                short = "full" if variant == "nextlat-full" else "zero"
                rows.append(
                    {
                        "run_id": f"or1-{item['id'].lower()}-{short}-seed{seed}",
                        "method_id": item["id"],
                        "method_slug": item["slug"],
                        "method_eligible": str(bool(item["eligible"])).lower(),
                        "seed": str(seed),
                        "variant": variant,
                        "pair_id": f"{item['id'].lower()}-seed{seed}",
                        "kl_weight": "0.1",
                        "learning_rate": "0.0006",
                        "beta1": "0.9",
                        "beta2": "0.98",
                        "weight_decay": "0.03",
                        "source": source_paths[(item["id"], variant)],
                        "manifest": f"manifests/h100_easy_e1-development-seed{seed}.json",
                        "grid_order": str(order),
                    }
                )
                order += 1
    expected = Counter(
        {
            (method_id, seed, variant): 1
            for method_id in METHOD_IDS
            for seed in SEEDS
            for variant in VARIANTS
        }
    )
    if (
        len(rows) != 28
        or Counter((r["method_id"], int(r["seed"]), r["variant"]) for r in rows)
        != expected
    ):
        raise ValueError("exact 28-task coverage changed")
    tasks = root / "configs/objective-routing-tasks.tsv"
    write_tsv(tasks, rows)
    atomic_text(root / "configs/prespecification.json", spec_path.read_text())
    graph = {
        "schema_version": 1,
        "campaign_id": spec["campaign_id"],
        "status": "prepared-not-launched",
        "optimizer": spec["optimizer"],
        "method_ids": list(METHOD_IDS),
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "method_count": 7,
        "task_count": 28,
        "pair_count": 14,
        "standalone_source_count": 14,
        "gpu_count": 8,
        "maximum_concurrent_tasks": 8,
        "source_sha256": source_hashes,
        "task_file_sha256": sha256(tasks),
        "base_source_sha256": sha256(base_path),
        "development_partition_attestation_sha256": sha256(
            root / "configs/development-partition-attestation.json"
        ),
        "gates": spec["gates"],
        "selection": spec["selection"],
        "confirmation_files_materialized": 0,
        "ood_files_materialized": 0,
        "automatic_confirmation": False,
        "automatic_ood": False,
        "hosted_submission": False,
    }
    atomic_json(root / "configs/objective-routing-graph.json", graph)
    print(json.dumps(graph, sort_keys=True, allow_nan=False))
    return graph


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--base-source", required=True)
    parser.add_argument("--base-manifest", required=True)
    parser.add_argument("--frozen-development-root", required=True)
    parser.add_argument("--frozen-partition-attestation", required=True)
    initialize(parser.parse_args())


if __name__ == "__main__":
    main()
