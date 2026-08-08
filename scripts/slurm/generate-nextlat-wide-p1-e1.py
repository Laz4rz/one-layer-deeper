#!/usr/bin/env python3
"""Generate and validate the prespecified wide-p1 NextLat campaign graph."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_BASE_SHA256 = (
    "feef559a7d661a0cf32a91a9bf378ce45534c3a8391c8b2c25b36f4b3606e066"
)
TASK_FIELDS = (
    "run_id",
    "stage",
    "role",
    "panel",
    "level_id",
    "pair_id",
    "seed",
    "variant",
    "size_id",
    "num_blocks",
    "d_model",
    "num_heads",
    "batch_size",
    "learning_rate",
    "beta2",
    "optimizer_variant",
    "schedule",
    "horizon_key",
    "remedy_id",
    "gradient_scale",
    "latent_weight",
    "kl_weight",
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
    temporary.write_text(text)
    temporary.replace(path)


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"expected one source fragment, found {count}: {old!r}")
    return source.replace(old, new)


@dataclass(frozen=True)
class SourceConfig:
    size_id: str
    num_blocks: int
    d_model: int
    num_heads: int
    batch_size: int
    learning_rate: float
    beta2: float
    optimizer_variant: str
    schedule: str
    scheduler_horizon: int
    remedy_id: str
    gradient_scale: float
    latent_weight: float
    kl_weight: float


def format_float(value: float) -> str:
    return repr(float(value))


def transform_source(base: str, config: SourceConfig) -> str:
    """Produce a standalone source; paired variants change only two weights."""
    source = base
    replacements = (
        ("D_MODEL = 256", f"D_MODEL = {config.d_model}"),
        ("NUM_BLOCKS = 4", f"NUM_BLOCKS = {config.num_blocks}"),
        ("NUM_HEADS = 4", f"NUM_HEADS = {config.num_heads}"),
        (
            "LEARNING_RATE = 3e-4",
            f"LEARNING_RATE = {format_float(config.learning_rate)}",
        ),
        ("BETAS = (0.9, 0.98)", f"BETAS = (0.9, {format_float(config.beta2)})"),
        ("TRAIN_BATCH_SIZE = 256", f"TRAIN_BATCH_SIZE = {config.batch_size}"),
        (
            "LATENT_LOSS_WEIGHT = 1.0",
            f"LATENT_LOSS_WEIGHT = {format_float(config.latent_weight)}",
        ),
        (
            "DECODER_KL_WEIGHT = 1.0",
            f"DECODER_KL_WEIGHT = {format_float(config.kl_weight)}",
        ),
    )
    for old, new in replacements:
        source = replace_once(source, old, new)

    schedule_name = {
        "legacy_cosine": "cosine",
        "constant": "constant",
        "budget_cosine": "cosine",
        "budget_wsd": "wsd",
    }[config.schedule]
    source = replace_once(
        source, 'LR_SCHEDULE = "cosine"', f'LR_SCHEDULE = "{schedule_name}"'
    )
    source = replace_once(
        source,
        "SCHEDULER_TOTAL_STEPS = MAX_STEPS",
        f"SCHEDULER_TOTAL_STEPS = {config.scheduler_horizon}",
    )
    remedy_schedule = {
        "R0": "immediate",
        "R1": "delayed_100_250",
        "R2": "linear_1_250",
        "R3": "immediate",
        "R4": "immediate",
        "R5": "delayed_100_250",
    }[config.remedy_id]
    source = replace_once(
        source,
        "TRANSITION_PROJ_FACTOR = 0.5",
        "TRANSITION_PROJ_FACTOR = 0.5\n"
        f'AUXILIARY_REMEDY = "{config.remedy_id}"\n'
        f'AUXILIARY_SCHEDULE = "{remedy_schedule}"\n'
        f"AUXILIARY_GRADIENT_SCALE = {format_float(config.gradient_scale)}\n"
        f'OPTIMIZER_VARIANT = "{config.optimizer_variant}"\n'
        "OBJECTIVE_CALLS = 0",
    )
    source = replace_once(
        source,
        "def _compute_training_objective(\n    deferred: DeferredTrainingObjective, labels: Tensor, valid_mask: Tensor\n):\n    model, prompt, prompt_mask = deferred.model, deferred.prompt, deferred.prompt_mask",
        "def auxiliary_multiplier(call: int):\n"
        '    if AUXILIARY_SCHEDULE == "immediate":\n'
        "        return 1.0\n"
        '    if AUXILIARY_SCHEDULE == "delayed_100_250":\n'
        "        return min(max((call - 100) / 150, 0.0), 1.0)\n"
        '    if AUXILIARY_SCHEDULE == "linear_1_250":\n'
        "        return min(max(call / 250, 0.0), 1.0)\n"
        '    raise ValueError(f"unknown AUXILIARY_SCHEDULE={AUXILIARY_SCHEDULE!r}")\n\n\n'
        "def _compute_training_objective(\n"
        "    deferred: DeferredTrainingObjective, labels: Tensor, valid_mask: Tensor\n"
        "):\n"
        "    global OBJECTIVE_CALLS\n"
        "    OBJECTIVE_CALLS += 1\n"
        "    effective_auxiliary_multiplier = auxiliary_multiplier(OBJECTIVE_CALLS)\n"
        "    model, prompt, prompt_mask = deferred.model, deferred.prompt, deferred.prompt_mask",
    )
    source = replace_once(
        source,
        "    target_token_embeddings = model.backbone.vocab_embed(coupled.target)\n"
        "    predicted_target_latent = model.transition(\n"
        "        source_latent, target_token_embeddings, target_condition\n"
        "    )",
        "    target_token_embeddings = model.backbone.vocab_embed(coupled.target)\n"
        "    source_latent_aux = source_latent.detach() + AUXILIARY_GRADIENT_SCALE * (\n"
        "        source_latent - source_latent.detach()\n"
        "    )\n"
        "    target_token_embeddings_aux = (\n"
        "        target_token_embeddings.detach()\n"
        "        + AUXILIARY_GRADIENT_SCALE\n"
        "        * (target_token_embeddings - target_token_embeddings.detach())\n"
        "    )\n"
        "    predicted_target_latent = model.transition(\n"
        "        source_latent_aux, target_token_embeddings_aux, target_condition\n"
        "    )",
    )
    source = replace_once(
        source,
        "    loss = (\n"
        "        diffusion_loss\n"
        "        + LATENT_LOSS_WEIGHT * latent_loss\n"
        "        + DECODER_KL_WEIGHT * decoder_kl_loss\n"
        "    )",
        "    effective_latent_weight = (\n"
        "        effective_auxiliary_multiplier * LATENT_LOSS_WEIGHT\n"
        "    )\n"
        "    effective_kl_weight = effective_auxiliary_multiplier * DECODER_KL_WEIGHT\n"
        "    loss = (\n"
        "        diffusion_loss\n"
        "        + effective_latent_weight * latent_loss\n"
        "        + effective_kl_weight * decoder_kl_loss\n"
        "    )",
    )
    source = replace_once(
        source,
        '        "total_loss": loss,\n        **terms,',
        '        "total_loss": loss,\n'
        '        "objective_call": OBJECTIVE_CALLS,\n'
        '        "effective_auxiliary_multiplier": effective_auxiliary_multiplier,\n'
        '        "effective_latent_weight": effective_latent_weight,\n'
        '        "effective_kl_weight": effective_kl_weight,\n'
        '        "auxiliary_gradient_scale": AUXILIARY_GRADIENT_SCALE,\n'
        "        **terms,",
    )
    source = replace_once(
        source,
        "def build_optimizer(model, spec: OptimizerSpec):\n"
        "    optimizer = torch.optim.AdamW(\n"
        "        model.parameters(),\n"
        "        lr=LEARNING_RATE,\n"
        "        betas=BETAS,\n"
        "        eps=ADAM_EPS,\n"
        "        weight_decay=WEIGHT_DECAY,\n"
        '        capturable=spec.device_type == "cuda",\n'
        "    )",
        "def build_optimizer(model, spec: OptimizerSpec):\n"
        '    if OPTIMIZER_VARIANT == "adamw":\n'
        "        parameter_groups = model.parameters()\n"
        '    elif OPTIMIZER_VARIANT == "adamw_transition_lr3x":\n'
        "        transition_parameters = list(model.transition.parameters())\n"
        "        transition_ids = {id(parameter) for parameter in transition_parameters}\n"
        "        backbone_parameters = [\n"
        "            parameter\n"
        "            for parameter in model.parameters()\n"
        "            if id(parameter) not in transition_ids\n"
        "        ]\n"
        "        parameter_groups = [\n"
        '            {"params": backbone_parameters, "lr": LEARNING_RATE},\n'
        '            {"params": transition_parameters, "lr": 3 * LEARNING_RATE},\n'
        "        ]\n"
        "    else:\n"
        '        raise ValueError(f"unknown OPTIMIZER_VARIANT={OPTIMIZER_VARIANT!r}")\n'
        "    optimizer = torch.optim.AdamW(\n"
        "        parameter_groups,\n"
        "        lr=LEARNING_RATE,\n"
        "        betas=BETAS,\n"
        "        eps=ADAM_EPS,\n"
        "        weight_decay=WEIGHT_DECAY,\n"
        '        capturable=spec.device_type == "cuda",\n'
        "    )",
    )
    ast.parse(source)
    return source


def load_spec(path: Path) -> dict[str, Any]:
    spec = json.loads(path.read_text())
    if spec["base_source_sha256"] != EXPECTED_BASE_SHA256:
        raise ValueError("configuration has unexpected base source hash")
    if spec["maximum_runs"] != {
        "stage0": 16,
        "stage1": 144,
        "stage2": 96,
        "stage3": 8,
        "total": 264,
    }:
        raise ValueError("campaign maximum run counts changed")
    return spec


def maps(spec: dict[str, Any]):
    return (
        {item["id"]: item for item in spec["sizes"]},
        {item["id"]: item for item in spec["weights"]},
        {item["id"]: item for item in spec["systems"]},
        {item["id"]: item for item in spec["remedies"]},
    )


def system_values(size: dict, system: dict) -> tuple[float, int, float, str, str]:
    lr = float(size["anchor_lr"])
    if system["kind"] == "low_lr":
        lr = 1e-4 if size["id"] == "L" else 3e-4
    elif system["kind"] == "high_lr":
        lr = 1e-3 if size["id"] == "L" else 3e-3
    return (
        lr,
        int(system["batch_size"]),
        float(system["beta2"]),
        str(system["optimizer"]),
        str(system["schedule"]),
    )


def row_for(
    *,
    stage: int,
    role: str,
    panel: str,
    level_id: str,
    pair_id: str,
    seed: int,
    variant: str,
    size: dict,
    weight: dict,
    system: dict,
    remedy: dict,
    manifest: str,
    grid_order: int,
    source: str = "",
) -> dict[str, str]:
    lr, batch, beta2, optimizer, schedule = system_values(size, system)
    is_zero = variant == "nextlat-zero"
    return {
        "run_id": f"s{stage}-{pair_id}-{variant}-seed{seed}",
        "stage": str(stage),
        "role": role,
        "panel": panel,
        "level_id": level_id,
        "pair_id": pair_id,
        "seed": str(seed),
        "variant": variant,
        "size_id": str(size["id"]),
        "num_blocks": str(size["num_blocks"]),
        "d_model": str(size["d_model"]),
        "num_heads": str(size["num_heads"]),
        "batch_size": str(batch),
        "learning_rate": format_float(lr),
        "beta2": format_float(beta2),
        "optimizer_variant": optimizer,
        "schedule": schedule,
        "horizon_key": f"{size['id']}-b{batch}",
        "remedy_id": str(remedy["id"]),
        "gradient_scale": format_float(float(remedy["gradient_scale"])),
        "latent_weight": "0.0" if is_zero else format_float(float(weight["latent"])),
        "kl_weight": "0.0" if is_zero else format_float(float(weight["kl"])),
        "source": source,
        "manifest": manifest,
        "grid_order": str(grid_order),
    }


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, TASK_FIELDS, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def source_config(row: dict[str, str], horizon: int) -> SourceConfig:
    return SourceConfig(
        size_id=row["size_id"],
        num_blocks=int(row["num_blocks"]),
        d_model=int(row["d_model"]),
        num_heads=int(row["num_heads"]),
        batch_size=int(row["batch_size"]),
        learning_rate=float(row["learning_rate"]),
        beta2=float(row["beta2"]),
        optimizer_variant=row["optimizer_variant"],
        schedule=row["schedule"],
        scheduler_horizon=horizon,
        remedy_id=row["remedy_id"],
        gradient_scale=float(row["gradient_scale"]),
        latent_weight=float(row["latent_weight"]),
        kl_weight=float(row["kl_weight"]),
    )


def add_sources(
    root: Path, base: str, rows: list[dict[str, str]], horizons: dict[str, int]
) -> None:
    for row in rows:
        if row["role"] == "context-control":
            continue
        horizon = 100_000
        if row["schedule"] in {"budget_cosine", "budget_wsd"}:
            horizon = int(horizons[row["horizon_key"]])
        rel = f"submissions/stage{row['stage']}/{row['run_id']}.py"
        path = root / rel
        atomic_text(path, transform_source(base, source_config(row, horizon)))
        row["source"] = rel


def stage0_rows(spec: dict[str, Any]) -> list[dict[str, str]]:
    sizes, weights, systems, remedies = maps(spec)
    seed = int(spec["stage0"]["seed"])
    manifest = f"manifests/h100_easy_e1-seed{seed}.json"
    rows: list[dict[str, str]] = []
    order = 0
    for index, item in enumerate(spec["stage0"]["full_zero_pairs"]):
        pair_id = f"cal-{item['size'].lower()}-{item['weight'].lower()}-{item['system'].lower()}-{item['remedy'].lower()}"
        variants = (
            ("nextlat-zero", "nextlat-full")
            if index % 2 == 0
            else ("nextlat-full", "nextlat-zero")
        )
        for variant in variants:
            rows.append(
                row_for(
                    stage=0,
                    role="calibration-pair",
                    panel="calibration",
                    level_id=f"{item['weight']}+{item['system']}+{item['remedy']}",
                    pair_id=pair_id,
                    seed=seed,
                    variant=variant,
                    size=sizes[item["size"]],
                    weight=weights[item["weight"]],
                    system=systems[item["system"]],
                    remedy=remedies[item["remedy"]],
                    manifest=manifest,
                    grid_order=order,
                )
            )
        order += 1
    for size_id in ("M", "D", "L"):
        for batch in spec["stage0"]["additional_zero_batches"]:
            synthetic_system = dict(systems["S0"])
            synthetic_system.update({"id": f"S-b{batch}", "batch_size": int(batch)})
            pair_id = f"cal-{size_id.lower()}-b{batch}-zero"
            rows.append(
                row_for(
                    stage=0,
                    role="horizon-zero",
                    panel="horizon",
                    level_id=f"b{batch}",
                    pair_id=pair_id,
                    seed=seed,
                    variant="nextlat-zero",
                    size=sizes[size_id],
                    weight=weights["WB10"],
                    system=synthetic_system,
                    remedy=remedies["R0"],
                    manifest=manifest,
                    grid_order=order,
                )
            )
            order += 1
    for control in spec["stage0"]["context_controls"]:
        run_id = f"s0-control-{control}-seed{seed}"
        rows.append(
            {
                key: value
                for key, value in zip(
                    TASK_FIELDS,
                    (
                        run_id,
                        "0",
                        "context-control",
                        "control",
                        control,
                        "context-control",
                        str(seed),
                        f"control-{control}",
                        "D",
                        "4",
                        "256",
                        "4",
                        "256",
                        "0.0003",
                        "0.98",
                        "adamw",
                        "legacy_cosine",
                        "D-b256",
                        "R0",
                        "1.0",
                        "-",
                        "-",
                        f"submissions/control-{control}.py",
                        manifest,
                        str(order),
                    ),
                    strict=True,
                )
            }
        )
        order += 1
    return rows


def stage1_rows(spec: dict[str, Any]) -> list[dict[str, str]]:
    sizes, weights, systems, remedies = maps(spec)
    seed = int(spec["stage_seeds"]["stage1"][0])
    manifest = f"manifests/h100_easy_e1-seed{seed}.json"
    rows: list[dict[str, str]] = []
    order = 0

    def pair(
        panel: str,
        level: str,
        size_id: str,
        weight_id: str,
        system_id: str,
        remedy_id: str,
        role: str = "screen",
    ):
        nonlocal order
        pair_id = f"{panel}-{size_id.lower()}-{level.lower()}"
        variants = (
            ("nextlat-zero", "nextlat-full")
            if order % 2 == 0
            else ("nextlat-full", "nextlat-zero")
        )
        for variant in variants:
            rows.append(
                row_for(
                    stage=1,
                    role=role,
                    panel=panel,
                    level_id=level,
                    pair_id=pair_id,
                    seed=seed,
                    variant=variant,
                    size=sizes[size_id],
                    weight=weights[weight_id],
                    system=systems[system_id],
                    remedy=remedies[remedy_id],
                    manifest=manifest,
                    grid_order=order,
                )
            )
        order += 1

    for size_id in ("M", "D", "L"):
        for weight in spec["weights"]:
            pair("weight", weight["id"], size_id, weight["id"], "S0", "R0")
    for size_id in ("M", "D", "L"):
        for system in spec["systems"]:
            if system["id"] != "S0":
                pair("system", system["id"], size_id, "WB10", system["id"], "R0")
    for size_id in ("M", "D", "L"):
        for remedy in spec["remedies"]:
            if remedy["id"] != "R0":
                pair("remedy", remedy["id"], size_id, "WB10", "S0", remedy["id"])
    for size_id in ("M", "D", "L"):
        pair("repeat", "anchor", size_id, "WB10", "S0", "R0", "repeatability")
    return rows


def slot_rows(spec: dict[str, Any], stage: int) -> list[dict[str, str]]:
    rows = []
    if stage == 2:
        for size in ("M", "D", "L"):
            for cross_slot in range(8):
                for seed in spec["stage_seeds"]["stage2"]:
                    for variant in ("nextlat-full", "nextlat-zero"):
                        rows.append(
                            {
                                "stage": "2",
                                "size_id": size,
                                "cross_slot": str(cross_slot),
                                "seed": str(seed),
                                "variant": variant,
                                "resolved_after": "stage1-id-only-selection",
                            }
                        )
    else:
        for seed in spec["stage_seeds"]["stage3"]:
            for variant in ("nextlat-full", "nextlat-zero"):
                rows.append(
                    {
                        "stage": "3",
                        "selected_cell_slot": "0",
                        "seed": str(seed),
                        "variant": variant,
                        "resolved_after": "stage2-id-only-selection",
                    }
                )
    return rows


def write_slot_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, rows[0].keys(), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def validate_pair_sources(root: Path, rows: list[dict[str, str]]) -> int:
    pairs: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        if (
            row["variant"] in {"nextlat-full", "nextlat-zero"}
            and row["role"] != "horizon-zero"
        ):
            pairs.setdefault(row["pair_id"], {})[row["variant"]] = row
    for pair_id, variants in pairs.items():
        if set(variants) != {"nextlat-full", "nextlat-zero"}:
            raise ValueError(f"pair coverage is incomplete: {pair_id}")
        full = (root / variants["nextlat-full"]["source"]).read_text().splitlines()
        zero = (root / variants["nextlat-zero"]["source"]).read_text().splitlines()
        differences = [
            (left, right)
            for left, right in zip(zero, full, strict=True)
            if left != right
        ]
        expected = []
        full_latent = format_float(float(variants["nextlat-full"]["latent_weight"]))
        full_kl = format_float(float(variants["nextlat-full"]["kl_weight"]))
        if float(full_latent) != 0.0:
            expected.append(
                ("LATENT_LOSS_WEIGHT = 0.0", f"LATENT_LOSS_WEIGHT = {full_latent}")
            )
        if float(full_kl) != 0.0:
            expected.append(
                ("DECODER_KL_WEIGHT = 0.0", f"DECODER_KL_WEIGHT = {full_kl}")
            )
        if differences != expected:
            raise ValueError(
                f"non-weight paired source differences for {pair_id}: {differences}"
            )
    return len(pairs)


def validate_graph(
    spec: dict[str, Any],
    stage0: list[dict[str, str]],
    stage1: list[dict[str, str]],
    stage2: list[dict[str, str]],
    stage3: list[dict[str, str]],
) -> dict[str, Any]:
    if [len(stage0), len(stage1), len(stage2), len(stage3)] != [16, 144, 96, 8]:
        raise ValueError("task graph counts differ from 16/144/96/8")
    if (
        len({row["run_id"] for row in stage0}) != 16
        or len({row["run_id"] for row in stage1}) != 144
    ):
        raise ValueError("static task IDs are not unique")
    stage1_pairs = {row["pair_id"] for row in stage1}
    if len(stage1_pairs) != 72:
        raise ValueError("stage1 must contain exactly 72 pairs")
    panel_runs = {
        panel: sum(row["panel"] == panel for row in stage1)
        for panel in ("weight", "system", "remedy", "repeat")
    }
    if panel_runs != {"weight": 48, "system": 60, "remedy": 30, "repeat": 6}:
        raise ValueError(f"stage1 panel counts changed: {panel_runs}")
    if any(int(size["d_model"]) % int(size["num_heads"]) for size in spec["sizes"]):
        raise ValueError("invalid attention head divisibility")
    return {
        "status": "passed",
        "stage_run_maxima": {
            "stage0": 16,
            "stage1": 144,
            "stage2": 96,
            "stage3": 8,
            "total": 264,
        },
        "stage1_panel_runs": panel_runs,
        "stage1_pairs": len(stage1_pairs),
        "stage2_semantics": "At most 3 sizes x (top-2 weight x top-2 system x top-2 remedy) x 2 seeds x 2 variants; unfilled slots are omitted, never imputed.",
        "stage3_semantics": "Exactly one ID-selected stage2 cell x four fresh seeds x two variants, only when stage2 has an eligible cell.",
        "lion_included": False,
        "optimizer_variants": [
            "AdamW beta2 panels",
            "AdamW transition-head 3x LR exact grouping",
        ],
        "ood_used_for_selection": False,
    }


def initialize(args) -> None:
    root = Path(args.run_root).resolve()
    spec_path = Path(args.spec).resolve()
    base_path = Path(args.base_source).resolve()
    manifest_path = Path(args.base_manifest).resolve()
    spec = load_spec(spec_path)
    if sha256(base_path) != EXPECTED_BASE_SHA256:
        raise ValueError("base p1 source SHA-256 mismatch")
    base_manifest = json.loads(manifest_path.read_text())
    if base_manifest["runtime"]["total_training_time_seconds"] != 60:
        raise ValueError("official manifest is not a 60-second budget")
    if base_manifest["data"]["seed"] != 45:
        raise ValueError("official manifest data seed changed")
    base = base_path.read_text()
    seeds = sorted({seed for values in spec["stage_seeds"].values() for seed in values})
    for seed in seeds:
        manifest = json.loads(json.dumps(base_manifest))
        manifest["runtime"]["seeds"] = [seed]
        atomic_text(
            root / "manifests" / f"h100_easy_e1-seed{seed}.json",
            json.dumps(manifest, indent=2) + "\n",
        )
    s0 = stage0_rows(spec)
    add_sources(root, base, s0, {})
    s1 = stage1_rows(spec)
    s2 = slot_rows(spec, 2)
    s3 = slot_rows(spec, 3)
    write_tsv(root / "configs" / "stage0-tasks.tsv", s0)
    write_tsv(root / "configs" / "stage1-blueprint.tsv", s1)
    write_slot_tsv(root / "configs" / "stage2-slots.tsv", s2)
    write_slot_tsv(root / "configs" / "stage3-slots.tsv", s3)
    validation = validate_graph(spec, s0, s1, s2, s3)
    validation["stage0_matched_source_pairs"] = validate_pair_sources(root, s0)
    validation["base_source_sha256"] = sha256(base_path)
    validation["spec_sha256"] = sha256(spec_path)
    validation["task_files_sha256"] = {
        name: sha256(root / "configs" / name)
        for name in (
            "stage0-tasks.tsv",
            "stage1-blueprint.tsv",
            "stage2-slots.tsv",
            "stage3-slots.tsv",
        )
    }
    graph = {
        "schema_version": 1,
        "campaign_id": spec["campaign_id"],
        "dependency_dag": [
            {
                "stage": 0,
                "input": "stage0-tasks.tsv",
                "output": "frozen-horizons.json",
                "automatic_successor": False,
            },
            {
                "stage": 1,
                "input": "materialized from stage1-blueprint.tsv plus frozen horizons",
                "output": "per-size/per-panel top-two ID-only levels",
                "automatic_successor": False,
            },
            {
                "stage": 2,
                "input": "resolved stage2-slots.tsv",
                "output": "one eligible ID-only cell or stop",
                "automatic_successor": False,
            },
            {
                "stage": 3,
                "input": "resolved stage3-slots.tsv",
                "output": "promotion decision",
                "automatic_successor": False,
            },
        ],
        "validation": validation,
    }
    atomic_text(
        root / "configs" / "task-graph.json",
        json.dumps(graph, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(validation, sort_keys=True))


def materialize_stage1(args) -> None:
    root = Path(args.run_root).resolve()
    spec = load_spec(Path(args.spec).resolve())
    base_path = Path(args.base_source).resolve()
    if sha256(base_path) != EXPECTED_BASE_SHA256:
        raise ValueError("base p1 source SHA-256 mismatch")
    horizon_path = root / "results" / "frozen-horizons.json"
    horizons_payload = json.loads(horizon_path.read_text())
    if horizons_payload.get("status") != "frozen" or set(
        horizons_payload["horizons"]
    ) != {
        "M-b128",
        "M-b256",
        "M-b512",
        "D-b128",
        "D-b256",
        "D-b512",
        "L-b128",
        "L-b256",
        "L-b512",
    }:
        raise ValueError("missing exact nine frozen horizons")
    rows = stage1_rows(spec)
    stored_blueprint = []
    with (root / "configs" / "stage1-blueprint.tsv").open(newline="") as handle:
        stored_blueprint = list(csv.DictReader(handle, delimiter="\t"))
    if rows != stored_blueprint:
        raise ValueError("stage1 blueprint differs from regenerated prespecification")
    add_sources(
        root,
        base_path.read_text(),
        rows,
        {key: int(value) for key, value in horizons_payload["horizons"].items()},
    )
    write_tsv(root / "configs" / "stage1-tasks.tsv", rows)
    pair_count = validate_pair_sources(root, rows)
    if pair_count != 72:
        raise ValueError(f"expected 72 matched stage1 source pairs, got {pair_count}")
    files = [
        root / "configs" / "stage1-tasks.tsv",
        *sorted((root / "submissions" / "stage1").glob("*.py")),
    ]
    manifest = root / "env" / "stage1-materialized-sha256.txt"
    atomic_text(manifest, "".join(f"{sha256(path)}  {path}\n" for path in files))
    result = {
        "status": "materialized",
        "stage": 1,
        "tasks": len(rows),
        "pairs": pair_count,
        "frozen_horizons_sha256": sha256(horizon_path),
        "stage1_tasks_sha256": sha256(root / "configs" / "stage1-tasks.tsv"),
        "source_count": len(files) - 1,
        "immutable_manifest": str(manifest),
        "immutable_manifest_sha256": sha256(manifest),
    }
    atomic_text(
        root / "results" / "stage1-materialization.json",
        json.dumps(result, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(result, sort_keys=True))


def resolved_stage_rows(
    spec: dict[str, Any], selection: dict[str, Any], stage: int
) -> list[dict[str, str]]:
    sizes, weights, systems, remedies = maps(spec)
    rows: list[dict[str, str]] = []
    if stage == 2:
        if selection.get("status") == "stop":
            return []
        advancing = selection.get("advancing_sizes")
        if not isinstance(advancing, list) or not advancing:
            raise ValueError("Stage 1 selection has no advancing sizes")
        cells = []
        for item in advancing:
            size_id = item["size_id"]
            levels = item["levels"]
            if set(levels) != {"weight", "system", "remedy"}:
                raise ValueError(f"invalid Stage 1 level coverage for {size_id}")
            if any(not 1 <= len(levels[panel]) <= 2 for panel in levels):
                raise ValueError(f"invalid top-level count for {size_id}")
            for weight_id in levels["weight"]:
                for system_id in levels["system"]:
                    for remedy_id in levels["remedy"]:
                        cells.append((size_id, weight_id, system_id, remedy_id))
        if len(cells) > 24 or len(cells) != len(set(cells)):
            raise ValueError("Stage 2 crossed-cell coverage is invalid")
        seeds = spec["stage_seeds"]["stage2"]
    else:
        if selection.get("status") == "stop":
            return []
        cell = selection.get("selected_cell")
        required = {"size_id", "weight_id", "system_id", "remedy_id"}
        if not isinstance(cell, dict) or not required <= cell.keys():
            raise ValueError("Stage 2 selection has no complete selected cell")
        cells = [
            tuple(
                cell[key] for key in ("size_id", "weight_id", "system_id", "remedy_id")
            )
        ]
        seeds = spec["stage_seeds"]["stage3"]
    for order, (size_id, weight_id, system_id, remedy_id) in enumerate(cells):
        if (
            size_id not in sizes
            or weight_id not in weights
            or system_id not in systems
            or remedy_id not in remedies
        ):
            raise ValueError(
                "selection references a level outside the prespecified grid"
            )
        pair_id = (
            f"confirm-{size_id.lower()}-{weight_id.lower()}-"
            f"{system_id.lower()}-{remedy_id.lower()}"
            if stage == 2
            else f"final-{size_id.lower()}-{weight_id.lower()}-{system_id.lower()}-{remedy_id.lower()}"
        )
        for seed in seeds:
            for variant in ("nextlat-full", "nextlat-zero"):
                rows.append(
                    row_for(
                        stage=stage,
                        role="confirmation" if stage == 2 else "fresh-replication",
                        panel="cross" if stage == 2 else "final",
                        level_id=f"{weight_id}+{system_id}+{remedy_id}",
                        pair_id=pair_id,
                        seed=int(seed),
                        variant=variant,
                        size=sizes[size_id],
                        weight=weights[weight_id],
                        system=systems[system_id],
                        remedy=remedies[remedy_id],
                        manifest=f"manifests/h100_easy_e1-seed{seed}.json",
                        grid_order=order,
                    )
                )
    expected_per_cell = 4 if stage == 2 else 8
    if len(rows) != len(cells) * expected_per_cell:
        raise ValueError("resolved stage task count changed")
    return rows


def materialize_resolved_stage(args, *, stage: int) -> None:
    root = Path(args.run_root).resolve()
    spec = load_spec(Path(args.spec).resolve())
    base_path = Path(args.base_source).resolve()
    if sha256(base_path) != EXPECTED_BASE_SHA256:
        raise ValueError("base p1 source SHA-256 mismatch")
    if not args.selection:
        raise ValueError(f"materialize-stage{stage} requires --selection")
    selection_path = Path(args.selection).resolve()
    selection = json.loads(selection_path.read_text())
    expected_stage = stage - 1
    if int(selection.get("stage", -1)) != expected_stage:
        raise ValueError(f"selection is not from Stage {expected_stage}")
    if selection.get("ood_used_for_selection") is not False:
        raise ValueError("selection does not attest ID-only ranking")
    horizon_path = root / "results" / "frozen-horizons.json"
    horizons_payload = json.loads(horizon_path.read_text())
    if horizons_payload.get("status") != "frozen" or set(
        horizons_payload["horizons"]
    ) != {
        "M-b128",
        "M-b256",
        "M-b512",
        "D-b128",
        "D-b256",
        "D-b512",
        "L-b128",
        "L-b256",
        "L-b512",
    }:
        raise ValueError("missing exact nine frozen horizons")
    rows = resolved_stage_rows(spec, selection, stage)
    result_path = root / "results" / f"stage{stage}-materialization.json"
    if not rows:
        result = {
            "status": "not-materialized-no-candidate",
            "stage": stage,
            "selection_sha256": sha256(selection_path),
            "tasks": 0,
            "automatic_execution": False,
        }
        atomic_text(result_path, json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, sort_keys=True))
        return
    add_sources(
        root,
        base_path.read_text(),
        rows,
        {key: int(value) for key, value in horizons_payload["horizons"].items()},
    )
    task_path = root / "configs" / f"stage{stage}-tasks.tsv"
    write_tsv(task_path, rows)
    expected_pairs = len(rows) // (4 if stage == 2 else 8)
    actual_pairs = validate_pair_sources(root, rows)
    # validate_pair_sources groups seeds into the same pair ID and intentionally
    # checks the last full/zero source for each cell; coverage is checked below.
    if actual_pairs != expected_pairs:
        raise ValueError(f"Stage {stage} resolved pair count changed")
    expected_seeds = set(spec["stage_seeds"][f"stage{stage}"])
    for pair_id in {row["pair_id"] for row in rows}:
        combinations = {
            (int(row["seed"]), row["variant"])
            for row in rows
            if row["pair_id"] == pair_id
        }
        if combinations != {
            (int(seed), variant)
            for seed in expected_seeds
            for variant in ("nextlat-full", "nextlat-zero")
        }:
            raise ValueError(
                f"Stage {stage} seed/variant coverage differs for {pair_id}"
            )
    files = [task_path, *sorted((root / "submissions" / f"stage{stage}").glob("*.py"))]
    manifest = root / "env" / f"stage{stage}-materialized-sha256.txt"
    atomic_text(manifest, "".join(f"{sha256(path)}  {path}\n" for path in files))
    result = {
        "status": "materialized",
        "stage": stage,
        "tasks": len(rows),
        "cells": expected_pairs,
        "source_count": len(files) - 1,
        "selection_sha256": sha256(selection_path),
        "frozen_horizons_sha256": sha256(horizon_path),
        "tasks_sha256": sha256(task_path),
        "immutable_manifest": str(manifest),
        "immutable_manifest_sha256": sha256(manifest),
        "automatic_execution": False,
    }
    atomic_text(result_path, json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


def verify_sha256_manifest(
    path: Path, *, expected_paths: set[Path] | None = None
) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"SHA-256 manifest is missing: {path}")
    artifacts = []
    for line in path.read_text().splitlines():
        digest, separator, raw_path = line.partition("  ")
        if not separator or len(digest) != 64:
            raise ValueError(f"malformed SHA-256 manifest line: {line!r}")
        artifact = Path(raw_path).resolve()
        if not artifact.is_file() or sha256(artifact) != digest:
            raise ValueError(f"SHA-256 manifest artifact differs: {artifact}")
        artifacts.append(artifact)
    if not artifacts:
        raise ValueError(f"SHA-256 manifest is empty: {path}")
    if len(artifacts) != len(set(artifacts)):
        raise ValueError(f"SHA-256 manifest has duplicate paths: {path}")
    if expected_paths is not None and set(artifacts) != {
        item.resolve() for item in expected_paths
    }:
        raise ValueError(f"SHA-256 manifest path coverage differs: {path}")
    return len(artifacts)


def require_zero_status(path: Path) -> None:
    if not path.is_file() or path.read_text().strip() != "0":
        raise ValueError(f"successful lifecycle status is missing: {path}")


def validate_successor_readiness(root: Path, stage: int) -> dict[str, Any]:
    """Fail closed on predecessor lifecycle and selection/materialization lineage."""
    if stage not in (1, 2, 3):
        raise ValueError("successor stage must be 1, 2, or 3")
    if stage == 1:
        require_zero_status(root / "status" / "overall.exit-code")
        require_zero_status(root / "status" / "stage0.workers.exit-code")
        require_zero_status(root / "status" / "stage0.analysis.exit-code")
        execution_path = root / "status" / "stage0.execution-state.txt"
        if (
            not execution_path.is_file()
            or execution_path.read_text().strip() != "completed:passed"
        ):
            raise ValueError("Stage 0 execution lifecycle is incomplete")
        analysis_path = root / "results" / "stage0-analysis.json"
        analysis = json.loads(analysis_path.read_text())
        if (
            analysis.get("status") != "passed"
            or analysis.get("stage1_safe_to_launch") is not True
        ):
            raise ValueError("Stage 0 analysis does not authorize Stage 1")
        horizons_path = root / "results" / "frozen-horizons.json"
        horizons_hash = sha256(horizons_path)
        marker_path = root / "status" / "stage0.safe-to-launch-stage1"
        marker_lines = (
            marker_path.read_text().splitlines() if marker_path.is_file() else []
        )
        if marker_lines != ["safe", f"frozen_horizons_sha256={horizons_hash}"]:
            raise ValueError("Stage 0 safety marker does not bind frozen horizons")
        predecessor_status = "passed"
        predecessor_hash = horizons_hash
    else:
        previous = stage - 1
        for suffix in ("workers.exit-code", "analysis.exit-code", "overall.exit-code"):
            require_zero_status(root / "status" / f"stage{previous}.{suffix}")
        execution_path = root / "status" / f"stage{previous}.execution-state.txt"
        if (
            not execution_path.is_file()
            or execution_path.read_text().strip() != "completed:selected"
        ):
            raise ValueError(f"Stage {previous} execution lifecycle is incomplete")
        selection_path = root / "results" / f"stage{previous}-selection.json"
        selection = json.loads(selection_path.read_text())
        if (
            selection.get("status") != "selected"
            or int(selection.get("stage", -1)) != previous
        ):
            raise ValueError(f"Stage {previous} selection is not launchable")
        predecessor_status = "selected"
        predecessor_hash = sha256(selection_path)

    materialization_path = root / "results" / f"stage{stage}-materialization.json"
    materialization = json.loads(materialization_path.read_text())
    if (
        materialization.get("status") != "materialized"
        or int(materialization.get("stage", -1)) != stage
    ):
        raise ValueError(f"Stage {stage} materialization status differs")
    if stage == 1:
        if materialization.get("frozen_horizons_sha256") != predecessor_hash:
            raise ValueError("Stage 1 materialization does not bind frozen horizons")
    elif materialization.get("selection_sha256") != predecessor_hash:
        raise ValueError(
            f"Stage {stage} materialization does not bind predecessor selection"
        )

    task_path = root / "configs" / f"stage{stage}-tasks.tsv"
    task_hash_key = "stage1_tasks_sha256" if stage == 1 else "tasks_sha256"
    if materialization.get(task_hash_key) != sha256(task_path):
        raise ValueError(f"Stage {stage} materialization task hash differs")
    with task_path.open(newline="") as handle:
        tasks = list(csv.DictReader(handle, delimiter="\t"))
    if len(tasks) != int(materialization["tasks"]):
        raise ValueError(f"Stage {stage} materialization task count differs")
    expected_sources = {root / task["source"] for task in tasks}
    if len(expected_sources) != int(materialization["source_count"]):
        raise ValueError(f"Stage {stage} materialization source coverage differs")
    manifest_path = root / "env" / f"stage{stage}-materialized-sha256.txt"
    if (
        Path(materialization.get("immutable_manifest", "")).resolve()
        != manifest_path.resolve()
    ):
        raise ValueError(f"Stage {stage} materialization manifest path differs")
    if materialization.get("immutable_manifest_sha256") != sha256(manifest_path):
        raise ValueError(f"Stage {stage} materialization manifest hash differs")
    entries = verify_sha256_manifest(
        manifest_path, expected_paths={task_path, *expected_sources}
    )
    expected_entries = int(materialization["source_count"]) + 1
    if entries != expected_entries:
        raise ValueError(f"Stage {stage} materialization entry coverage differs")
    state_path = root / "status" / f"stage{stage}.execution-state.txt"
    if not state_path.is_file() or state_path.read_text().strip() != "not-launched":
        raise ValueError(f"Stage {stage} is not in the materialized/not-launched state")
    return {
        "status": "passed",
        "stage": stage,
        "predecessor_status": predecessor_status,
        "predecessor_lineage_sha256": predecessor_hash,
        "materialization_sha256": sha256(materialization_path),
        "immutable_manifest_sha256": sha256(manifest_path),
        "immutable_manifest_entries": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "initialize",
            "materialize-stage1",
            "materialize-stage2",
            "materialize-stage3",
            "verify-successor",
        ),
    )
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--spec")
    parser.add_argument("--base-source")
    parser.add_argument("--base-manifest")
    parser.add_argument("--selection")
    parser.add_argument("--stage", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.command == "verify-successor":
        if args.stage is None:
            parser.error("verify-successor requires --stage")
        result = validate_successor_readiness(Path(args.run_root).resolve(), args.stage)
        print(json.dumps(result, sort_keys=True))
        return
    if not args.spec or not args.base_source:
        parser.error(f"{args.command} requires --spec and --base-source")
    if args.command == "initialize":
        if not args.base_manifest:
            parser.error("initialize requires --base-manifest")
        initialize(args)
    elif args.command == "materialize-stage1":
        materialize_stage1(args)
    elif args.command == "materialize-stage2":
        materialize_resolved_stage(args, stage=2)
    else:
        materialize_resolved_stage(args, stage=3)


if __name__ == "__main__":
    main()
