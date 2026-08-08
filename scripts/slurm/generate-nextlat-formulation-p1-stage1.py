#!/usr/bin/env python3
"""Materialize the prespecified 36-cell NextLat formulation OA and legacy anchor."""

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

ANCHOR_FULL_SHA256 = "3b86423a391243464ab5346c73b9b0f0d7197db1c3a84eafc86fdeca05528435"
ANCHOR_ZERO_SHA256 = "297093ed2db08144c8f131a355f7e7f0675f709f16833cfd420e1e5e0d9ae4e0"
PARTITION_SHA256 = "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7"
SEED = 821
VARIANTS = ("nextlat-full", "nextlat-zero")
TASK_FIELDS = (
    "run_id",
    "formulation_id",
    "formulation_slug",
    "formulation_eligible",
    "seed",
    "variant",
    "pair_id",
    "transition_head",
    "latent_loss",
    "auxiliary_mask",
    "time_pairing",
    "temperature",
    "decoder_weight",
    "latent_weight",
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


def oa_cells() -> list[dict[str, Any]]:
    cells = []
    index = 0
    for i in range(3):
        for j in range(3):
            for u in range(2):
                for v in range(2):
                    cells.append(
                        {
                            "id": f"F{index:02d}",
                            "head": f"H{i}",
                            "loss": f"L{j}",
                            "pairing": f"P{(i + j) % 3}",
                            "mask": f"M{u}",
                            "temperature": 1 if v == 0 else 2,
                            "decoder_weight": 0.03 if (u ^ v) == 0 else 0.10,
                        }
                    )
                    index += 1
    validate_oa(cells)
    return cells


def validate_oa(cells: list[dict[str, Any]]) -> None:
    factors = {
        "head": ("H0", "H1", "H2"),
        "loss": ("L0", "L1", "L2"),
        "pairing": ("P0", "P1", "P2"),
        "mask": ("M0", "M1"),
        "temperature": (1, 2),
        "decoder_weight": (0.03, 0.10),
    }
    if len(cells) != 36 or [cell["id"] for cell in cells] != [
        f"F{i:02d}" for i in range(36)
    ]:
        raise ValueError("deterministic 36-cell OA identity changed")
    for name, levels in factors.items():
        count = Counter(cell[name] for cell in cells)
        expected = 36 // len(levels)
        if count != Counter({level: expected for level in levels}):
            raise ValueError(f"unbalanced OA main effect: {name}: {count}")
    names = tuple(factors)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            count = Counter((cell[left], cell[right]) for cell in cells)
            expected = 36 // (len(factors[left]) * len(factors[right]))
            margin = Counter(
                {(a, b): expected for a in factors[left] for b in factors[right]}
            )
            if count != margin:
                raise ValueError(f"unbalanced OA pair margin: {left} x {right}")
    for cell in cells:
        i, j = int(cell["head"][1]), int(cell["loss"][1])
        u, v = int(cell["mask"][1]), cell["temperature"] - 1
        if cell["pairing"] != f"P{(i + j) % 3}" or cell["decoder_weight"] != (
            0.03 if (u ^ v) == 0 else 0.10
        ):
            raise ValueError(f"OA generator changed for {cell['id']}")


def transition_source(head: str) -> str:
    common_start = '''class NextLatTransition(nn.Module):
    """Prespecified residual transition receiving action and both detached times."""

    def __init__(self):
        super().__init__()
        input_dim = 2 * D_MODEL
        self.time_projection = nn.Linear(2 * COND_DIM, D_MODEL, bias=False)
        self.input_norm = LayerNorm(input_dim)
'''
    common_forward = """    def transition_input(self, source_latent, target_token_embeddings, source_condition, target_condition):
        time_action = self.time_projection(
            torch.cat((source_condition.detach(), target_condition.detach()), dim=-1)
        )[:, None]
        action = target_token_embeddings + time_action
        return self.input_norm(torch.cat((source_latent, action), dim=-1))
"""
    if head == "H0":
        body = (
            """        self.delta_projection = nn.Linear(input_dim, D_MODEL, bias=False)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

"""
            + common_forward
            + """
    def forward(self, source_latent, target_token_embeddings, source_condition, target_condition, key_mask):
        del key_mask
        hidden = self.transition_input(
            source_latent, target_token_embeddings, source_condition, target_condition
        )
        return source_latent + self.delta_projection(hidden)
"""
        )
    elif head == "H1":
        body = (
            """        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 2 * D_MODEL, bias=False),
            nn.GELU(),
            nn.Linear(2 * D_MODEL, 2 * D_MODEL, bias=False),
            nn.GELU(),
            nn.Linear(2 * D_MODEL, D_MODEL, bias=False),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

"""
            + common_forward
            + """
    def forward(self, source_latent, target_token_embeddings, source_condition, target_condition, key_mask):
        del key_mask
        hidden = self.transition_input(
            source_latent, target_token_embeddings, source_condition, target_condition
        )
        return source_latent + self.mlp(hidden)
"""
        )
    elif head == "H2":
        body = (
            """        bottleneck = 256
        self.input_projection = nn.Linear(input_dim, bottleneck, bias=False)
        self.attention_norm = LayerNorm(bottleneck)
        self.attention_qkv = nn.Linear(bottleneck, 3 * bottleneck, bias=False)
        self.attention_out = nn.Linear(bottleneck, bottleneck, bias=False)
        self.ffn_norm = LayerNorm(bottleneck)
        self.ffn = nn.Sequential(
            nn.Linear(bottleneck, 2 * bottleneck, bias=False),
            nn.GELU(),
            nn.Linear(2 * bottleneck, bottleneck, bias=False),
        )
        self.output_projection = nn.Linear(bottleneck, D_MODEL, bias=False)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

"""
            + common_forward
            + """
    def forward(self, source_latent, target_token_embeddings, source_condition, target_condition, key_mask):
        hidden = self.input_projection(self.transition_input(
            source_latent, target_token_embeddings, source_condition, target_condition
        ))
        residual = hidden
        normalized = self.attention_norm(hidden)
        batch, length, width = normalized.shape
        query, key, value = self.attention_qkv(normalized).view(
            batch, length, 3, 4, width // 4
        ).unbind(dim=2)
        query, key, value = (
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        )
        attended = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=key_mask.to(dtype=torch.bool)[:, None, None],
            dropout_p=0.0,
            is_causal=False,
        )
        hidden = residual + self.attention_out(
            attended.transpose(1, 2).reshape(batch, length, width)
        )
        hidden = hidden + self.ffn(self.ffn_norm(hidden))
        return source_latent + self.output_projection(hidden)
"""
        )
    else:
        raise ValueError(head)
    return common_start + body


def pairing_source() -> str:
    return """def formulation_time_pair(model, batch: int, device: torch.device):
    stride = (1 - T_EPS) / model.sampling_steps
    if TIME_PAIRING == "P0":
        source_time = sample_low_discrepancy_time(batch, device)
        horizon = torch.ones(batch, device=device, dtype=torch.long)
        target_time = (source_time - stride).clamp_min(0.0)
        grid_index = torch.full_like(horizon, -1)
    elif TIME_PAIRING == "P1":
        source_time = sample_low_discrepancy_time(batch, device)
        random_offset = torch.randint(0, 4, (), device=device)
        horizon = (torch.arange(batch, device=device, dtype=torch.long) + random_offset).remainder(4) + 1
        target_time = (source_time - horizon.to(source_time.dtype) * stride).clamp_min(0.0)
        grid_index = torch.full_like(horizon, -1)
    elif TIME_PAIRING == "P2":
        grid = torch.linspace(1 - T_EPS, 0.0, model.sampling_steps + 1, device=device)
        grid_index = torch.randint(0, model.sampling_steps, (batch,), device=device)
        source_time = grid[grid_index]
        target_time = grid[grid_index + 1]
        horizon = torch.ones_like(grid_index)
    else:
        raise ValueError(f"unknown TIME_PAIRING={TIME_PAIRING!r}")
    return source_time, target_time, horizon, grid_index
"""


def loss_source() -> str:
    return """def masked_smooth_l1(prediction, target, mask):
    pointwise = F.smooth_l1_loss(
        prediction.float(), target.detach().float(), reduction="none"
    )
    weights = mask.unsqueeze(-1).to(pointwise.dtype)
    denominator = weights.expand_as(pointwise).sum().clamp_min(1.0)
    return (pointwise * weights).sum() / denominator


def formulation_latent_loss(prediction, target, source, mask):
    target_value = target.detach().float()
    prediction_value = prediction.float()
    if LATENT_TARGET_LOSS == "L0":
        return masked_smooth_l1(prediction_value, target_value, mask)
    target_delta = (target_value - source.detach().float()).detach()
    predicted_delta = prediction_value - source.float()
    target_energy = target_delta.square().mean(dim=-1).detach()
    if LATENT_TARGET_LOSS == "L1":
        pointwise = (predicted_delta - target_delta).square().mean(dim=-1)
        pointwise = pointwise / target_energy.clamp_min(1e-8)
        active = mask
    elif LATENT_TARGET_LOSS == "L2":
        pointwise = 1 - F.cosine_similarity(predicted_delta, target_delta, dim=-1, eps=1e-8)
        active = mask & target_energy.gt(1e-12)
    else:
        raise ValueError(f"unknown LATENT_TARGET_LOSS={LATENT_TARGET_LOSS!r}")
    weights = active.to(pointwise.dtype)
    return (pointwise * weights).sum() / weights.sum().clamp_min(1.0)


def categorical_kl_on_support(
    teacher_logits, student_logits, mask, support_start, support_stop, temperature
):
    teacher = teacher_logits.float()[..., support_start:support_stop] / temperature
    student = student_logits.float()[..., support_start:support_stop] / temperature
    teacher_log_probability = F.log_softmax(teacher.detach(), dim=-1)
    student_log_probability = F.log_softmax(student, dim=-1)
    pointwise = F.kl_div(
        student_log_probability,
        teacher_log_probability,
        reduction="none",
        log_target=True,
    ).sum(dim=-1) * (temperature * temperature)
    weights = mask.to(pointwise.dtype)
    return (pointwise * weights).sum() / weights.sum().clamp_min(1.0)
"""


def transform_source(base: str, cell: dict[str, Any], variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(variant)
    latent_weight = 0.1 if variant == "nextlat-full" else 0.0
    decoder_weight = float(cell["decoder_weight"]) if variant == "nextlat-full" else 0.0
    text = base
    text = replace_once(
        text, "LATENT_LOSS_WEIGHT = 0.0", f"LATENT_LOSS_WEIGHT = {latent_weight!r}"
    )
    text = replace_once(
        text, "DECODER_KL_WEIGHT = 0.1", f"DECODER_KL_WEIGHT = {decoder_weight!r}"
    )
    identity = f'''OBJECTIVE_ROUTING_METHOD = "M0"
TARGET_ACTION_GRADIENT_SCALE = 1.0
FORMULATION_ID = "{cell["id"]}"
TRANSITION_HEAD = "{cell["head"]}"
LATENT_TARGET_LOSS = "{cell["loss"]}"
AUXILIARY_MASK = "{cell["mask"]}"
TIME_PAIRING = "{cell["pairing"]}"
DISTILLATION_TEMPERATURE = {float(cell["temperature"])!r}'''
    text = replace_once(
        text,
        'OBJECTIVE_ROUTING_METHOD = "M0"\nTARGET_ACTION_GRADIENT_SCALE = 1.0',
        identity,
    )
    start = text.index("class NextLatTransition(nn.Module):")
    end = text.index("\n\nclass DiT(nn.Module):", start)
    text = text[:start] + transition_source(cell["head"]) + text[end:]
    text = replace_once(
        text,
        "def adjacent_time_pair(model, batch: int, device: torch.device):\n    source_time = sample_low_discrepancy_time(batch, device)\n    stride = (1 - T_EPS) / model.sampling_steps\n    target_time = (source_time - stride).clamp_min(0.0)\n    return source_time, target_time\n",
        pairing_source(),
    )
    loss_start = text.index("def masked_smooth_l1(prediction, target, mask):")
    loss_end = text.index("\n\ndef stable_constant_pi_loss(", loss_start)
    text = text[:loss_start] + loss_source() + text[loss_end:]
    text = replace_once(
        text,
        "    source_time, target_time = adjacent_time_pair(model, clean.shape[0], clean.device)",
        "    source_time, target_time, time_horizon, inference_grid_index = formulation_time_pair(\n        model, clean.shape[0], clean.device\n    )",
    )
    text = replace_once(
        text,
        "    source_logits, source_latent, _ = model._denoise_sequence(\n        coupled.source, packed_attention, source_time, return_latent=True\n    )",
        "    source_logits, source_latent, source_condition = model._denoise_sequence(\n        coupled.source, packed_attention, source_time, return_latent=True\n    )",
    )
    text = replace_once(
        text,
        "    predicted_target_latent = model.transition(\n        source_latent_aux, target_token_embeddings_aux, target_condition\n    )",
        "    predicted_target_latent = model.transition(\n        source_latent_aux, target_token_embeddings_aux, source_condition,\n        target_condition, packed_attention\n    )",
    )
    text = replace_once(
        text,
        "    latent_loss = masked_smooth_l1(\n        predicted_target_latent, target_latent, packed_attention\n    )\n    decoder_kl_loss = categorical_kl_on_support(\n        teacher_logits,\n        predicted_target_logits,\n        loss_mask,\n        ANSWER_TOKEN_START,\n        model.mask_id,\n    )",
        '    auxiliary_mask = generation_mask if AUXILIARY_MASK == "M0" else packed_attention\n    latent_loss = formulation_latent_loss(\n        predicted_target_latent, target_latent, source_latent_aux, auxiliary_mask\n    )\n    decoder_kl_loss = categorical_kl_on_support(\n        teacher_logits,\n        predicted_target_logits,\n        auxiliary_mask,\n        ANSWER_TOKEN_START,\n        model.mask_id,\n        DISTILLATION_TEMPERATURE,\n    )',
    )
    text = replace_once(
        text,
        "    weighted_auxiliary_loss = effective_kl_weight * decoder_kl_loss\n    loss = diffusion_loss + weighted_auxiliary_loss",
        "    weighted_auxiliary_loss = (\n        effective_latent_weight * latent_loss\n        + effective_kl_weight * decoder_kl_loss\n    )\n    loss = diffusion_loss + weighted_auxiliary_loss",
    )
    text = replace_once(
        text,
        '        "loss_mask": loss_mask,',
        '        "loss_mask": loss_mask,\n        "auxiliary_mask": auxiliary_mask,',
    )
    text = replace_once(
        text,
        '        "target_time": target_time,',
        '        "target_time": target_time,\n        "time_horizon": time_horizon,\n        "inference_grid_index": inference_grid_index,',
    )
    text = replace_once(
        text,
        '        "source_latent_aux": source_latent_aux,',
        '        "source_latent_aux": source_latent_aux,\n        "source_condition": source_condition,\n        "target_condition": target_condition,',
    )
    text = replace_once(
        text,
        '        "target_action_gradient_scale": TARGET_ACTION_GRADIENT_SCALE,',
        '        "target_action_gradient_scale": TARGET_ACTION_GRADIENT_SCALE,\n        "formulation_id": FORMULATION_ID,\n        "transition_head": TRANSITION_HEAD,\n        "latent_target_loss": LATENT_TARGET_LOSS,\n        "auxiliary_mask_id": AUXILIARY_MASK,\n        "time_pairing": TIME_PAIRING,\n        "distillation_temperature": DISTILLATION_TEMPERATURE,',
    )
    required = (
        f'FORMULATION_ID = "{cell["id"]}"',
        f'TRANSITION_HEAD = "{cell["head"]}"',
        f'LATENT_TARGET_LOSS = "{cell["loss"]}"',
        f'AUXILIARY_MASK = "{cell["mask"]}"',
        f'TIME_PAIRING = "{cell["pairing"]}"',
        "formulation_latent_loss",
        "temperature * temperature",
        "weighted_auxiliary_loss",
        "source_condition.detach()",
        'OPTIMIZER_VARIANT = "A1_fused_adamw"',
        'OBJECTIVE_ROUTING_METHOD = "M0"',
    )
    if any(fragment not in text for fragment in required):
        raise ValueError(f"{cell['id']}: generated contract missing")
    ast.parse(text)
    if len(text.encode()) > 256 * 1024:
        raise ValueError("submission exceeds 256 KiB")
    return text


def validate_pair(full: str, zero: str, formulation_id: str) -> None:
    differences = [
        (left, right)
        for left, right in zip(zero.splitlines(), full.splitlines(), strict=True)
        if left != right
    ]
    if (
        len(differences) != 2
        or differences[0] != ("LATENT_LOSS_WEIGHT = 0.0", "LATENT_LOSS_WEIGHT = 0.1")
        or not differences[1][0] == "DECODER_KL_WEIGHT = 0.0"
    ):
        raise ValueError(
            f"{formulation_id}: sources differ beyond two treatment coefficients: {differences}"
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
    if (
        sum(1 for _ in (destination / "train.jsonl").open()) != 600
        or sum(1 for _ in (destination / "test.jsonl").open()) != 100
    ):
        raise ValueError("frozen development counts differ")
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
    full_path, zero_path = (
        Path(args.anchor_full).resolve(),
        Path(args.anchor_zero).resolve(),
    )
    manifest_path = Path(args.base_manifest).resolve()
    spec = json.loads(spec_path.read_text())
    if (
        sha256(full_path) != ANCHOR_FULL_SHA256
        or sha256(zero_path) != ANCHOR_ZERO_SHA256
    ):
        raise ValueError("legacy anchor source changed")
    if (
        spec.get("legacy_anchor_full_sha256") != ANCHOR_FULL_SHA256
        or spec.get("legacy_anchor_zero_sha256") != ANCHOR_ZERO_SHA256
    ):
        raise ValueError("prespecified anchor hash changed")
    cells = oa_cells()
    if spec.get("expected") != {
        "oa_cell_count": 36,
        "anchor_count": 1,
        "standalone_source_count": 74,
        "pair_count": 37,
        "task_count": 74,
        "seed_count": 1,
        "gpu_count": 8,
        "maximum_concurrent_tasks": 8,
    }:
        raise ValueError("bounded Stage-1 graph changed")
    partition = materialize_partition(
        root,
        Path(args.frozen_development_root).resolve(),
        spec,
        Path(args.frozen_partition_attestation).resolve(),
    )
    atomic_json(root / "configs/development-partition-attestation.json", partition)
    base = full_path.read_text()
    source_paths: dict[tuple[str, str], str] = {}
    source_hashes: dict[str, dict[str, str]] = {}
    for cell in cells:
        generated = {
            variant: transform_source(base, cell, variant) for variant in VARIANTS
        }
        validate_pair(generated["nextlat-full"], generated["nextlat-zero"], cell["id"])
        source_hashes[cell["id"]] = {}
        slug = f"{cell['head'].lower()}-{cell['loss'].lower()}-{cell['mask'].lower()}-{cell['pairing'].lower()}-t{cell['temperature']}-w{str(cell['decoder_weight']).replace('.', '')}"
        cell["slug"] = slug
        for variant in VARIANTS:
            short = "full" if variant == "nextlat-full" else "zero"
            relative = f"submissions/formulation/{cell['id'].lower()}-{slug}-{short}.py"
            atomic_text(root / relative, generated[variant])
            source_paths[(cell["id"], variant)] = relative
            source_hashes[cell["id"]][variant] = sha256(root / relative)
    anchor_sources = {"nextlat-full": full_path, "nextlat-zero": zero_path}
    source_hashes["A0"] = {}
    for variant, source in anchor_sources.items():
        short = "full" if variant == "nextlat-full" else "zero"
        relative = f"submissions/formulation/a0-legacy-anchor-{short}.py"
        shutil.copyfile(source, root / relative)
        source_paths[("A0", variant)] = relative
        source_hashes["A0"][variant] = sha256(root / relative)
    base_manifest = json.loads(manifest_path.read_text())
    if (
        base_manifest["runtime"]["device"] != "cuda:0"
        or float(base_manifest["runtime"]["total_training_time_seconds"]) != 60.0
    ):
        raise ValueError("official manifest runtime changed")
    manifest = json.loads(json.dumps(base_manifest))
    manifest["name"] = f"nextlat-formulation-development-seed{SEED}"
    manifest["data"]["data_root"] = partition["runtime_data_root"]
    manifest["runtime"]["seeds"] = [SEED]
    manifest_relative = f"manifests/h100_easy_e1-development-seed{SEED}.json"
    atomic_json(root / manifest_relative, manifest)
    entries = [{**cell, "eligible": True} for cell in cells] + [
        {
            "id": "A0",
            "slug": "legacy-anchor",
            "eligible": False,
            "head": "LEGACY",
            "loss": "LEGACY_KL_ONLY",
            "mask": "LEGACY_MIXED",
            "pairing": "LEGACY_P0",
            "temperature": 1,
            "decoder_weight": 0.1,
        }
    ]
    rows = []
    for entry_index, entry in enumerate(entries):
        variants = VARIANTS if entry_index % 2 == 0 else tuple(reversed(VARIANTS))
        for variant in variants:
            short = "full" if variant == "nextlat-full" else "zero"
            rows.append(
                {
                    "run_id": f"nf1-{entry['id'].lower()}-{short}-seed{SEED}",
                    "formulation_id": entry["id"],
                    "formulation_slug": entry["slug"],
                    "formulation_eligible": str(bool(entry["eligible"])).lower(),
                    "seed": str(SEED),
                    "variant": variant,
                    "pair_id": f"{entry['id'].lower()}-seed{SEED}",
                    "transition_head": entry["head"],
                    "latent_loss": entry["loss"],
                    "auxiliary_mask": entry["mask"],
                    "time_pairing": entry["pairing"],
                    "temperature": str(entry["temperature"]),
                    "decoder_weight": str(entry["decoder_weight"]),
                    "latent_weight": "0.1" if entry["id"] != "A0" else "0.0",
                    "learning_rate": "0.0006",
                    "beta1": "0.9",
                    "beta2": "0.98",
                    "weight_decay": "0.03",
                    "source": source_paths[(entry["id"], variant)],
                    "manifest": manifest_relative,
                    "grid_order": str(len(rows)),
                }
            )
    expected = Counter(
        {(entry["id"], variant): 1 for entry in entries for variant in VARIANTS}
    )
    if (
        len(rows) != 74
        or len({row["run_id"] for row in rows}) != 74
        or Counter((row["formulation_id"], row["variant"]) for row in rows) != expected
    ):
        raise ValueError("exact 74-task coverage changed")
    tasks = root / "configs/formulation-tasks.tsv"
    write_tsv(tasks, rows)
    atomic_text(root / "configs/prespecification.json", spec_path.read_text())
    graph = {
        "schema_version": 1,
        "campaign_id": spec["campaign_id"],
        "status": "prepared-not-launched",
        "seed": SEED,
        "oa_cells": cells,
        "oa_cell_count": 36,
        "anchor_count": 1,
        "task_count": 74,
        "pair_count": 37,
        "standalone_source_count": 74,
        "gpu_count": 8,
        "maximum_concurrent_tasks": 8,
        "source_sha256": source_hashes,
        "task_file_sha256": sha256(tasks),
        "legacy_anchor_full_sha256": sha256(full_path),
        "legacy_anchor_zero_sha256": sha256(zero_path),
        "development_partition_attestation_sha256": sha256(
            root / "configs/development-partition-attestation.json"
        ),
        "gates": spec["gates"],
        "selection": spec["selection"],
        "stage2_materialized": False,
        "muon_materialized": False,
        "confirmation_files_materialized": 0,
        "ood_files_materialized": 0,
        "hosted_submission": False,
    }
    atomic_json(root / "configs/formulation-graph.json", graph)
    print(json.dumps(graph, sort_keys=True, allow_nan=False))
    return graph


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--anchor-full", required=True)
    parser.add_argument("--anchor-zero", required=True)
    parser.add_argument("--base-manifest", required=True)
    parser.add_argument("--frozen-development-root", required=True)
    parser.add_argument("--frozen-partition-attestation", required=True)
    initialize(parser.parse_args())


if __name__ == "__main__":
    main()
