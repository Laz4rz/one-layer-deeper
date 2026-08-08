#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Shared, evaluator-independent contracts for the paired DLMS p1 campaign."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

OFFICIAL_COMMIT = "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f"
SOURCE_SHA256 = {
    "plain": "9ec14174243a8a87239df25bc7d916ed3d5f844b49ef0c8cf42524842fe69044",
    "loopholing": "d2c986f59da9d6e123af85f70737b7f681bc8615c08b583e174c4607f884f57f",
}
IMPLEMENTATION = {"plain": "dlms", "loopholing": "loopholing_dlms"}
STAGE0A_SEEDS = (1009, 1013)
STAGE0B_SEEDS = (1019, 1021)
BATCHES = (64, 128, 256)
METHODS = ("plain", "loopholing")
DRAW_PREFIX_CALLS = 32
TRAIN_EXAMPLES = 600
TRAIN_PROBE_EXAMPLES = 32
EXPECTED_CYCLING = {
    64: (9, 576),
    128: (4, 512),
    256: (2, 512),
}
ASSIGNMENT_ALLOWLIST = frozenset(
    {
        "D_MODEL",
        "NUM_BLOCKS",
        "NUM_HEADS",
        "PAD_LOSS_WEIGHT",
        "LEARNING_RATE",
        "TRAIN_BATCH_SIZE",
        "LOOPHOLE_SELF_COND_RATE",
        "LR_SCHEDULE",
        "SCHEDULER_TOTAL_STEPS",
    }
)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def rounded_metric_matches(
    full_precision: object, serialized: object, digits: int = 3
) -> bool:
    """Return whether an evaluator metric is the exact finite rounded representation."""
    try:
        full_value = float(full_precision)
        serialized_value = float(serialized)
    except (TypeError, ValueError):
        return False
    return (
        digits >= 0
        and math.isfinite(full_value)
        and math.isfinite(serialized_value)
        and serialized_value == round(full_value, digits)
    )


def atomic_text(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(target)


def atomic_json(path: str | Path, value: Any) -> None:
    atomic_text(
        path,
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )


def read_tsv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: str | Path, fields: Iterable[str], rows: Iterable[dict]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(fields), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"expected exactly one {old!r}, observed {count}")
    return text.replace(old, new)


def assignment_value(text: str, name: str) -> str:
    matches = re.findall(rf"(?m)^{re.escape(name)}\s*=\s*(.+)$", text)
    if len(matches) != 1:
        raise ValueError(
            f"expected one top-level assignment for {name}, got {len(matches)}"
        )
    return matches[0].strip()


def replace_assignment(text: str, name: str, value: object) -> str:
    if name not in ASSIGNMENT_ALLOWLIST:
        raise ValueError(f"assignment is not transform-allowlisted: {name}")
    pattern = re.compile(rf"(?m)^{re.escape(name)}\s*=\s*.+$")
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError(
            f"expected one top-level assignment for {name}, got {len(matches)}"
        )
    replacement = f"{name} = {value}"
    return text[: matches[0].start()] + replacement + text[matches[0].end() :]


@dataclass(frozen=True)
class SourceConfiguration:
    method: str
    depth: int = 2
    width: int = 128
    heads: int = 4
    batch_size: int = 256
    pad_loss_weight: float = 1.0
    loophole_rate: float = 0.9
    optimizer_kind: str = "adamw"
    learning_rate: float = 3e-4
    schedule: str = "cosine"
    schedule_horizon: int = 100_000
    exact_anchor: bool = False
    muon_ns_steps: int = 5

    def validate(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method: {self.method}")
        if self.depth not in (2, 4) or self.width not in (128, 256, 512):
            raise ValueError("architecture lies outside the audited campaign grid")
        if self.heads <= 0 or self.width % self.heads:
            raise ValueError("width must be divisible by a positive head count")
        if self.batch_size not in BATCHES:
            raise ValueError("batch size lies outside the audited campaign grid")
        if self.pad_loss_weight not in (0.0, 0.3, 1.0):
            raise ValueError("PAD loss weight lies outside the audited campaign grid")
        if self.loophole_rate not in (0.0, 0.5, 0.9):
            raise ValueError("Loopholing rate lies outside the audited campaign grid")
        if self.method == "plain" and self.loophole_rate != 0.0:
            raise ValueError("plain DLMS must use the not-applicable rate 0")
        if self.optimizer_kind not in ("adamw", "capturable_nadam", "native_muon"):
            raise ValueError("optimizer is not audited")
        if self.schedule not in ("constant", "cosine", "wsd"):
            raise ValueError("schedule is not audited")
        if self.schedule_horizon < 31:
            raise ValueError("schedule horizon must exceed warmup")
        if not 0 < self.learning_rate < 0.01:
            raise ValueError("learning rate lies outside the safe campaign range")
        if self.exact_anchor:
            expected = SourceConfiguration(
                method=self.method,
                depth=4,
                width=256,
                heads=4,
                batch_size=256,
                pad_loss_weight=1.0,
                loophole_rate=0.9 if self.method == "loopholing" else 0.0,
                optimizer_kind="adamw",
                learning_rate=3e-4,
                schedule="cosine",
                schedule_horizon=100_000,
                exact_anchor=True,
            )
            if self != expected:
                raise ValueError(
                    "exact anchor configuration differs from current defaults"
                )


OPTIMIZER_IMPLEMENTATION = r'''
class CampaignNAdam(torch.optim.NAdam):
    """NAdam with lossless capturable scalar-state restoration for bf16 parameters."""
    def load_state_dict(self, state_dict):
        # torch.optim.Optimizer casts every non-``step`` floating state tensor to
        # parameter dtype. Capturable NAdam deliberately creates ``mu_product``
        # as float32 even for bf16 parameters, so the inherited loader otherwise
        # rounds this scalar to bf16. Preserve and restore that state exactly.
        saved_mu_products = []
        for saved_group, active_group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            for saved_id, parameter in zip(saved_group["params"], active_group["params"], strict=True):
                value = state_dict["state"].get(saved_id, {}).get("mu_product")
                if torch.is_tensor(value):
                    saved_mu_products.append((parameter, value.detach().clone()))
        super().load_state_dict(state_dict)
        for parameter, value in saved_mu_products:
            self.state[parameter]["mu_product"] = value.to(device=parameter.device, dtype=torch.float32)

class CampaignHybridOptimizer(torch.optim.Optimizer):
    """Scheduler-visible facade over disjoint native Muon and AdamW children."""
    def __init__(self, optimizers):
        self.optimizers = list(optimizers)
        self.param_groups = [g for child in self.optimizers for g in child.param_groups]
        self.state = {}
        self.defaults = {}
        self._step_count = 0
    def zero_grad(self, set_to_none=True):
        for child in self.optimizers: child.zero_grad(set_to_none=set_to_none)
    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None: raise ValueError("hybrid optimizer forbids closures")
        for child in self.optimizers: child.step()
        self._step_count += 1
    def state_dict(self):
        return {"schema_version": 1, "children": [c.state_dict() for c in self.optimizers]}
    def load_state_dict(self, state_dict):
        if state_dict.get("schema_version") != 1: raise ValueError("hybrid state schema differs")
        children = state_dict.get("children")
        if not isinstance(children, list) or len(children) != len(self.optimizers):
            raise ValueError("hybrid child state coverage differs")
        for child, state in zip(self.optimizers, children, strict=True): child.load_state_dict(state)
        self.param_groups = [g for child in self.optimizers for g in child.param_groups]

def campaign_optimizer_parameter_groups(model):
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    excluded_suffixes = ("vocab_embed.embedding", "output_layer.linear.weight")
    muon_named = [
        (name, parameter) for name, parameter in named
        if parameter.ndim == 2 and not name.endswith(excluded_suffixes)
    ]
    muon_ids = {id(parameter) for _, parameter in muon_named}
    fallback_named = [(name, parameter) for name, parameter in named if id(parameter) not in muon_ids]
    flattened = [parameter for _, parameter in (*muon_named, *fallback_named)]
    if len(flattened) != len(named) or len({id(p) for p in flattened}) != len(named):
        raise ValueError("generic Muon grouping is not complete and disjoint")
    if not muon_named or not fallback_named:
        raise ValueError("generic Muon grouping produced an empty child")
    return muon_named, fallback_named

def build_optimizer(model, spec: OptimizerSpec):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    cuda = spec.device_type == "cuda"
    if OPTIMIZER_KIND == "capturable_nadam":
        optimizer = CampaignNAdam(
            parameters, lr=LEARNING_RATE, betas=BETAS, eps=ADAM_EPS,
            weight_decay=WEIGHT_DECAY, momentum_decay=0.004,
            decoupled_weight_decay=True, capturable=cuda, foreach=cuda,
        )
    elif OPTIMIZER_KIND == "native_muon":
        muon_named, fallback_named = campaign_optimizer_parameter_groups(model)
        muon = torch.optim.Muon(
            [parameter for _, parameter in muon_named], lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY, momentum=0.95, nesterov=True,
            ns_steps=MUON_NS_STEPS, adjust_lr_fn="match_rms_adamw",
        )
        fallback = torch.optim.AdamW(
            [parameter for _, parameter in fallback_named], lr=LEARNING_RATE,
            betas=BETAS, eps=ADAM_EPS, weight_decay=WEIGHT_DECAY,
            capturable=cuda, fused=cuda,
        )
        optimizer = CampaignHybridOptimizer([muon, fallback])
    else:
        raise ValueError(f"advanced optimizer kind is not implemented: {OPTIMIZER_KIND!r}")
    return OptimizerBundle(
        optimizer=optimizer,
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor),
    )
'''.strip()


def _replace_optimizer(text: str, kind: str, muon_ns_steps: int) -> str:
    if kind == "adamw":
        return text
    marker = 'IMPLEMENTATION = "'
    position = text.index(marker)
    line_end = text.index("\n", position)
    constants = f'\nOPTIMIZER_KIND = "{kind}"\nMUON_NS_STEPS = {muon_ns_steps}'
    text = text[:line_end] + constants + text[line_end:]
    start = text.index("def build_optimizer(model, spec: OptimizerSpec):")
    end = text.index("\n\nSUBMISSION = Submission(", start)
    return text[:start] + OPTIMIZER_IMPLEMENTATION + text[end:]


def transform_source(base: str, configuration: SourceConfiguration) -> tuple[str, dict]:
    """Apply only prespecified constants and the audited optimizer replacement."""
    configuration.validate()
    expected_impl = IMPLEMENTATION[configuration.method]
    if assignment_value(base, "ENDPOINT") != '"p1"':
        raise ValueError("base source is not endpoint p1")
    if assignment_value(base, "IMPLEMENTATION") != json.dumps(expected_impl):
        raise ValueError("base implementation identity differs")
    expected_hash = SOURCE_SHA256[configuration.method]
    observed_hash = sha256_bytes(base.encode())
    if observed_hash != expected_hash:
        raise ValueError(
            f"{configuration.method} source hash changed: {observed_hash} != {expected_hash}"
        )
    if configuration.exact_anchor:
        ast.parse(base)
        return base, {
            "schema_version": 1,
            "method": configuration.method,
            "kind": "byte-exact-current-default-anchor",
            "base_sha256": observed_hash,
            "generated_sha256": observed_hash,
            "changed_assignments": {},
            "optimizer_replaced": False,
            "configuration": asdict(configuration),
        }

    values: dict[str, object] = {
        "D_MODEL": configuration.width,
        "NUM_BLOCKS": configuration.depth,
        "NUM_HEADS": configuration.heads,
        "TRAIN_BATCH_SIZE": configuration.batch_size,
        "PAD_LOSS_WEIGHT": repr(configuration.pad_loss_weight),
        "LEARNING_RATE": repr(configuration.learning_rate),
        "LR_SCHEDULE": repr(configuration.schedule),
        "SCHEDULER_TOTAL_STEPS": configuration.schedule_horizon,
    }
    if configuration.method == "loopholing":
        values["LOOPHOLE_SELF_COND_RATE"] = repr(configuration.loophole_rate)
    text = base
    changed: dict[str, dict[str, str]] = {}
    for name, value in values.items():
        old = assignment_value(text, name)
        new = str(value)
        text = replace_assignment(text, name, new)
        if old != new:
            changed[name] = {"before": old, "after": new}
    text = _replace_optimizer(
        text, configuration.optimizer_kind, configuration.muon_ns_steps
    )
    ast.parse(text)
    if len(text.encode()) > 256 * 1024:
        raise ValueError("generated source exceeds official size limit")
    for required in (
        'ENDPOINT = "p1"',
        f'IMPLEMENTATION = "{expected_impl}"',
        "DeferredTrainingObjective",
        "return _compute_training_objective(self, labels, valid_mask)",
    ):
        if required not in text:
            raise ValueError(f"generated source lost required contract: {required}")
    if configuration.method == "plain" and "LOOPHOLE_SELF_COND_RATE" in text:
        raise ValueError("plain generated source gained a Loopholing rate")
    attestation = {
        "schema_version": 1,
        "method": configuration.method,
        "kind": "audited-configured-variant",
        "base_sha256": observed_hash,
        "generated_sha256": sha256_bytes(text.encode()),
        "changed_assignments": changed,
        "assignment_allowlist": sorted(ASSIGNMENT_ALLOWLIST),
        "optimizer_replaced": configuration.optimizer_kind != "adamw",
        "optimizer_replacement_sha256": (
            sha256_bytes(OPTIMIZER_IMPLEMENTATION.encode())
            if configuration.optimizer_kind != "adamw"
            else None
        ),
        "plain_rng_alignment": "telemetry-wrapper-post-objective-unused-scalar-draw",
        "configuration": asdict(configuration),
    }
    return text, attestation


def validate_train_only_root(data_root: str | Path) -> dict:
    root = Path(data_root)
    files = sorted(path.name for path in root.iterdir() if path.is_file())
    expected = ["dataset_config.json", "train.jsonl", "train_probe.jsonl"]
    if files != expected:
        raise ValueError(f"runtime split isolation failed: {files} != {expected}")
    train = (root / "train.jsonl").read_bytes().splitlines(keepends=True)
    probe = (root / "train_probe.jsonl").read_bytes()
    if len(train) != TRAIN_EXAMPLES:
        raise ValueError("runtime train count changed")
    if probe != b"".join(train[:TRAIN_PROBE_EXAMPLES]):
        raise ValueError("train probe is not the first 32 physical train records")
    return {
        "status": "sealed-train-only",
        "files": files,
        "train_examples": len(train),
        "train_probe_examples": len(probe.splitlines()),
        "id_present": False,
        "ood_present": False,
        "file_sha256": {name: sha256(root / name) for name in files},
    }


def task_fields() -> tuple[str, ...]:
    return (
        "run_id",
        "stage",
        "config_id",
        "pair_id",
        "method",
        "role",
        "seed",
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
        "manifest",
        "grid_order",
    )
