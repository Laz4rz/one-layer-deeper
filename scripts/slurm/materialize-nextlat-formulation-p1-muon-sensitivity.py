#!/usr/bin/env python3
"""Materialize, but never launch, the allowed post-Stage-2A Muon sensitivity."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path

SEEDS = (827, 829)
VARIANTS = ("nextlat-full", "nextlat-zero")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_name(f".{path.name}.tmp")
    t.write_text(text)
    t.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(
        path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


HYBRID = '''from torch.optim.optimizer import Optimizer as TorchOptimizer

class HybridOptimizer(TorchOptimizer):
    """Scheduler-visible facade over disjoint native Muon and AdamW children."""
    def __init__(self, optimizers):
        self.optimizers = list(optimizers)
        if not self.optimizers:
            raise ValueError("HybridOptimizer requires at least one child")
        self.param_groups = [group for optimizer in self.optimizers for group in optimizer.param_groups]
        self.state = {}
        self.defaults = {}
        self._step_count = 0
    def zero_grad(self, set_to_none=True):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)
    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("HybridOptimizer does not support closures")
        for optimizer in self.optimizers:
            optimizer.step()
        self._step_count += 1
    def state_dict(self):
        return {"schema_version": 1, "children": [optimizer.state_dict() for optimizer in self.optimizers]}
    def load_state_dict(self, state_dict):
        children = state_dict.get("children")
        if state_dict.get("schema_version") != 1 or not isinstance(children, list) or len(children) != len(self.optimizers):
            raise ValueError("HybridOptimizer child-state coverage differs")
        for optimizer, child in zip(self.optimizers, children, strict=True):
            optimizer.load_state_dict(child)
        self.param_groups = [group for optimizer in self.optimizers for group in optimizer.param_groups]


def build_optimizer(model, spec: OptimizerSpec):
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    excluded_matrices = {"backbone.vocab_embed.embedding", "backbone.output_layer.linear.weight"}
    muon_named = [(name, parameter) for name, parameter in named if parameter.ndim == 2 and name not in excluded_matrices]
    muon_ids = {id(parameter) for _, parameter in muon_named}
    fallback_named = [(name, parameter) for name, parameter in named if id(parameter) not in muon_ids]
    if not muon_named or not fallback_named or len(muon_named) + len(fallback_named) != len(named):
        raise ValueError("exact disjoint Muon/fallback coverage failed")
    common = {"lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY}
    muon = torch.optim.Muon(
        [parameter for _, parameter in muon_named], momentum=0.95, nesterov=True,
        ns_steps=MUON_NS_STEPS, adjust_lr_fn="match_rms_adamw", **common,
    )
    cuda = spec.device_type == "cuda"
    fallback = torch.optim.AdamW(
        [parameter for _, parameter in fallback_named], betas=OPTIMIZER_BETAS,
        eps=ADAM_EPS, capturable=cuda, fused=cuda, **common,
    )
    optimizer = HybridOptimizer([muon, fallback])
    return OptimizerBundle(optimizer=optimizer, scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor))
'''


def transform(text: str) -> str:
    text = text.replace("WEIGHT_DECAY = 0.03", "WEIGHT_DECAY = 0.015", 1)
    old = 'OPTIMIZER_VARIANT = "A1_fused_adamw"'
    new = 'OPTIMIZER_VARIANT = "M1_hybrid_muon_adamw"\nOPTIMIZER_KIND = "muon"\nOPTIMIZER_BETAS = (0.9, 0.98)\nMUON_NS_STEPS = 3'
    if text.count(old) != 1:
        raise ValueError("AdamW source optimizer identity changed")
    text = text.replace(old, new)
    start = text.index("def build_optimizer(model, spec: OptimizerSpec):")
    end = text.index("\nSUBMISSION = Submission(", start)
    text = text[:start] + HYBRID + text[end:]
    ast.parse(text)
    for fragment in (
        "torch.optim.Muon(",
        'adjust_lr_fn="match_rms_adamw"',
        "MUON_NS_STEPS = 3",
        "WEIGHT_DECAY = 0.015",
        "HybridOptimizer([muon, fallback])",
    ):
        if fragment not in text:
            raise ValueError(f"Muon source missing {fragment}")
    return text


def materialize(root: Path) -> dict:
    analysis_path = root / "analysis/formulation-stage2a-selection.json"
    analysis = json.loads(analysis_path.read_text())
    if not (
        analysis.get("status") == "completed"
        and analysis.get("selection_status") == "advance"
        and 1 <= analysis.get("advanced_count", 0) <= 2
        and analysis.get("muon_sensitivity_materialization_eligible") is True
        and analysis.get("muon_sensitivity_job_launched") is False
        and analysis.get("confirmation_examples_accessed") == 0
        and analysis.get("ood_examples_accessed") == 0
    ):
        raise ValueError("Stage 2A did not authorize Muon sensitivity materialization")
    spec = json.loads((root / "configs/prespecification.json").read_text())
    policy = spec["muon_sensitivity"]
    if not (
        policy.get("materialize_if_any_adamw_formulation_passes") is True
        and policy.get("launch") is False
        and tuple(policy.get("seeds", [])) == SEEDS
    ):
        raise ValueError("Muon sensitivity policy changed")
    with (root / "configs/stage2a-tasks.tsv").open(newline="") as h:
        parent_tasks = list(csv.DictReader(h, delimiter="\t"))
    successor = root / "successors/muon-sensitivity"
    sources = {}
    source_attestation = {}
    for selected in analysis["advanced"]:
        fid = selected["formulation_id"]
        source_attestation[fid] = {}
        for variant in VARIANTS:
            parent = next(
                t
                for t in parent_tasks
                if t["formulation_id"] == fid and t["variant"] == variant
            )
            source = root / parent["source"]
            transformed = transform(source.read_text())
            short = "full" if variant == "nextlat-full" else "zero"
            rel = f"submissions/{fid.lower()}-muon-{short}.py"
            atomic_text(successor / rel, transformed)
            sources[(fid, variant)] = rel
            source_attestation[fid][variant] = {
                "adamw_source": parent["source"],
                "adamw_sha256": sha256(source),
                "muon_source": rel,
                "muon_sha256": sha256(successor / rel),
            }
        full = (successor / sources[(fid, "nextlat-full")]).read_text().splitlines()
        zero = (successor / sources[(fid, "nextlat-zero")]).read_text().splitlines()
        differences = [(a, b) for a, b in zip(zero, full, strict=True) if a != b]
        if (
            len(differences) != 2
            or differences[0]
            != ("LATENT_LOSS_WEIGHT = 0.0", "LATENT_LOSS_WEIGHT = 0.1")
            or differences[1][0] != "DECODER_KL_WEIGHT = 0.0"
        ):
            raise ValueError(f"{fid}: Muon pair differs beyond treatment")
    manifests = {}
    for seed in SEEDS:
        parent_manifest = root / next(
            t["manifest"] for t in parent_tasks if int(t["seed"]) == seed
        )
        rel = f"manifests/h100_easy_e1-development-seed{seed}.json"
        atomic_text(successor / rel, parent_manifest.read_text())
        manifests[seed] = rel
    fields = (
        "run_id",
        "formulation_id",
        "stage2a_rank",
        "seed",
        "variant",
        "pair_id",
        "optimizer_kind",
        "learning_rate",
        "momentum",
        "weight_decay",
        "ns_steps",
        "source",
        "manifest",
        "grid_order",
    )
    rows = []
    for selected in analysis["advanced"]:
        fid = selected["formulation_id"]
        for seed in SEEDS:
            for variant in VARIANTS:
                short = "full" if variant == "nextlat-full" else "zero"
                rows.append(
                    {
                        "run_id": f"nfmu-{fid.lower()}-{short}-seed{seed}",
                        "formulation_id": fid,
                        "stage2a_rank": str(selected["selection_rank"]),
                        "seed": str(seed),
                        "variant": variant,
                        "pair_id": f"{fid.lower()}-seed{seed}",
                        "optimizer_kind": "hybrid_muon_adamw",
                        "learning_rate": "0.0006",
                        "momentum": "0.95",
                        "weight_decay": "0.015",
                        "ns_steps": "3",
                        "source": sources[(fid, variant)],
                        "manifest": manifests[seed],
                        "grid_order": str(len(rows)),
                    }
                )
    tasks = successor / "configs/muon-sensitivity-tasks.tsv"
    tasks.parent.mkdir(parents=True, exist_ok=True)
    with tasks.open("w", newline="") as h:
        w = csv.DictWriter(h, fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    result = {
        "schema_version": 1,
        "stage": "formulation-muon-sensitivity",
        "materialization_status": "materialized-not-launched",
        "authorized_by_stage2a_analysis_sha256": sha256(analysis_path),
        "formulation_ids": [x["formulation_id"] for x in analysis["advanced"]],
        "seeds": list(SEEDS),
        "paired_full_zero": True,
        "task_count": len(rows),
        "pair_count": len(rows) // 2,
        "standalone_source_count": 2 * len(analysis["advanced"]),
        "source_attestation": source_attestation,
        "tasks_sha256": sha256(tasks),
        "optimizer_policy": policy,
        "launch_authorized": False,
        "launch_command_present": False,
        "job_launched": False,
        "confirmation_materialized": False,
        "ood_materialized": False,
        "hosted_submission": False,
    }
    atomic_json(successor / "configs/muon-sensitivity-graph.json", result)
    files = sorted(
        p
        for p in successor.rglob("*")
        if p.is_file() and p.name != "immutable-sha256.txt"
    )
    lines = [f"{sha256(p)}  {p.relative_to(successor)}" for p in files]
    atomic_text(successor / "immutable-sha256.txt", "\n".join(lines) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    materialize(Path(p.parse_args().run_root).resolve())


if __name__ == "__main__":
    main()
