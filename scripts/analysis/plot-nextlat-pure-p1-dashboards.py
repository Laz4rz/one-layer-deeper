#!/usr/bin/env python3
"""Extend the audited wide-sweep suite with outcome-first hyperparameter dashboards.

This is deliberately separate from the narrative conference generator. It reuses
that generator's closed 56-input manifest and schema/coverage validators, renders
only dashboard_* artifacts, then transactionally replaces the recognized suite.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from PIL import Image

DATE = "20260808"
SCRIPT = Path(__file__).resolve()
REPO_DEFAULT = SCRIPT.parents[2]
FSX_DEFAULT = Path(os.environ.get("ONE_LAYER_DEEPER_RUNS", "/fsx/mikolaj/runs/one-layer-deeper"))
OUTPUT_DEFAULT = Path(f"docs/experiments/figures/nextlat-pure-p1-wide-sweeps-{DATE}")
CONFERENCE_PATH = SCRIPT.with_name("plot-nextlat-pure-p1-conference.py")
_spec = importlib.util.spec_from_file_location("wide_sweep_conference", CONFERENCE_PATH)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"cannot import {CONFERENCE_PATH}")
conference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conference)

INK = "#202124"
GRAY = "#6B7280"
GRID = "#E5E7EB"
BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#D55E00"
GOLD = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
FORMULATION_ROWS = 36
FORMULATION_Y_LIMITS = (FORMULATION_ROWS - 0.5, -0.5)
SEQ_BLUE = LinearSegmentedColormap.from_list("dashboard_blue", ["#F7FBFF", "#B9DDF3", BLUE])
SEQ_ORANGE = LinearSegmentedColormap.from_list("dashboard_orange", ["#FFF8F2", "#F4C5AD", ORANGE])
SEQ_GREEN = LinearSegmentedColormap.from_list("dashboard_green", ["#F5FBF8", "#B9E2D2", GREEN])
DIVERGE = LinearSegmentedColormap.from_list("dashboard_diverge", [BLUE, "#F7F7F7", ORANGE])

DASHBOARD_STEMS = [
    "dashboard_01_initial_p1_size_lr",
    "dashboard_02_initial_p0_size_lr",
    "dashboard_03_wide_p1_factors",
    "dashboard_04_optimizer_kl",
    "dashboard_05_batch_lr",
    "dashboard_06_formulation",
    "dashboard_07_pure_vs_loopholing",
    "dashboard_08_top_configurations",
]
DASHBOARD_TSV = [
    "dashboard_01_initial_p1_size_lr.tsv",
    "dashboard_02_initial_p0_size_lr.tsv",
    "dashboard_03_wide_p1_factors.tsv",
    "dashboard_04_optimizer_kl_development.tsv",
    "dashboard_04_optimizer_kl_confirmation.tsv",
    "dashboard_05_batch_lr.tsv",
    "dashboard_06_formulation.tsv",
    "dashboard_07_pure_vs_loopholing.tsv",
    "dashboard_08_top_p0.tsv",
    "dashboard_08_top_p1_nextlat.tsv",
    "dashboard_08_top_pure_p1.tsv",
    "dashboard_08_top_loopholing.tsv",
]
DASHBOARD_NAMES = {f"{stem}.{ext}" for stem in DASHBOARD_STEMS for ext in ("pdf", "svg", "png")} | set(DASHBOARD_TSV)
BASE_NAMES = set(conference.EXPECTED_OUTPUT_NAMES)
ALL_NAMES = BASE_NAMES | DASHBOARD_NAMES

SIZE_CONFIG = {
    "b2d128h4": (2, 128, 4), "b3d192h6": (3, 192, 6),
    "b4d256h4": (4, 256, 4), "b4d512h8": (4, 512, 8),
}
WIDE_SIZE = {
    "M": {"blocks": 3, "width": 192, "heads": 6, "anchor_lr": 0.001},
    "D": {"blocks": 4, "width": 256, "heads": 4, "anchor_lr": 0.001},
    "L": {"blocks": 4, "width": 512, "heads": 8, "anchor_lr": 0.0003},
}
WIDE_BUDGET_HORIZON = {
    ("M", 128): 881, ("M", 256): 557, ("M", 512): 439,
    ("D", 128): 809, ("D", 256): 547, ("D", 512): 389,
    ("L", 128): 846, ("L", 256): 555, ("L", 512): 422,
}
WIDE_WEIGHT = {
    "W01": (0.01, 0.01), "W03": (0.03, 0.03), "W10": (0.1, 0.1), "W30": (0.3, 0.3),
    "WL10": (0.1, 0.0), "WK10": (0.0, 0.1), "WB10": (0.1, 0.03), "WB30": (0.3, 0.1),
}
WIDE_SYSTEM = {
    "S0": ("anchor", 256, 0.98, "adamw", "legacy_cosine"),
    "S1": ("low_lr", 256, 0.98, "adamw", "legacy_cosine"),
    "S2": ("high_lr", 256, 0.98, "adamw", "legacy_cosine"),
    "S3": ("batch128", 128, 0.98, "adamw", "legacy_cosine"),
    "S4": ("batch512", 512, 0.98, "adamw", "legacy_cosine"),
    "S5": ("beta2_095", 256, 0.95, "adamw", "legacy_cosine"),
    "S6": ("beta2_0999", 256, 0.999, "adamw", "legacy_cosine"),
    "S7": ("transition_lr3x", 256, 0.98, "adamw_transition_lr3x", "legacy_cosine"),
    "S8": ("constant", 256, 0.98, "adamw", "constant"),
    "S9": ("budget_cosine", 256, 0.98, "adamw", "budget_cosine"),
    "S10": ("budget_wsd", 256, 0.98, "adamw", "budget_wsd"),
}
WIDE_REMEDY = {
    "R0": ("immediate", 1.0), "R1": ("delayed_100_250", 1.0),
    "R2": ("linear_1_250", 1.0), "R3": ("immediate", 0.1),
    "R4": ("immediate", 0.0), "R5": ("delayed_100_250", 0.1),
}
OPT_CONFIG = {
    "A1": {"optimizer": "AdamW", "family": "fused_adamw", "lr": 0.0006, "betas": "0.9,0.98", "weight_decay": 0.03, "schedule": "budget_cosine"},
    "M1": {"optimizer": "Muon", "family": "muon", "lr": 0.0006, "betas": "0.9,0.98", "weight_decay": 0.015, "ns_steps": 3, "schedule": "budget_cosine"},
    "L1": {"optimizer": "Lion", "family": "lion", "lr": 0.0001, "betas": "0.9,0.99", "weight_decay": 0.09, "schedule": "budget_cosine"},
    "R0": {"optimizer": "RAdam", "family": "radam", "lr": 0.0003, "betas": "0.9,0.98", "weight_decay": 0.03, "schedule": "budget_cosine"},
    "E0": {"optimizer": "AdEMAMix", "family": "ademamix", "lr": 0.0003, "betas": "0.9,0.98", "weight_decay": 0.03, "beta3": 0.9999, "alpha": 2.0, "optimizer_warmup": 250, "schedule": "budget_cosine"},
    "S2": {"optimizer": "Schedule-Free", "family": "schedule_free_adamw", "lr": 0.001, "betas": "0.9,0.98", "weight_decay": 0.009, "optimizer_warmup": 30, "schedule": "schedule_free"},
    "F1": {"optimizer": "Adafactor", "family": "device_safe_adafactor", "lr": 0.01, "weight_decay": 0.009, "beta2_decay": -0.8, "schedule": "budget_cosine"},
    "N1": {"optimizer": "NAdam", "family": "capturable_nadam", "lr": 0.0006, "betas": "0.9,0.98", "weight_decay": 0.015, "momentum_decay": 0.004, "schedule": "budget_cosine"},
    "U1": {"optimizer": "Muon", "family": "native_muon", "lr": 0.002, "betas": "0.9,0.98", "weight_decay": 0.0045, "ns_steps": 3, "schedule": "budget_cosine"},
}
DLMS_SYSTEM = {
    "b128-a-budget-cosine": {"batch_size": 128, "optimizer": "AdamW", "lr": 0.003, "schedule": "budget_cosine", "weight_decay": 0.03, "betas": "0.9,0.98"},
    "b64-a-budget-cosine": {"batch_size": 64, "optimizer": "AdamW", "lr": 0.003, "schedule": "budget_cosine", "weight_decay": 0.03, "betas": "0.9,0.98"},
    "b64-m-0010": {"batch_size": 64, "optimizer": "Muon", "lr": 0.001, "schedule": "constant", "weight_decay": 0.03, "betas": "0.9,0.98", "ns_steps": 5},
    "b64-n-0006": {"batch_size": 64, "optimizer": "NAdam", "lr": 0.0006, "schedule": "constant", "weight_decay": 0.03, "betas": "0.9,0.98", "momentum_decay": 0.004},
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsx-root", type=Path, default=FSX_DEFAULT)
    parser.add_argument("--repo-root", type=Path, default=REPO_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--force", action="store_true", help="replace the recognized existing figure suite")
    parser.add_argument("--verify-only", action="store_true", help="validate pinned sources and existing checksums without writing")
    return parser.parse_args()


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.0, "axes.titlesize": 9.0,
        "axes.labelsize": 8.0, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0, "figure.titlesize": 13.0, "axes.edgecolor": "#9CA3AF",
        "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": "#374151",
        "ytick.color": "#374151", "grid.color": GRID, "grid.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "nextlat-wide-dashboard-20260808", "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def title(fig: plt.Figure, heading: str, subtitle: str) -> None:
    fig.suptitle(heading, x=0.02, y=0.992, ha="left", va="top", weight="bold")
    fig.text(0.02, 0.965, subtitle, ha="left", va="top", fontsize=8.0, color=GRAY)


def mean(values: Sequence[float]) -> float:
    return statistics.mean(values)


def fmt_value(value: float, fmt: str) -> str:
    return format(float(value), fmt)


def matrix_axis(
    ax: plt.Axes,
    values: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    heading: str,
    fmt: str,
    *,
    kind: str = "sequential",
    text: np.ndarray | None = None,
    rotate: int = 0,
) -> None:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    require(finite.size > 0, f"empty matrix {heading}")
    if kind == "diverging":
        lim = max(abs(float(finite.min())), abs(float(finite.max())), 1e-9)
        norm: Normalize = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        cmap = DIVERGE
    else:
        low, high = float(finite.min()), float(finite.max())
        if math.isclose(low, high):
            high = low + 1.0
        norm = Normalize(vmin=low, vmax=high)
        cmap = {"sequential": SEQ_BLUE, "loss": SEQ_ORANGE, "speed": SEQ_GREEN}[kind]
    ax.imshow(arr, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=rotate, ha="right" if rotate else "center")
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_title(heading, loc="left", weight="bold", pad=5)
    labels = text if text is not None else np.array([[fmt_value(x, fmt) if np.isfinite(x) else "—" for x in row] for row in arr], dtype=object)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if not np.isfinite(arr[i, j]):
                continue
            rgba = cmap(norm(arr[i, j]))
            luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
            ax.text(j, i, str(labels[i, j]), ha="center", va="center", fontsize=7.0, color="white" if luminance < .52 else INK)
    ax.tick_params(length=0)


def validate_figure(fig: plt.Figure, stem: str) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [x for x in fig.findobj(matplotlib.text.Text) if x.get_visible() and x.get_text().strip() and (x.axes is None or x.axes.axison)]
    small = [(x.get_text()[:50], x.get_fontsize()) for x in texts if x.get_fontsize() < 7.0 - 1e-9]
    require(not small, f"{stem}: text below 7 pt: {small[:5]}")
    canvas = fig.bbox
    clipped = []
    for item in texts:
        box = item.get_window_extent(renderer=renderer)
        if box.width and box.height and (box.x0 < canvas.x0 + .5 or box.y0 < canvas.y0 + .5 or box.x1 > canvas.x1 - .5 or box.y1 > canvas.y1 - .5):
            clipped.append(item.get_text()[:60])
    require(not clipped, f"{stem}: text outside canvas: {clipped[:8]}")


def save_figure(fig: plt.Figure, out: Path, stem: str) -> None:
    validate_figure(fig, stem)
    for ext in ("pdf", "svg", "png"):
        path = out / f"{stem}.{ext}"
        if ext == "pdf":
            fig.savefig(path, metadata={"Creator": SCRIPT.name, "CreationDate": None, "ModDate": None})
        elif ext == "svg":
            fig.savefig(path, metadata={"Creator": SCRIPT.name, "Date": None})
        else:
            fig.savefig(path, dpi=400, metadata={"Software": SCRIPT.name})
    plt.close(fig)


def write_tsv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    require(bool(rows), f"empty TSV {path.name}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True, separators=(",", ":")) if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})


def load_all(args: argparse.Namespace) -> tuple[Any, list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    src = conference.Sources(args.fsx_root, args.repo_root)
    src.load_verified()
    screen, _reps, _traces, _controls = conference.endpoint_data(src)
    ext = conference.extended_data(src)
    dlms = conference.dlms_data(src)
    conference.inference_data(src)
    src.assert_complete_manifest()
    return src, screen, ext, dlms


def endpoint_rows(src: Any, screen: list[dict[str, Any]], endpoint: str) -> list[dict[str, Any]]:
    raw = conference.read_tsv(src.roots[endpoint] / "results/campaign-runs.tsv", conference.RUN_TSV_FIELDS)
    by_pair = {(r["pair_id"], r["variant"]): r for r in raw if r["role"] == "screen"}
    summary = {r["pair_id"]: r for r in screen if r["endpoint"] == endpoint}
    rows = []
    for size in conference.SIZES:
        blocks, width, heads = SIZE_CONFIG[size]
        for lr in conference.LRS:
            pair_id = f"{size}-lr{lr.replace('-', 'm').replace('e', 'e')}"
            # Pair IDs use 3em4/1em3/3em3 rather than scientific punctuation.
            pair_id = next(key for key in summary if summary[key]["size_id"] == size and summary[key]["learning_rate"] == lr)
            full, zero = by_pair[(pair_id, "nextlat-full")], by_pair[(pair_id, "nextlat-zero")]
            s = summary[pair_id]
            rows.append({
                "endpoint": endpoint, "stage": "initial_screen", "pair_id": pair_id, "config_label": f"{size} · lr={lr}",
                "seed": 74, "blocks": blocks, "width": width, "heads": heads, "learning_rate": lr,
                "optimizer": "AdamW", "optimizer_betas": "0.9,0.98", "weight_decay": 0.03, "optimizer_epsilon": 1e-6,
                "train_batch_size": 256, "evaluation_batch_size": 256, "warmup_steps": 30, "warmup_initial_lr": 1e-6,
                "lr_schedule": "legacy_cosine", "lr_min_factor": 0.1, "scheduler_horizon": 100000, "maximum_steps": 100000,
                "train_budget_seconds": 60, "mlp_ratio": 4, "canvas_length": 5, "time_conditioning": endpoint == "p1",
                "pad_loss_weight": 1.0, "pad_corruption_rate": 0.5, "inference_sampler": "ancestral",
                "latent_weight_full": 1.0, "kl_weight_full": 1.0,
                "latent_weight_zero": 0.0, "kl_weight_zero": 0.0, "id_denominator": 150, "train_denominator": 600,
                "full_id_correct": s["id_full_correct"], "zero_id_correct": s["id_zero_correct"], "id_correct_delta": s["id_correct_delta"],
                "full_id_accuracy": float(full["test_public_exact"]), "zero_id_accuracy": float(zero["test_public_exact"]),
                "full_train_correct": round(float(full["train_public_exact"]) * 600), "zero_train_correct": round(float(zero["train_public_exact"]) * 600),
                "full_train_accuracy": float(full["train_public_exact"]), "zero_train_accuracy": float(zero["train_public_exact"]),
                "full_diffusion_endpoint": float(full["diffusion_endpoint"]), "zero_diffusion_endpoint": float(zero["diffusion_endpoint"]),
                "diffusion_endpoint_delta": float(full["diffusion_endpoint"]) - float(zero["diffusion_endpoint"]),
                "full_steps": int(full["steps"]), "zero_steps": int(zero["steps"]),
                "full_examples_per_second": float(full["examples_per_second"]), "zero_examples_per_second": float(zero["examples_per_second"]),
                "selected": s["selected"], "evidence_partition": "reused ID test", "source_id": f"{endpoint}_campaign_runs",
            })
    require(len(rows) == 12, f"{endpoint} endpoint rows")
    return rows


def endpoint_dashboard(out: Path, rows: list[dict[str, Any]], endpoint: str, stem: str) -> None:
    write_tsv(out / f"{stem}.tsv", rows)
    lookup = {(r["size_id"] if "size_id" in r else r["pair_id"].split("-lr")[0], r["learning_rate"]): r for r in rows}
    sizes = conference.SIZES
    lrs = conference.LRS
    def mat(field: str) -> np.ndarray:
        return np.array([[float(lookup[(size, lr)][field]) for lr in lrs] for size in sizes])
    def counts(field: str, den: int | None = None, signed: bool = False) -> np.ndarray:
        a = np.empty((len(sizes), len(lrs)), dtype=object)
        for i, size in enumerate(sizes):
            for j, lr in enumerate(lrs):
                value = int(lookup[(size, lr)][field])
                a[i, j] = f"{value:+d}" if signed else (f"{value}/{den}" if den else str(value))
        return a
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.5))
    labels = ["2×128 h4", "3×192 h6", "4×256 h4", "4×512 h8"]
    cols = ["3e−4", "1e−3", "3e−3"]
    matrix_axis(axes[0, 0], mat("full_id_correct"), labels, cols, "Full ID exact", ".0f", text=counts("full_id_correct", 150))
    matrix_axis(axes[0, 1], mat("zero_id_correct"), labels, cols, "Zero ID exact", ".0f", text=counts("zero_id_correct", 150))
    matrix_axis(axes[0, 2], mat("id_correct_delta"), labels, cols, "Delta: full − zero", "+.0f", kind="diverging", text=counts("id_correct_delta", signed=True))
    matrix_axis(axes[0, 3], mat("full_train_correct"), labels, cols, "Full train exact", ".0f", text=counts("full_train_correct", 600))
    matrix_axis(axes[1, 0], mat("full_diffusion_endpoint"), labels, cols, "Full diffusion endpoint", ".3f", kind="loss")
    matrix_axis(axes[1, 1], mat("zero_diffusion_endpoint"), labels, cols, "Zero diffusion endpoint", ".3f", kind="loss")
    matrix_axis(axes[1, 2], mat("full_examples_per_second"), labels, cols, "Full throughput (examples/s)", ".0f", kind="speed")
    matrix_axis(axes[1, 3], mat("zero_examples_per_second"), labels, cols, "Zero throughput (examples/s)", ".0f", kind="speed")
    title(fig, f"Initial {endpoint} size × learning-rate dashboard", "Absolute outcomes; one paired training seed (74) per cell. Full=(latent, KL)=(1,1); zero=(0,0). ID denominator 150; train denominator 600.")
    fig.subplots_adjust(left=.10, right=.985, top=.89, bottom=.08, hspace=.38, wspace=.38)
    save_figure(fig, out, stem)


def wide_system_lr(size_id: str, system_id: str) -> float:
    kind = WIDE_SYSTEM[system_id][0]
    if kind == "low_lr":
        return 0.0001 if size_id == "L" else 0.0003
    if kind == "high_lr":
        return 0.001 if size_id == "L" else 0.003
    return float(WIDE_SIZE[size_id]["anchor_lr"])


def wide_rows(ext: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in ext["wide1"]:
        panel = item["panel"]
        if panel == "weight":
            weight_id, system_id, remedy_id = item["level_id"], "S0", "R0"
        elif panel == "system":
            weight_id, system_id, remedy_id = "WB10", item["level_id"], "R0"
        elif panel == "remedy":
            weight_id, system_id, remedy_id = "WB10", "S0", item["level_id"]
        else:
            weight_id, system_id, remedy_id = "WB10", "S0", "R0"
        latent, kl = WIDE_WEIGHT[weight_id]
        skind, batch, beta2, optimizer, schedule = WIDE_SYSTEM[system_id]
        remedy_schedule, gradient_scale = WIDE_REMEDY[remedy_id]
        size = WIDE_SIZE[item["size_id"]]
        rows.append({
            "stage": "wide_stage1", "panel": panel, "pair_id": item["pair_id"], "level_id": item["level_id"],
            "config_label": f"{item['size_id']}/{weight_id}/{system_id}/{remedy_id}", "size_id": item["size_id"],
            "blocks": size["blocks"], "width": size["width"], "heads": size["heads"], "seed": 509,
            "weight_id": weight_id, "latent_weight": latent, "kl_weight": kl, "system_id": system_id,
            "system_kind": skind, "optimizer": optimizer, "optimizer_betas": f"0.9,{beta2:g}", "weight_decay": 0.03, "optimizer_epsilon": 1e-6,
            "learning_rate": wide_system_lr(item["size_id"], system_id),
            "batch_size": batch, "evaluation_batch_size": 256, "beta2": beta2, "schedule": schedule,
            "warmup_steps": 30, "warmup_initial_lr": 1e-6,
            "scheduler_horizon": WIDE_BUDGET_HORIZON[(item["size_id"], batch)] if schedule in {"budget_cosine", "budget_wsd"} else 100000,
            "budget_horizon": WIDE_BUDGET_HORIZON[(item["size_id"], batch)], "maximum_steps": 100000,
            "train_budget_seconds": 60, "mlp_ratio": 4, "canvas_length": 5, "time_conditioning": True,
            "pad_loss_weight": 1.0, "pad_corruption_rate": 0.5, "inference_sampler": "ancestral", "remedy_id": remedy_id,
            "auxiliary_schedule": remedy_schedule, "auxiliary_gradient_scale": gradient_scale,
            "id_denominator": 150, "full_id_correct": item["test_full_public_correct"], "zero_id_correct": item["test_zero_public_correct"],
            "id_correct_delta": item["test_public_correct_delta"], "full_id_loss": item["test_full_loss"], "zero_id_loss": item["test_zero_loss"],
            "id_loss_delta": item["test_loss_delta"], "diffusion_ratio": item["tail"]["diffusion_ratio"],
            "full_tail_diffusion": item["tail"]["full_diffusion"], "zero_tail_diffusion": item["tail"]["zero_diffusion"],
            "throughput_ratio": item["throughput_ratio"], "eligible": item["eligible"], "evidence_partition": "reused ID test",
            "source_id": "wide_s1_evidence",
        })
    require(len(rows) == 72, "wide Stage-1 rows")
    return rows


def wide_dashboard(out: Path, rows: list[dict[str, Any]]) -> None:
    write_tsv(out / "dashboard_03_wide_p1_factors.tsv", rows)
    panel_levels = {
        "weight": list(WIDE_WEIGHT), "system": [f"S{i}" for i in range(1, 11)], "remedy": [f"R{i}" for i in range(1, 6)],
    }
    metrics = [
        ("full_id_correct", "Full exact /150", ".0f", "sequential"),
        ("zero_id_correct", "Zero exact /150", ".0f", "sequential"),
        ("id_correct_delta", "Δ correct", "+.0f", "diverging"),
        ("full_id_loss", "Full ID loss", ".3f", "loss"),
        ("zero_id_loss", "Zero ID loss", ".3f", "loss"),
        ("diffusion_ratio", "Diffusion F/Z", ".3f", "diverging"),
    ]
    fig = plt.figure(figsize=(15.5, 13.5))
    outer = fig.add_gridspec(3, 1, height_ratios=[8, 10, 5], hspace=.34)
    for pidx, panel_name in enumerate(("weight", "system", "remedy")):
        levels = panel_levels[panel_name]
        sub = outer[pidx].subgridspec(1, 6, wspace=.30)
        lookup = {(r["level_id"], r["size_id"]): r for r in rows if r["panel"] == panel_name}
        require(set(lookup) == {(level, size) for level in levels for size in ("M", "D", "L")}, f"wide {panel_name} coverage")
        if panel_name == "weight":
            ylabels = [f"{level}  lat={WIDE_WEIGHT[level][0]:g}, KL={WIDE_WEIGHT[level][1]:g}" for level in levels]
        elif panel_name == "system":
            ylabels = [f"{level}  {WIDE_SYSTEM[level][0]}" for level in levels]
        else:
            ylabels = [f"{level}  {WIDE_REMEDY[level][0]}, g={WIDE_REMEDY[level][1]:g}" for level in levels]
        for midx, (field, label, fmt, kind) in enumerate(metrics):
            ax = fig.add_subplot(sub[0, midx])
            arr = np.array([[float(lookup[(level, size)][field]) for size in ("M", "D", "L")] for level in levels])
            if field == "diffusion_ratio":
                arr_color = arr - 1
                text = np.array([[format(x, fmt) for x in row] for row in arr], dtype=object)
                matrix_axis(ax, arr_color, ylabels if midx == 0 else [""] * len(levels), ["M\n3×192", "D\n4×256", "L\n4×512"], label, fmt, kind="diverging", text=text)
            else:
                text = None
                if field in {"full_id_correct", "zero_id_correct"}:
                    text = np.array([[f"{int(x)}/150" for x in row] for row in arr], dtype=object)
                matrix_axis(ax, arr, ylabels if midx == 0 else [""] * len(levels), ["M\n3×192", "D\n4×256", "L\n4×512"], label, fmt, kind=kind, text=text)
            if midx == 0:
                ax.set_ylabel(f"{panel_name} level")
    title(fig, "Wide-p1 Stage-1 factor dashboard", "All one-seed (509) weight, system, and remedy pairs by size. Absolute full/zero ID outcomes and losses are not replaced by deltas; diffusion is the full/zero tail ratio.")
    fig.subplots_adjust(left=.17, right=.99, top=.93, bottom=.04)
    save_figure(fig, out, "dashboard_03_wide_p1_factors")


def optimizer_rows(ext: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dev = []
    for decision in ext["minimal_dev"]["configuration_decisions"]:
        cfg = decision["config_id"]
        for pair in decision["seed_pairs"]:
            dev.append({
                "campaign": "minimal", "stage": "development", "partition": "development", "config_id": cfg,
                "cell_id": cfg, "kl_weight": 0.1, "latent_weight": 0.0, **OPT_CONFIG[cfg],
                "architecture": "L/WK10/S9/R2 (4×512 h8)", "batch_size": 256, "seed": pair["seed"], "denominator": 100,
                "full_correct": pair["development_full_correct"], "zero_correct": pair["development_zero_correct"], "correct_delta": pair["development_correct_delta"],
                "full_id_loss": pair["development_full_loss"], "zero_id_loss": pair["development_zero_loss"], "id_loss_delta": pair["development_loss_delta"],
                "diffusion_ratio": pair["tail_diffusion_ratio"], "full_steps_per_second": pair["full_steps_per_second"], "zero_steps_per_second": pair["zero_steps_per_second"],
                "throughput_ratio": pair["throughput_ratio"], "source_id": "minimal_dev",
            })
    for decision in ext["wave_dev"]["cell_decisions"]:
        cfg = decision["config_id"]
        for pair in decision["seed_pairs"]:
            dev.append({
                "campaign": "wave2", "stage": "development", "partition": "development", "config_id": cfg,
                "cell_id": decision["cell_id"], "kl_weight": decision["kl_weight"], "latent_weight": 0.0, **OPT_CONFIG[cfg],
                "architecture": "L/WK10/S9/R2 (4×512 h8)", "batch_size": 256, "seed": pair["seed"], "denominator": 100,
                "full_correct": pair["development_full_correct"], "zero_correct": pair["development_zero_correct"], "correct_delta": pair["development_correct_delta"],
                "full_id_loss": pair["development_full_loss"], "zero_id_loss": pair["development_zero_loss"], "id_loss_delta": pair["development_loss_delta"],
                "full_final_train_loss": pair["full_final_train_loss"], "zero_final_train_loss": pair["zero_final_train_loss"],
                "final_train_loss_ratio": pair["final_train_loss_ratio"], "diffusion_ratio": pair["tail_diffusion_ratio"],
                "full_steps_per_second": pair["full_steps_per_second"], "zero_steps_per_second": pair["zero_steps_per_second"],
                "throughput_ratio": pair["throughput_ratio"], "source_id": "wave_dev",
            })
    confirmation = []
    confirmation_sets = [("minimal", "L1", ext["minimal_conf"]["seed_pairs"], 0.1)]
    confirmation_sets.extend(("wave2", decision["config_id"], decision["seed_pairs"], decision["kl_weight"]) for decision in ext["wave_conf"]["cell_decisions"])
    for campaign, cfg, pairs, kl in confirmation_sets:
        for pair in pairs:
            confirmation.append({
                "campaign": campaign, "stage": "confirmation", "partition": "confirmation", "config_id": cfg,
                "cell_id": pair.get("cell_id", cfg), "kl_weight": kl, "latent_weight": 0.0, **OPT_CONFIG[cfg],
                "architecture": "L/WK10/S9/R2 (4×512 h8)", "batch_size": 256, "seed": pair["seed"], "denominator": 50,
                "full_correct": pair["confirmation_full_correct"], "zero_correct": pair["confirmation_zero_correct"], "correct_delta": pair["confirmation_correct_delta"],
                "full_id_loss": pair["confirmation_full_loss"], "zero_id_loss": pair["confirmation_zero_loss"], "id_loss_delta": pair["confirmation_loss_delta"],
                "full_final_train_loss": pair.get("full_final_train_loss", ""), "zero_final_train_loss": pair.get("zero_final_train_loss", ""),
                "final_train_loss_ratio": pair["final_train_loss_ratio"], "diffusion_ratio": pair["tail_diffusion_ratio"],
                "full_steps_per_second": pair["full_steps_per_second"], "zero_steps_per_second": pair["zero_steps_per_second"],
                "throughput_ratio": pair["throughput_ratio"], "source_id": "minimal_confirmation" if campaign == "minimal" else "wave_confirmation",
            })
    for row in dev + confirmation:
        row["config_label"] = (
            f"{row['cell_id']} | {row['optimizer']} | KL={float(row['kl_weight']):g} | "
            f"lr={float(row['lr']):g} | WD={float(row['weight_decay']):g} | {row['schedule']}"
        )
        row["full_accuracy"] = int(row["full_correct"]) / int(row["denominator"])
        row["zero_accuracy"] = int(row["zero_correct"]) / int(row["denominator"])
    require(len(dev) == 44 and len(confirmation) == 12, "optimizer raw coverage")
    return dev, confirmation


def aggregate_config(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    keys = sorted({(r["campaign"], r["cell_id"]) for r in rows})
    result = {}
    for key in keys:
        rr = [r for r in rows if (r["campaign"], r["cell_id"]) == key]
        denominator = sum(int(x["denominator"]) for x in rr)
        aggregate = {
            **{k: v for k, v in rr[0].items() if k != "seed"},
            "seeds": sorted(int(x["seed"]) for x in rr),
            "full_correct": sum(int(x["full_correct"]) for x in rr),
            "zero_correct": sum(int(x["zero_correct"]) for x in rr),
            "correct_delta": sum(int(x["correct_delta"]) for x in rr),
            "denominator": denominator,
        }
        aggregate["full_accuracy"] = aggregate["full_correct"] / denominator
        aggregate["zero_accuracy"] = aggregate["zero_correct"] / denominator
        for field in (
            "full_id_loss", "zero_id_loss", "id_loss_delta", "diffusion_ratio",
            "full_steps_per_second", "zero_steps_per_second", "throughput_ratio",
            "full_final_train_loss", "zero_final_train_loss", "final_train_loss_ratio",
        ):
            values = [float(x[field]) for x in rr if x.get(field) not in (None, "")]
            if values:
                require(len(values) == len(rr), f"partial optimizer aggregate field {key} {field}")
                aggregate[field] = mean(values)
        result[key] = aggregate
    return result


def optimizer_dashboard(out: Path, dev: list[dict[str, Any]], confirmation: list[dict[str, Any]]) -> None:
    write_tsv(out / "dashboard_04_optimizer_kl_development.tsv", dev)
    write_tsv(out / "dashboard_04_optimizer_kl_confirmation.tsv", confirmation)
    dev_agg = aggregate_config(dev)
    conf_agg = aggregate_config(confirmation)
    dev_rows = [dev_agg[("minimal", cfg)] for cfg in ("A1", "M1", "L1", "R0")]
    dev_rows += [
        dev_agg[("wave2", f"{cfg}-k{round(kl * 100):03d}")]
        for cfg in ("A1", "E0", "S2", "F1", "N1", "U1")
        for kl in (0.01, 0.03, 0.1)
    ]
    conf_rows = [conf_agg[("minimal", "L1")], conf_agg[("wave2", "N1-k010")], conf_agg[("wave2", "U1-k010")]]
    require(len(dev_rows) == 22 and len(conf_rows) == 3, "optimizer artwork aggregate coverage")
    metrics = [
        ("full_correct", "Full exact\n/200", ".0f", "sequential"),
        ("zero_correct", "Zero exact\n/200", ".0f", "sequential"),
        ("correct_delta", "Δ correct", "+.0f", "diverging"),
        ("full_id_loss", "Full ID\nloss", ".4f", "loss"),
        ("zero_id_loss", "Zero ID\nloss", ".4f", "loss"),
        ("full_steps_per_second", "Full\nsteps/s", ".2f", "speed"),
        ("zero_steps_per_second", "Zero\nsteps/s", ".2f", "speed"),
        ("diffusion_ratio", "Diffusion\nF/Z", ".3f", "diverging"),
    ]

    fig = plt.figure(figsize=(17.0, 16.5))
    gs = fig.add_gridspec(2, len(metrics), height_ratios=[22, 3], hspace=.24, wspace=.18)
    for section, section_rows in enumerate((dev_rows, conf_rows)):
        row_labels = [str(row["config_label"]) for row in section_rows]
        for column, (field, heading, fmt, kind) in enumerate(metrics):
            ax = fig.add_subplot(gs[section, column])
            arr = np.array([[float(row[field])] for row in section_rows])
            text = None
            if field in {"full_correct", "zero_correct"}:
                text = np.array([[f"{int(row[field])}/{int(row['denominator'])}"] for row in section_rows], dtype=object)
            elif field == "diffusion_ratio":
                text = np.array([[format(float(row[field]), fmt)] for row in section_rows], dtype=object)
                arr = arr - 1
            section_heading = ""
            if column == 0:
                section_heading = "Development (2 seeds)\n" if section == 0 else "Confirmation (4 seeds)\n"
            matrix_axis(
                ax, arr, row_labels if column == 0 else [""] * len(section_rows), [""],
                section_heading + heading, fmt, kind=kind, text=text,
            )
    title(
        fig,
        "Optimizer × KL-weight dashboard",
        "Every development and confirmation row visibly reports absolute full/zero exact, ID loss, and steps/s. Row labels give config ID, optimizer, KL, LR, WD, and schedule; partitions remain separate.",
    )
    fig.subplots_adjust(left=.31, right=.995, top=.90, bottom=.035)
    save_figure(fig, out, "dashboard_04_optimizer_kl")


def batch_rows(ext: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    labels = {"fused_adamw": "AdamW", "capturable_nadam": "NAdam", "native_muon": "Muon"}
    for cell in ext["batch_dev"]["cell_decisions"]:
        for pair in cell["seed_pairs"]:
            rows.append({
                "stage": "batch_optimizer_development", "partition": "development", "cell_id": cell["cell_id"],
                "optimizer": labels[cell["family"]], "optimizer_family": cell["family"], "batch_size": cell["batch_size"],
                "learning_rate": cell["learning_rate"], "betas": "0.9,0.98", "weight_decay": 0.03,
                "schedule": "constant", "ns_steps": 3 if cell["family"] == "native_muon" else 0,
                "architecture": "L/WK10/S9/R2 (4×512 h8)", "latent_weight": 0.0, "kl_weight": 0.1,
                "seed": pair["seed"], "denominator": 100, "full_correct": pair["development_full_correct"],
                "zero_correct": pair["development_zero_correct"], "correct_delta": pair["development_correct_delta"],
                "full_id_loss": pair["development_full_loss"], "zero_id_loss": pair["development_zero_loss"], "id_loss_delta": pair["development_loss_delta"],
                "full_final_train_loss": pair["full_final_train_loss"], "zero_final_train_loss": pair["zero_final_train_loss"],
                "full_steps_per_second": pair["full_steps_per_second"], "zero_steps_per_second": pair["zero_steps_per_second"],
                "full_examples_per_second": pair["full_examples_per_second"], "zero_examples_per_second": pair["zero_examples_per_second"],
                "diffusion_ratio": pair["tail_diffusion_ratio"], "source_id": "batch_dev",
            })
    require(len(rows) == 72, "batch raw coverage")
    return rows


def batch_dashboard(out: Path, rows: list[dict[str, Any]]) -> None:
    write_tsv(out / "dashboard_05_batch_lr.tsv", rows)
    optimizers = ["AdamW", "NAdam", "Muon"]
    batches = [32, 64, 128, 256]
    metrics = [
        ("full_correct", "Full exact /200", ".0f", "sequential"), ("zero_correct", "Zero exact /200", ".0f", "sequential"),
        ("correct_delta", "Δ correct", "+.0f", "diverging"), ("full_id_loss", "Full ID loss", ".3f", "loss"),
        ("zero_id_loss", "Zero ID loss", ".3f", "loss"), ("full_steps_per_second", "Full steps/s", ".1f", "speed"),
        ("zero_steps_per_second", "Zero steps/s", ".1f", "speed"),
    ]
    fig = plt.figure(figsize=(16.2, 10.5))
    gs = fig.add_gridspec(3, 7, hspace=.38, wspace=.30)
    for i, optimizer in enumerate(optimizers):
        lrs = sorted({float(r["learning_rate"]) for r in rows if r["optimizer"] == optimizer})
        cells = {}
        for batch in batches:
            for lr in lrs:
                rr = [r for r in rows if r["optimizer"] == optimizer and r["batch_size"] == batch and math.isclose(float(r["learning_rate"]), lr)]
                require(len(rr) == 2, f"batch cell {optimizer} {batch} {lr}")
                cells[(batch, lr)] = {field: (sum(float(x[field]) for x in rr) if field in {"full_correct", "zero_correct", "correct_delta"} else mean([float(x[field]) for x in rr])) for field, *_ in metrics}
        for j, (field, label, fmt, kind) in enumerate(metrics):
            ax = fig.add_subplot(gs[i, j])
            arr = np.array([[cells[(batch, lr)][field] for lr in lrs] for batch in batches])
            text = None
            if field in {"full_correct", "zero_correct"}:
                text = np.array([[f"{int(x)}/200" for x in row] for row in arr], dtype=object)
            matrix_axis(ax, arr, [str(x) for x in batches] if j == 0 else [""]*4, [f"{x:g}" for x in lrs], f"{optimizer}: {label}", fmt, kind=kind, text=text, rotate=25)
            if j == 0: ax.set_ylabel("batch")
            ax.set_xlabel("learning rate")
    title(fig, "Batch × learning-rate dashboard by optimizer", "All 36 development cells, two seeds each. Absolute full/zero outcomes and losses are shown beside deltas; steps/s is not replaced by a ratio.")
    fig.subplots_adjust(left=.06, right=.995, top=.92, bottom=.07)
    save_figure(fig, out, "dashboard_05_batch_lr")


def assert_formulation_row_center_alignment(
    fig: plt.Figure,
    label_axis: plt.Axes,
    label_texts: Sequence[matplotlib.text.Text],
    metric_axes: Sequence[plt.Axes],
) -> None:
    """Fail generation unless every formulation label and metric row shares a center."""
    require(len(label_texts) == FORMULATION_ROWS, "formulation label row coverage")
    require(len(metric_axes) == 10, "formulation metric column coverage")
    fig.canvas.draw()
    require(
        np.allclose(label_axis.get_ylim(), FORMULATION_Y_LIMITS, rtol=0, atol=1e-12),
        f"formulation label y-limits: {label_axis.get_ylim()}",
    )
    label_centers = []
    for row_index, item in enumerate(label_texts):
        require(math.isclose(float(item.get_position()[1]), row_index), f"formulation label row index {row_index}")
        label_centers.append(float(item.get_transform().transform(item.get_position())[1]))
    checked = 0
    for column_index, axis in enumerate(metric_axes):
        require(
            np.allclose(axis.get_ylim(), FORMULATION_Y_LIMITS, rtol=0, atol=1e-12),
            f"formulation metric {column_index} y-limits: {axis.get_ylim()}",
        )
        metric_texts = list(axis.texts)
        require(len(metric_texts) == FORMULATION_ROWS, f"formulation metric {column_index} row coverage")
        for row_index, (label_center, item) in enumerate(zip(label_centers, metric_texts, strict=True)):
            require(math.isclose(float(item.get_position()[1]), row_index), f"formulation metric {column_index} row index {row_index}")
            metric_center = float(item.get_transform().transform(item.get_position())[1])
            require(
                math.isclose(label_center, metric_center, rel_tol=0, abs_tol=1e-7),
                f"formulation row-center mismatch: row={row_index + 1}, metric={column_index + 1}, label={label_center}, metric={metric_center}",
            )
            checked += 1
    require(checked == FORMULATION_ROWS * len(metric_axes), f"formulation row-center checks: {checked}")


def formulation_rows(ext: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for decision in ext["formulation"]["formulation_decisions"]:
        m, f = decision["metrics"], decision["factors"]
        rows.append({
            "stage": "formulation_oa_development", "partition": "development", "formulation_id": decision["formulation_id"],
            "formulation_slug": decision["formulation_slug"], "factor_tuple": f"{f['transition_head']}/{f['latent_loss']}/{f['auxiliary_mask']}/{f['time_pairing']}/T{f['temperature']}/W{f['decoder_weight']:g}",
            "transition_head": f["transition_head"], "latent_loss": f["latent_loss"], "auxiliary_mask": f["auxiliary_mask"],
            "time_pairing": f["time_pairing"], "temperature": f["temperature"], "decoder_weight": f["decoder_weight"], "latent_weight": 0.1,
            "optimizer": "AdamW A1", "learning_rate": 0.0006, "weight_decay": 0.03, "betas": "0.9,0.98", "schedule": "budget_cosine",
            "architecture": "L/WK10/S9/R2 (4×512 h8)", "seed": m["seed"], "denominator": 100,
            "full_correct": m["development_full_correct"], "zero_correct": m["development_zero_correct"], "correct_delta": m["development_correct_delta"],
            "full_id_loss": m["development_full_loss"], "zero_id_loss": m["development_zero_loss"], "id_loss_delta": m["development_loss_delta"],
            "diffusion_fit_ratio": m["tail_diffusion_ratio"], "auxiliary_ratio": m["tail_loss_specific_auxiliary_ratio"],
            "full_steps_per_second": m["full_steps_per_second"], "zero_steps_per_second": m["zero_steps_per_second"],
            "throughput_ratio": m["throughput_ratio"], "eligible": decision["eligible"], "source_id": "formulation",
        })
    rows.sort(key=lambda r: (-int(r["full_correct"]), float(r["full_id_loss"]), -int(r["correct_delta"]), r["formulation_id"]))
    for index, row in enumerate(rows, 1): row["rank_by_full_exact_then_full_loss"] = index
    require(len(rows) == FORMULATION_ROWS, "formulation coverage")
    return rows


def formulation_dashboard(out: Path, rows: list[dict[str, Any]]) -> None:
    write_tsv(out / "dashboard_06_formulation.tsv", rows)
    metrics = [
        ("full_correct", "Full\n/100", ".0f", "sequential"), ("zero_correct", "Zero\n/100", ".0f", "sequential"),
        ("correct_delta", "Δ\ncorrect", "+.0f", "diverging"), ("full_id_loss", "Full\nID loss", ".3f", "loss"),
        ("zero_id_loss", "Zero\nID loss", ".3f", "loss"), ("id_loss_delta", "Δ ID\nloss", "+.3f", "diverging"),
        ("diffusion_fit_ratio", "Diffusion\nF/Z", ".3f", "diverging"),
        ("full_steps_per_second", "Full\nsteps/s", ".2f", "speed"),
        ("zero_steps_per_second", "Zero\nsteps/s", ".2f", "speed"),
        ("throughput_ratio", "Steps/s\nF/Z", ".3f", "diverging"),
    ]
    fig = plt.figure(figsize=(17.5, 15.5))
    gs = fig.add_gridspec(1, 11, width_ratios=[4.1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], wspace=.20)
    ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 1); ax.set_ylim(*FORMULATION_Y_LIMITS); ax.set_xticks([]); ax.set_yticks([]); ax.axis("off")
    ax.set_title("Rank  ID   exact factor tuple", loc="left", weight="bold", pad=5)
    label_texts = []
    for i, row in enumerate(rows):
        label_texts.append(ax.text(0, i, f"{i+1:02d}  {row['formulation_id']}  {row['factor_tuple']}", va="center", fontsize=7.0, family="monospace"))
    metric_axes = []
    for j, (field, heading, fmt, kind) in enumerate(metrics, 1):
        axis = fig.add_subplot(gs[0, j])
        metric_axes.append(axis)
        arr = np.array([[float(row[field])] for row in rows])
        if field in {"diffusion_fit_ratio", "throughput_ratio"}:
            text = np.array([[format(float(row[field]), fmt)] for row in rows], dtype=object)
            matrix_axis(axis, arr - 1, [""]*FORMULATION_ROWS, [heading], "", fmt, kind="diverging", text=text)
        else:
            matrix_axis(axis, arr, [""]*FORMULATION_ROWS, [heading], "", fmt, kind=kind)
        axis.tick_params(axis="x", pad=7)
    title(fig, "Formulation sweep: all F00–F35 ranked by absolute full outcome", "One seed (821), development /100 per variant. Rank: full exact descending, then full ID loss ascending. Absolute full/zero steps/s and F/Z ratio are all shown; tuple is head/loss/mask/pairing/temperature/decoder-weight.")
    fig.subplots_adjust(left=.03, right=.995, top=.93, bottom=.035)
    assert_formulation_row_center_alignment(fig, ax, label_texts, metric_axes)
    save_figure(fig, out, "dashboard_06_formulation")


def dlms_rows(dlms: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for run in dlms["dev"]["runs"]:
        system = DLMS_SYSTEM[run["system_id"]]
        rows.append({
            "stage": "dlms_stage1_development", "partition": "development", "cell_id": run["cell_id"],
            "architecture_id": run["architecture_id"], "depth": run["depth"], "width": run["width"], "heads": run["heads"],
            "system_id": run["system_id"], **system, "method": run["method"], "self_condition_rate": run["self_condition_rate"],
            "pad_loss_weight": 1.0, "pad_corruption_rate": 0.5, "training_budget_seconds": 60, "configured_horizon": 1697,
            "warmup_steps": 30, "warmup_initial_lr": 1e-6, "evaluation_batch_size": 256, "native_ancestral_calls": run["native_ancestral_calls"],
            "seed": run["seed"], "denominator": 100, "correct": run["native_development_correct"], "accuracy": run["native_development_accuracy"],
            "development_token_loss": run["native_development_loss"], "final_train_loss": run["final_train_loss"],
            "completed_training_steps": run["completed_training_steps"], "training_seconds": run["training_seconds"],
            "steps_per_second": run["steps_per_second"], "examples_per_second": run["examples_per_second"], "source_id": "dlms_dev",
        })
    require(len(rows) == 96, "DLMS raw dashboard coverage")
    return rows


def dlms_method_aggregates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build method-specific two-seed rows without carrying metrics across methods."""
    metric_fields = {
        "seed", "denominator", "correct", "accuracy", "development_token_loss",
        "final_train_loss", "completed_training_steps", "training_seconds",
        "steps_per_second", "examples_per_second", "self_condition_rate",
    }
    aggregates = []
    keys = sorted({(str(r["cell_id"]), str(r["method"])) for r in rows})
    require(len(keys) == 48, "DLMS method-cell coverage")
    for cell_id, method in keys:
        rr = sorted(
            [r for r in rows if r["cell_id"] == cell_id and r["method"] == method],
            key=lambda r: int(r["seed"]),
        )
        require(len(rr) == 2, f"DLMS aggregate {cell_id} {method}")
        seeds = [int(r["seed"]) for r in rr]
        require(seeds == [1031, 1033], f"DLMS seeds {cell_id} {method}: {seeds}")
        static = {k: v for k, v in rr[0].items() if k not in metric_fields}
        require(
            all({k: v for k, v in r.items() if k not in metric_fields} == static for r in rr),
            f"DLMS static configuration differs by seed {cell_id} {method}",
        )
        denominator = sum(int(r["denominator"]) for r in rr)
        correct = sum(int(r["correct"]) for r in rr)
        aggregates.append({
            **static,
            "config_label": cell_id,
            "configured_self_condition_rate": 0.0 if method == "plain" else 0.9,
            "self_condition_rate_by_seed": [float(r["self_condition_rate"]) for r in rr],
            "self_condition_rate": mean([float(r["self_condition_rate"]) for r in rr]),
            "seeds": seeds,
            "seed_count": len(seeds),
            "denominator_per_seed": int(rr[0]["denominator"]),
            "denominator": denominator,
            "correct_by_seed": [int(r["correct"]) for r in rr],
            "correct": correct,
            "accuracy_by_seed": [float(r["accuracy"]) for r in rr],
            "accuracy": correct / denominator,
            "development_token_loss_by_seed": [float(r["development_token_loss"]) for r in rr],
            "development_token_loss": mean([float(r["development_token_loss"]) for r in rr]),
            "final_train_loss_by_seed": [float(r["final_train_loss"]) for r in rr],
            "final_train_loss": mean([float(r["final_train_loss"]) for r in rr]),
            "completed_training_steps_by_seed": [int(r["completed_training_steps"]) for r in rr],
            "completed_training_steps": mean([float(r["completed_training_steps"]) for r in rr]),
            "completed_training_steps_total": sum(int(r["completed_training_steps"]) for r in rr),
            "training_seconds_by_seed": [float(r["training_seconds"]) for r in rr],
            "training_seconds": mean([float(r["training_seconds"]) for r in rr]),
            "training_seconds_total": sum(float(r["training_seconds"]) for r in rr),
            "steps_per_second_by_seed": [float(r["steps_per_second"]) for r in rr],
            "steps_per_second": mean([float(r["steps_per_second"]) for r in rr]),
            "examples_per_second_by_seed": [float(r["examples_per_second"]) for r in rr],
            "examples_per_second": mean([float(r["examples_per_second"]) for r in rr]),
            "aggregate_contract": "counts/denominators summed; continuous metrics arithmetic mean across method-specific seeds; exact seed values listed",
        })
    return aggregates


def dlms_cells(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    method_rows = dlms_method_aggregates(rows)
    lookup = {(r["cell_id"], r["method"]): r for r in method_rows}
    result = []
    for cell_id in sorted({r["cell_id"] for r in method_rows}):
        p = lookup[(cell_id, "plain")]
        l = lookup[(cell_id, "loopholing")]
        require(
            (p["architecture_id"], p["system_id"], p["denominator"], p["seeds"])
            == (l["architecture_id"], l["system_id"], l["denominator"], l["seeds"]),
            f"DLMS method pairing {cell_id}",
        )
        result.append({
            "cell_id": cell_id,
            "architecture_id": p["architecture_id"],
            "system_id": p["system_id"],
            "seeds": p["seeds"],
            "denominator": p["denominator"],
            "plain_correct": p["correct"],
            "loopholing_correct": l["correct"],
            "correct_delta": l["correct"] - p["correct"],
            "plain_final_train_loss": p["final_train_loss"],
            "loopholing_final_train_loss": l["final_train_loss"],
            "plain_steps_per_second": p["steps_per_second"],
            "loopholing_steps_per_second": l["steps_per_second"],
        })
    require(len(result) == 24, "DLMS paired cell coverage")
    return result


def dlms_dashboard(out: Path, rows: list[dict[str, Any]]) -> None:
    write_tsv(out / "dashboard_07_pure_vs_loopholing.tsv", rows)
    cells = dlms_cells(rows)
    archs = conference.DLMS_ARCH; systems = conference.DLMS_SYSTEMS
    lookup = {(r["architecture_id"], r["system_id"]): r for r in cells}
    metrics = [
        ("plain_correct", "Plain absolute exact /200", ".0f", "sequential"),
        ("loopholing_correct", "Loopholing absolute exact /200", ".0f", "sequential"),
        ("correct_delta", "Δ Loopholing − plain", "+.0f", "diverging"),
        ("plain_final_train_loss", "Plain final train loss", ".3f", "loss"),
        ("loopholing_final_train_loss", "Loopholing final train loss", ".3f", "loss"),
        ("plain_steps_per_second", "Plain steps/s", ".1f", "speed"),
        ("loopholing_steps_per_second", "Loopholing steps/s", ".1f", "speed"),
    ]
    fig = plt.figure(figsize=(14.3, 8.6)); gs = fig.add_gridspec(2, 4, hspace=.42, wspace=.32)
    display_system = ["b128\nAdamW .003", "b64\nAdamW .003", "b64\nMuon .001", "b64\nNAdam .0006"]
    for idx, (field, heading, fmt, kind) in enumerate(metrics):
        ax = fig.add_subplot(gs[idx // 4, idx % 4])
        arr = np.array([[float(lookup[(a, s)][field]) for s in systems] for a in archs])
        text = None
        if field in {"plain_correct", "loopholing_correct"}: text = np.array([[f"{int(x)}/200" for x in row] for row in arr], dtype=object)
        matrix_axis(ax, arr, archs, display_system, heading, fmt, kind=kind, text=text)
    ax = fig.add_subplot(gs[1, 3]); ax.axis("off")
    ax.text(.02, .92, "Settings shared by all cells", weight="bold", fontsize=9)
    ax.text(.02, .80, "plain rate 0\nLoopholing rate .9\nPAD loss weight 1\nPAD corruption .5\n2 seeds × 100 dev examples\nnative ancestral: 18 calls\n60 s training budget", va="top", fontsize=8, linespacing=1.6)
    title(fig, "Pure-p1 DLMS versus Loopholing: architecture × system", "Every metric is a two-seed cell summary; exact per-seed values, completed steps, examples/s, settings, and denominators are in the TSV. No 24-cell grand pooling is used.")
    fig.subplots_adjust(left=.09, right=.99, top=.90, bottom=.11)
    save_figure(fig, out, "dashboard_07_pure_vs_loopholing")


def rank_rows(rows: list[dict[str, Any]], score: str, loss: str | None, n: int, scope: str) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda r: (-float(r[score]), float(r[loss]) if loss else 0, str(r.get("config_label", r.get("cell_id", "")))))[:n]
    result = []
    for rank, row in enumerate(ordered, 1): result.append({"scope": scope, "scope_rank": rank, **row})
    return result


def top_dashboards(
    out: Path, p1: list[dict[str, Any]], p0: list[dict[str, Any]], wide: list[dict[str, Any]], dlms_raw: list[dict[str, Any]],
) -> None:
    p0_top = rank_rows(p0, "full_id_correct", "full_diffusion_endpoint", 10, "initial_p0_screen")
    p1_initial = rank_rows(p1, "full_id_correct", "full_diffusion_endpoint", 10, "initial_p1_screen")
    p1_wide = rank_rows([r for r in wide if r["panel"] != "repeat"], "full_id_correct", "full_id_loss", 10, "wide_p1_stage1")
    p1_top = p1_initial + p1_wide
    method_rows = dlms_method_aggregates(dlms_raw)
    pure = [r for r in method_rows if r["method"] == "plain"]
    loop = [r for r in method_rows if r["method"] == "loopholing"]
    require(len(pure) == 24 and len(loop) == 24, "DLMS method-specific ranking coverage")
    pure_top = rank_rows(pure, "correct", "final_train_loss", 10, "pure_p1_stage1")
    loop_top = rank_rows(loop, "correct", "final_train_loss", 10, "loopholing_stage1")
    for expected_method, ranked in (("plain", pure_top), ("loopholing", loop_top)):
        for row in ranked:
            require(row["method"] == expected_method, f"wrong DLMS ranking method {row['cell_id']}")
            require(row["seeds"] == [1031, 1033], f"wrong DLMS ranking seeds {row['cell_id']}")
            require(row["denominator"] == 200, f"wrong DLMS ranking denominator {row['cell_id']}")
            require(math.isclose(row["accuracy"], row["correct"] / row["denominator"]), f"wrong DLMS aggregate accuracy {row['cell_id']}")
            require(sum(row["correct_by_seed"]) == row["correct"], f"wrong DLMS aggregate correct {row['cell_id']}")
    write_tsv(out / "dashboard_08_top_p0.tsv", p0_top)
    write_tsv(out / "dashboard_08_top_p1_nextlat.tsv", p1_top)
    write_tsv(out / "dashboard_08_top_pure_p1.tsv", pure_top)
    write_tsv(out / "dashboard_08_top_loopholing.tsv", loop_top)
    fig = plt.figure(figsize=(13.5, 14.5)); gs = fig.add_gridspec(3, 2, hspace=.48, wspace=.40)
    panels = [
        (p0_top, "Initial p0 NextLat screen", "full_id_correct", 150),
        (p1_initial, "Initial p1 NextLat screen", "full_id_correct", 150),
        (p1_wide, "Wide-p1 Stage 1", "full_id_correct", 150),
        (pure_top, "Pure-p1 DLMS", "correct", 200),
        (loop_top, "Loopholing", "correct", 200),
    ]
    colors = [SKY, PURPLE, ORANGE, BLUE, GOLD]
    for index, (items, heading, field, den) in enumerate(panels):
        ax = fig.add_subplot(gs[index // 2, index % 2])
        ordered = list(reversed(items)); y = np.arange(len(ordered))
        values = [100 * float(r[field]) / den for r in ordered]
        ax.barh(y, values, color=colors[index], alpha=.85)
        labels = [r.get("config_label", r.get("cell_id", "")) for r in ordered]
        ax.set_yticks(y, labels)
        ax.set_xlabel("absolute exact accuracy (%)")
        ax.set_title(heading, loc="left", weight="bold")
        ax.grid(axis="x"); ax.set_axisbelow(True)
        xmax = max(5.0, math.ceil(max(values) + 1.0))
        ax.set_xlim(0, xmax); ax.set_xticks(np.arange(0, xmax, 1 if xmax <= 6 else 2))
        for yi, value, row in zip(y, values, ordered): ax.text(.98, yi, f"{int(row[field])}/{den}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7)
    ax = fig.add_subplot(gs[2, 1]); ax.set_xticks([]); ax.set_yticks([]); ax.axis("off")
    ax.text(.02, .93, "Ranking contract", weight="bold", fontsize=10)
    ax.text(.02, .82, "Ranks reset for every evidence scope.\nNo p0/p1, initial/wide, NextLat/DLMS,\ndevelopment/confirmation, or seed pooling.\n\nPrimary key: absolute exact count.\nTie-break: loss (diffusion endpoint for\ninitial; ID loss for wide; final train loss\nfor DLMS). Full hyperparameters and exact\ndenominators are exported in four TSVs.", va="top", fontsize=8, linespacing=1.55)
    title(fig, "Top-10 configuration dashboards by homogeneous evidence scope", "Absolute rank plots only. Initial and wide p1 are separate panels because they are distinct adaptive stages; each DLMS cell is two seeds on the same 100-example development set.")
    fig.subplots_adjust(left=.20, right=.98, top=.92, bottom=.055)
    save_figure(fig, out, "dashboard_08_top_configurations")


def update_readme(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    start, end = "<!-- DASHBOARDS:START -->", "<!-- DASHBOARDS:END -->"
    if start in text:
        require(end in text, "README dashboard marker incomplete")
        before = text[:text.index(start)].rstrip()
        after = text[text.index(end) + len(end):].lstrip()
        text = before + "\n\n" + after
    block = f"""{start}
## Primary hyperparameter dashboards

The `dashboard_*` files are the primary entry point. They show absolute outcomes, exact denominators, configuration labels, losses/fit, and throughput without a narrative selection funnel. Every dashboard is exported as PDF, SVG, 400-dpi PNG, and exact TSV.

1. **`dashboard_01_initial_p1_size_lr`** — initial p1 size×LR full/zero ID and train accuracy, delta, diffusion endpoint, and throughput.
2. **`dashboard_02_initial_p0_size_lr`** — identical p0 dashboard.
3. **`dashboard_03_wide_p1_factors`** — all wide-p1 Stage-1 weight, system, and remedy levels by size with absolute ID accuracy/loss and diffusion ratio.
4. **`dashboard_04_optimizer_kl`** — AdamW, Lion, Muon, RAdam, AdEMAMix, Schedule-Free, Adafactor, and NAdam development/confirmation outcomes with absolute full/zero exact, ID loss, and steps/s; every row gives config ID, LR, WD, and schedule.
5. **`dashboard_05_batch_lr`** — batch×LR heatmaps by AdamW/NAdam/Muon for full, zero, delta, ID loss, and absolute steps/s.
6. **`dashboard_06_formulation`** — all F00–F35 exact factor tuples ranked with absolute/delta/loss/diffusion-fit values and absolute full/zero steps/s plus their ratio.
7. **`dashboard_07_pure_vs_loopholing`** — architecture×system absolute plain/Loopholing accuracy, both final losses, and both throughputs.
8. **`dashboard_08_top_configurations`** — separate top-N views and TSVs for p0, p1 NextLat (initial and wide scopes kept separate), pure p1, and Loopholing. DLMS rows aggregate method-specific seeds 1031/1033, use `correct/200` accuracy, and retain exact per-seed loss/training/throughput fields.

All dashboard text is at least 7 pt. Rankings reset within homogeneous evidence scopes; no grand pooling is performed. `/200` in two-seed development cells means two model evaluations of the same physical 100-example development set, not 200 independent examples.

### Reproduce dashboards

```bash
.venv/bin/python scripts/analysis/plot-nextlat-pure-p1-dashboards.py \\
  --fsx-root /fsx/mikolaj/runs/one-layer-deeper \\
  --repo-root "$PWD" \\
  --output-dir docs/experiments/figures/nextlat-pure-p1-wide-sweeps-20260808 \\
  --force
```

{end}

"""
    anchors = ("## Main Figures", "## Secondary narrative figures")
    anchor = next((candidate for candidate in anchors if candidate in text), None)
    require(anchor is not None, "README narrative index anchor missing")
    if anchor == "## Main Figures":
        text = text.replace(anchor, "## Secondary narrative figures", 1)
    insertion = text.index("## Secondary narrative figures")
    before = text[:insertion].rstrip()
    after = text[insertion:].lstrip()
    text = before + "\n\n" + block.strip() + "\n\n" + after
    path.write_text(text, encoding="utf-8")


def verify_existing_manifest(out: Path) -> None:
    require(out.is_dir() and not out.is_symlink(), f"dashboard extension requires existing real suite: {out}")
    children = list(out.iterdir())
    require(all(x.is_file() and not x.is_symlink() for x in children), "existing suite has non-regular child")
    names = {x.name for x in children}
    require(names in (BASE_NAMES, ALL_NAMES), f"unrecognized existing file inventory: extra={names-ALL_NAMES}, missing_base={BASE_NAMES-names}")
    provenance = conference.load_json(out / "provenance.json")
    require(provenance.get("record_type") == "nextlat_pure_p1_wide_sweep_figure_provenance", "foreign provenance marker")
    lines = (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    manifest = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in lines}
    require(set(manifest) == names - {"SHA256SUMS"}, "existing checksum inventory mismatch")
    require(all(conference.sha256(out / name) == digest for name, digest in manifest.items()), "existing checksum mismatch")


def update_provenance(path: Path, src: Any) -> None:
    payload = conference.load_json(path)
    inputs = [{"id": key, "root_id": conference.logical_source_path(src, source)[0], "relative_path": conference.logical_source_path(src, source)[1], "sha256": src.hashes[key], "manifest_verified": True} for key, source in sorted(src.paths.items())]
    payload["dashboard_extension"] = {
        "schema_version": 3, "generator": {"path": str(SCRIPT.relative_to(src.repo_root)), "sha256": conference.sha256(SCRIPT),
        "dependency_path": str(CONFERENCE_PATH.relative_to(src.repo_root)), "dependency_sha256": conference.sha256(CONFERENCE_PATH),
        "normalized_complete_invocation": [".venv/bin/python", str(SCRIPT.relative_to(src.repo_root)), "--fsx-root", str(src.fsx_root), "--repo-root", str(src.repo_root), "--output-dir", "<OUTPUT_DIR>", "--force"]},
        "closed_consumed_input_manifest": conference.PINNED_HASHES, "inputs": inputs,
        "render": {"minimum_font_points": 7.0, "formats": ["PDF vector", "SVG vector", "PNG 400 dpi"], "numeric_cell_annotations": True},
        "outputs": sorted(DASHBOARD_NAMES), "assertions": {"consumed_inputs": 56, "all_inputs_hash_pinned": True,
        "initial_cells_each_endpoint": 12, "wide_stage1_pairs": 72, "optimizer_development_pairs": 44,
        "optimizer_confirmation_pairs": 12, "optimizer_artwork_aggregate_rows": {"development": 22, "confirmation": 3},
        "optimizer_absolute_artwork_fields": ["full_correct", "zero_correct", "full_id_loss", "zero_id_loss", "full_steps_per_second", "zero_steps_per_second"],
        "batch_seed_pairs": 72, "formulations": FORMULATION_ROWS,
        "formulation_row_center_alignment": {"labels": FORMULATION_ROWS, "metric_columns": 10,
        "coordinate_pairs_checked": FORMULATION_ROWS * 10, "shared_y_limits": list(FORMULATION_Y_LIMITS),
        "serialized_svg_checked": True},
        "formulation_absolute_throughput_artwork_fields": ["full_steps_per_second", "zero_steps_per_second", "throughput_ratio"],
        "dlms_runs": 96, "dlms_method_aggregate_rows": 48, "dlms_top_seed_list": [1031, 1033],
        "dlms_top_accuracy_contract": "sum(correct)/sum(denominator)=correct/200 separately within method",
        "grand_pooling_performed": False},
        "aggregation_contract": "DLMS top rows sum exact counts and denominators across seeds 1031/1033 within method; continuous loss, training, and throughput metrics are method-specific arithmetic means and exact per-seed values are listed.",
        "ranking_contract": "Ranks reset within initial p0, initial p1, wide-p1 Stage 1, pure-p1 Stage 1, and Loopholing Stage 1 evidence scopes.",
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_checksums(out: Path) -> None:
    lines = [f"{conference.sha256(path)}  {path.name}" for path in sorted(out.iterdir()) if path.is_file() and path.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_dashboard_output(out: Path) -> None:
    names = {x.name for x in out.iterdir()}
    require(names == ALL_NAMES, f"final output coverage: missing={ALL_NAMES-names}, extra={names-ALL_NAMES}")
    expected_rows = {
        "dashboard_01_initial_p1_size_lr.tsv": 12, "dashboard_02_initial_p0_size_lr.tsv": 12,
        "dashboard_03_wide_p1_factors.tsv": 72, "dashboard_04_optimizer_kl_development.tsv": 44,
        "dashboard_04_optimizer_kl_confirmation.tsv": 12, "dashboard_05_batch_lr.tsv": 72,
        "dashboard_06_formulation.tsv": 36, "dashboard_07_pure_vs_loopholing.tsv": 96,
        "dashboard_08_top_p0.tsv": 10, "dashboard_08_top_p1_nextlat.tsv": 20,
        "dashboard_08_top_pure_p1.tsv": 10, "dashboard_08_top_loopholing.tsv": 10,
    }
    for name, count in expected_rows.items():
        with (out / name).open(encoding="utf-8", newline="") as handle: rows = list(csv.DictReader(handle, delimiter="\t"))
        require(len(rows) == count, f"{name}: {len(rows)} != {count}")
    absolute_optimizer_fields = {
        "config_label", "full_correct", "zero_correct", "full_id_loss", "zero_id_loss",
        "full_steps_per_second", "zero_steps_per_second", "full_accuracy", "zero_accuracy",
    }
    for name in ("dashboard_04_optimizer_kl_development.tsv", "dashboard_04_optimizer_kl_confirmation.tsv"):
        with (out / name).open(encoding="utf-8", newline="") as handle:
            optimizer_tsv = list(csv.DictReader(handle, delimiter="\t"))
        require(absolute_optimizer_fields <= set(optimizer_tsv[0]), f"{name}: absolute optimizer schema")
        require(
            all(
                row["cell_id"] in row["config_label"] and "lr=" in row["config_label"]
                and "WD=" in row["config_label"] and row["schedule"] in row["config_label"]
                for row in optimizer_tsv
            ),
            f"{name}: exact config labels",
        )
    with (out / "dashboard_06_formulation.tsv").open(encoding="utf-8", newline="") as handle:
        formulation_tsv = list(csv.DictReader(handle, delimiter="\t"))
    require(
        {"full_steps_per_second", "zero_steps_per_second", "throughput_ratio"} <= set(formulation_tsv[0]),
        "formulation absolute throughput schema",
    )
    for name, expected_method in (
        ("dashboard_08_top_pure_p1.tsv", "plain"),
        ("dashboard_08_top_loopholing.tsv", "loopholing"),
    ):
        with (out / name).open(encoding="utf-8", newline="") as handle:
            top_rows = list(csv.DictReader(handle, delimiter="\t"))
        require("seed" not in top_rows[0], f"{name}: misleading singular seed field")
        for row in top_rows:
            seeds = json.loads(row["seeds"])
            correct_by_seed = json.loads(row["correct_by_seed"])
            require(row["method"] == expected_method and seeds == [1031, 1033], f"{name}: method/seed contract")
            require(int(row["denominator"]) == 200 and int(row["denominator_per_seed"]) == 100, f"{name}: denominator contract")
            require(sum(correct_by_seed) == int(row["correct"]), f"{name}: correct aggregate")
            require(math.isclose(float(row["accuracy"]), int(row["correct"]) / 200), f"{name}: accuracy aggregate")
            for field in (
                "development_token_loss", "final_train_loss", "completed_training_steps",
                "training_seconds", "steps_per_second", "examples_per_second",
            ):
                values = [float(x) for x in json.loads(row[f"{field}_by_seed"])]
                require(len(values) == 2 and math.isclose(float(row[field]), mean(values)), f"{name}: {field} aggregate")

    def serialized_svg_text(name: str) -> list[str]:
        root = ET.parse(out / name).getroot()
        return ["".join(item.itertext()).strip() for item in root.iter() if item.tag.endswith("text") and "".join(item.itertext()).strip()]

    def validate_serialized_formulation_row_centers() -> None:
        root = ET.parse(out / "dashboard_06_formulation.svg").getroot()
        labels = []
        metric_columns: dict[float, list[tuple[float, str]]] = {}
        for item in root.iter():
            if not item.tag.endswith("text"):
                continue
            text = "".join(item.itertext()).strip()
            if re.fullmatch(r"\d{2}  F\d{2}  .+", text):
                labels.append((float(item.attrib["y"]), text))
            elif (
                "text-anchor: middle" in item.attrib.get("style", "")
                and "x" in item.attrib
                and "y" in item.attrib
            ):
                metric_columns.setdefault(float(item.attrib["x"]), []).append((float(item.attrib["y"]), text))
        require(len(labels) == FORMULATION_ROWS, f"serialized formulation labels: {len(labels)}")
        labels.sort()
        for row_index, ((_, text), row) in enumerate(zip(labels, formulation_tsv, strict=True), 1):
            expected = f"{row_index:02d}  {row['formulation_id']}  {row['factor_tuple']}"
            require(text == expected, f"serialized formulation label {row_index}: {text!r} != {expected!r}")
        metric_formats = [
            ("full_correct", ".0f"), ("zero_correct", ".0f"), ("correct_delta", "+.0f"),
            ("full_id_loss", ".3f"), ("zero_id_loss", ".3f"), ("id_loss_delta", "+.3f"),
            ("diffusion_fit_ratio", ".3f"), ("full_steps_per_second", ".2f"),
            ("zero_steps_per_second", ".2f"), ("throughput_ratio", ".3f"),
        ]
        columns = [sorted(items) for _, items in sorted(metric_columns.items())]
        require(
            len(columns) == len(metric_formats) and all(len(items) == FORMULATION_ROWS for items in columns),
            f"serialized formulation metric coverage: {[len(items) for items in columns]}",
        )
        checked = 0
        label_y = np.array([y for y, _ in labels])
        for (field, fmt), items in zip(metric_formats, columns, strict=True):
            metric_y = np.array([y for y, _ in items])
            baseline_offsets = label_y - metric_y
            require(
                float(np.ptp(baseline_offsets)) < 1e-3,
                f"serialized formulation row-center mismatch for {field}: {baseline_offsets.tolist()}",
            )
            for row_index, ((_, text), row) in enumerate(zip(items, formulation_tsv, strict=True), 1):
                expected = format(float(row[field]), fmt)
                require(text == expected, f"serialized formulation {field} row {row_index}: {text!r} != {expected!r}")
                checked += 1
        require(checked == FORMULATION_ROWS * len(metric_formats), f"serialized formulation row-center checks: {checked}")

    optimizer_artwork = serialized_svg_text("dashboard_04_optimizer_kl.svg")
    require("Development (2 seeds)" in optimizer_artwork and "Confirmation (4 seeds)" in optimizer_artwork, "optimizer partition labels")
    for name, expected_cells in (
        ("dashboard_04_optimizer_kl_development.tsv", 22),
        ("dashboard_04_optimizer_kl_confirmation.tsv", 3),
    ):
        with (out / name).open(encoding="utf-8", newline="") as handle:
            raw_rows = list(csv.DictReader(handle, delimiter="\t"))
        grouped = {}
        for row in raw_rows:
            grouped.setdefault((row["campaign"], row["cell_id"]), []).append(row)
        require(len(grouped) == expected_cells, f"{name}: artwork cell coverage")
        for key, rr in grouped.items():
            denominator = sum(int(row["denominator"]) for row in rr)
            expected = {
                rr[0]["config_label"],
                f"{sum(int(row['full_correct']) for row in rr)}/{denominator}",
                f"{sum(int(row['zero_correct']) for row in rr)}/{denominator}",
                f"{mean([float(row['full_id_loss']) for row in rr]):.4f}",
                f"{mean([float(row['zero_id_loss']) for row in rr]):.4f}",
                f"{mean([float(row['full_steps_per_second']) for row in rr]):.2f}",
                f"{mean([float(row['zero_steps_per_second']) for row in rr]):.2f}",
            }
            require(expected <= set(optimizer_artwork), f"optimizer artwork absolute fields {key}: {expected-set(optimizer_artwork)}")
    validate_serialized_formulation_row_centers()
    formulation_artwork = set(serialized_svg_text("dashboard_06_formulation.svg"))
    for row in formulation_tsv:
        expected = {
            f"{float(row['full_steps_per_second']):.2f}",
            f"{float(row['zero_steps_per_second']):.2f}",
            f"{float(row['throughput_ratio']):.3f}",
        }
        require(expected <= formulation_artwork, f"formulation artwork throughput {row['formulation_id']}: {expected-formulation_artwork}")
    for stem in DASHBOARD_STEMS:
        pdf = out / f"{stem}.pdf"
        require(len(re.findall(rb"/Type\s*/Page\b", pdf.read_bytes())) == 1, f"multipage PDF {pdf.name}")
        svg = out / f"{stem}.svg"; svg_root = ET.parse(svg).getroot(); svg_text = svg.read_text(encoding="utf-8")
        require(svg_root.tag.endswith("svg"), f"invalid SVG root {svg.name}")
        sizes = [float(x) for x in re.findall(r"font-size:\s*([0-9.]+)px", svg_text)]
        require(sizes and min(sizes) >= 7.0, f"{svg.name}: serialized font min {min(sizes, default=-1)}")
        require("DejaVu Sans" in svg_text, f"font missing {svg.name}")
        with Image.open(out / f"{stem}.png") as image:
            dpi = image.info.get("dpi", (0, 0)); require(all(abs(float(x)-400) < 1 for x in dpi), f"PNG DPI {stem}: {dpi}")
            pixels = np.asarray(image.convert("RGB")); require(not (np.any(pixels[0] < 250) or np.any(pixels[-1] < 250) or np.any(pixels[:, 0] < 250) or np.any(pixels[:, -1] < 250)), f"ink at PNG boundary {stem}")
    verify_existing_manifest(out)
    provenance = conference.load_json(out / "provenance.json")["dashboard_extension"]
    require(provenance["generator"]["sha256"] == conference.sha256(SCRIPT), "dashboard generator provenance hash")
    require(set(provenance["closed_consumed_input_manifest"]) == set(conference.PINNED_HASHES), "dashboard source manifest coverage")
    require(
        provenance["assertions"]["formulation_row_center_alignment"] == {
            "labels": FORMULATION_ROWS,
            "metric_columns": 10,
            "coordinate_pairs_checked": FORMULATION_ROWS * 10,
            "shared_y_limits": list(FORMULATION_Y_LIMITS),
            "serialized_svg_checked": True,
        },
        "formulation row-center provenance",
    )


def main() -> None:
    args = parse_args()
    src, screen, ext, dlms = load_all(args)
    repo_root = args.repo_root.resolve()
    candidate = args.output_dir if args.output_dir.is_absolute() else repo_root / args.output_dir
    out = Path(os.path.abspath(candidate))
    conference.assert_safe_output_path(out, repo_root)
    verify_existing_manifest(out)
    if args.verify_only:
        validate_dashboard_output(out)
        print("verified dashboard suite geometry/data/checksums and 56/56 pinned raw inputs; no outputs written")
        return
    require(args.force, "dashboard extension of the existing nonempty suite requires --force")
    p1 = endpoint_rows(src, screen, "p1"); p0 = endpoint_rows(src, screen, "p0")
    wide = wide_rows(ext); opt_dev, opt_conf = optimizer_rows(ext); batch = batch_rows(ext)
    formulations = formulation_rows(ext); dlms_raw = dlms_rows(dlms)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}.dashboard-stage-", dir=out.parent))
    try:
        for child in out.iterdir(): shutil.copy2(child, stage / child.name)
        for child in list(stage.iterdir()):
            if child.name.startswith("dashboard_"): child.unlink()
        setup_style()
        endpoint_dashboard(stage, p1, "p1", "dashboard_01_initial_p1_size_lr")
        endpoint_dashboard(stage, p0, "p0", "dashboard_02_initial_p0_size_lr")
        wide_dashboard(stage, wide)
        optimizer_dashboard(stage, opt_dev, opt_conf)
        batch_dashboard(stage, batch)
        formulation_dashboard(stage, formulations)
        dlms_dashboard(stage, dlms_raw)
        top_dashboards(stage, p1, p0, wide, dlms_raw)
        update_readme(stage / "README.md")
        update_provenance(stage / "provenance.json", src)
        write_checksums(stage)
        for child in stage.iterdir(): child.chmod(0o644)
        stage.chmod(0o755)
        validate_dashboard_output(stage)
        method = conference.install_staged_output(stage, out)
        print(f"rendered 8 dashboards, 12 exact TSVs; 56/56 inputs pinned; installed via {method}: {out}")
    finally:
        if stage.exists():
            for child in stage.iterdir():
                if child.is_file() and not child.is_symlink(): child.unlink()
            stage.rmdir()


if __name__ == "__main__":
    main()
