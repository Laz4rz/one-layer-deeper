#!/usr/bin/env python3
"""Create a conference-style figure pack for the direct fixed-loop campaign."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter


DEFAULT_STAGE_C_ROOT = Path(
    "/fsx/mikolaj/runs/one-layer-deeper/"
    "direct-fixed-loop-stage-c-all-tasks-20260807-040837"
)
DEFAULT_DIFFUSION_ROOT = Path(
    "/fsx/mikolaj/runs/one-layer-deeper/"
    "current-contract-scaling-grid-20260806-050626-eval/results/scaling"
)
DEFAULT_OUTPUT_DIR = Path(
    "docs/experiments/figures/direct-fixed-loop-campaign-20260807"
)

EASY_TASKS = ["e1", "e2", "e3", "e4", "e5"]
MEDIUM_TASKS = ["m1", "m2", "m3", "m4", "m5"]
ALL_TASKS = EASY_TASKS + MEDIUM_TASKS
RECURRENCES = [1, 2, 4, 8, 16, 32]

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
SKY = "#56B4E9"
GOLD = "#E69F00"
PURPLE = "#CC79A7"
BLACK = "#202124"
GRAY = "#6B7280"
LIGHT_GRAY = "#D1D5DB"
GRID = "#E5E7EB"
TASK_COLORS = [BLUE, ORANGE, GREEN, PURPLE, GOLD]
METHOD_COLORS = {
    "Direct recurrent": BLUE,
    "Masked p0": ORANGE,
    "Uniform p1": GREEN,
}
METHOD_ORDER = ["Direct recurrent", "Masked p0", "Uniform p1"]
SEED_OFFSETS = {17: -0.12, 31: 0.0, 53: 0.12}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean_sd(values: Iterable[float]) -> tuple[float, float]:
    values = list(values)
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def pct(value: str | float) -> float:
    return 100.0 * float(value)


def task_label(task: str) -> str:
    return task.upper()


def percent_tick(value: float, _position: int) -> str:
    if value >= 10:
        return f"{value:.0f}"
    if value >= 1:
        return f"{value:g}"
    if value >= 0.1:
        return f"{value:.1f}"
    return f"{value:.2f}"


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "figure.titlesize": 13.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": "#9CA3AF",
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "axes.labelcolor": BLACK,
            "text.color": BLACK,
            "grid.color": GRID,
            "grid.linewidth": 0.65,
            "grid.alpha": 1.0,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def add_title(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.suptitle(title, x=0.02, y=0.985, ha="left", va="top", fontweight="bold")
    fig.text(0.02, 0.94, subtitle, ha="left", va="top", fontsize=8.0, color="#4B5563")


def add_footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.02, 0.012, text, ha="left", va="bottom", fontsize=6.4, color="#6B7280")


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    outputs = []
    for suffix, kwargs in (
        ("pdf", {"bbox_inches": "tight"}),
        ("svg", {"bbox_inches": "tight"}),
        ("png", {"bbox_inches": "tight", "dpi": 300}),
    ):
        path = output_dir / f"{stem}.{suffix}"
        fig.savefig(path, **kwargs)
        outputs.append(path)
    plt.close(fig)
    return outputs


def keyed_rows(rows: list[dict[str, str]], fields: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in result:
            raise ValueError(f"duplicate key {key}")
        result[key] = row
    return result


def build_final_native_rows(seed_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in seed_rows:
        if row["checkpoint_label"] != "f100":
            continue
        if int(row["inference_recurrence"]) != int(row["train_recurrence"]):
            continue
        rows.append(
            {
                "task": row["task_id"],
                "seed": int(row["seed"]),
                "train_recurrence": int(row["train_recurrence"]),
                "train_accuracy": float(row["train_accuracy"]),
                "test_accuracy": float(row["test_accuracy"]),
                "ood_accuracy": float(row["ood_accuracy"]),
                "heldout_accuracy": float(row["heldout_mean_accuracy"]),
            }
        )
    expected = {(task, seed) for task in ALL_TASKS for seed in SEED_OFFSETS}
    observed = {(str(row["task"]), int(row["seed"])) for row in rows}
    if observed != expected:
        raise ValueError(f"final/native coverage mismatch: missing={expected-observed}, extra={observed-expected}")
    return sorted(rows, key=lambda row: (ALL_TASKS.index(str(row["task"])), int(row["seed"])))


def group_final(final_rows: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in final_rows:
        grouped[str(row["task"])].append(row)
    return grouped


def draw_seed_interval_panel(
    ax: plt.Axes,
    tasks: list[str],
    grouped: dict[str, list[dict[str, object]]],
    color: str,
    xlim: tuple[float, float],
    title: str,
    decimals: int,
) -> None:
    positions = np.arange(len(tasks))[::-1]
    for y, task in zip(positions, tasks):
        values = [100.0 * float(row["heldout_accuracy"]) for row in grouped[task]]
        seeds = [int(row["seed"]) for row in grouped[task]]
        mean, sd = mean_sd(values)
        for seed, value in zip(seeds, values):
            ax.scatter(value, y + SEED_OFFSETS[seed], s=13, color=color, alpha=0.33, linewidth=0, zorder=2)
        ax.errorbar(mean, y, xerr=sd, fmt="none", ecolor=color, elinewidth=1.3, capsize=2.4, zorder=3)
        ax.scatter(mean, y, s=34, color=color, edgecolor="white", linewidth=0.7, zorder=4)
        label = f"{mean:.{decimals}f}%"
        ax.annotate(label, (mean, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=6.7, color=BLACK)
    ax.set_yticks(positions, [task_label(task) for task in tasks])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(tasks) - 0.4)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("Held-out strict accuracy (%)  ↑")
    ax.set_title(title, loc="left", fontweight="bold", pad=6)


def figure_generalization_gap(
    output_dir: Path, final_rows: list[dict[str, object]]
) -> list[Path]:
    grouped = group_final(final_rows)
    fig = plt.figure(figsize=(7.2, 5.65))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.18], hspace=0.58, wspace=0.35)
    easy_ax = fig.add_subplot(grid[0, 0])
    medium_ax = fig.add_subplot(grid[0, 1])
    gap_ax = fig.add_subplot(grid[1, :])

    draw_seed_interval_panel(easy_ax, EASY_TASKS, grouped, BLUE, (0, 6.1), "a  Easy tasks", 2)
    draw_seed_interval_panel(medium_ax, MEDIUM_TASKS, grouped, ORANGE, (0, 0.36), "b  Medium tasks", 3)

    positions = np.arange(len(ALL_TASKS))[::-1]
    for y, task in zip(positions, ALL_TASKS):
        train_mean = statistics.mean(100.0 * float(row["train_accuracy"]) for row in grouped[task])
        heldout_mean = statistics.mean(100.0 * float(row["heldout_accuracy"]) for row in grouped[task])
        color = BLUE if task.startswith("e") else ORANGE
        gap_ax.plot([heldout_mean, train_mean], [y, y], color=LIGHT_GRAY, linewidth=1.35, zorder=1)
        gap_ax.scatter(heldout_mean, y, s=31, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        gap_ax.scatter(train_mean, y, s=30, marker="s", facecolor="white", edgecolor=color, linewidth=1.35, zorder=3)
    gap_ax.axvline(1.0, color=GRAY, linestyle=(0, (3, 2)), linewidth=0.8, zorder=0)
    gap_ax.text(1.06, len(ALL_TASKS) - 0.85, "1%", fontsize=6.5, color=GRAY, va="top")
    gap_ax.set_xscale("log")
    gap_ax.set_xlim(0.02, 120)
    gap_ax.xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1, 3, 10, 30, 100]))
    gap_ax.xaxis.set_major_formatter(FuncFormatter(percent_tick))
    gap_ax.set_yticks(positions, [task_label(task) for task in ALL_TASKS])
    gap_ax.set_ylim(-0.6, len(ALL_TASKS) - 0.4)
    gap_ax.grid(axis="x", which="major")
    gap_ax.set_axisbelow(True)
    gap_ax.set_xlabel("Strict accuracy (%) — logarithmic scale")
    gap_ax.set_title("c  Training-to-held-out gap spans two to four orders of magnitude", loc="left", fontweight="bold", pad=6)
    add_title(
        fig,
        "High training accuracy does not transfer to held-out tasks",
        "Final checkpoint, native recurrence, complete splits • top: seed points and mean ±1 SD • bottom: open squares = train; filled circles = held-out",
    )
    add_footer(fig, "Held-out = equal-weight mean of public ID-test and OOD strict accuracy. Easy: 60 s; Medium: 600 s.")
    fig.subplots_adjust(left=0.09, right=0.985, top=0.865, bottom=0.115)
    return save_figure(fig, output_dir, "figure1_generalization_gap")


def figure_recurrence_saturation(
    output_dir: Path, seed_rows: list[dict[str, str]]
) -> tuple[list[Path], list[dict[str, object]]]:
    recurrence_rows: list[dict[str, object]] = []
    for row in seed_rows:
        if row["checkpoint_label"] != "f100":
            continue
        recurrence_rows.append(
            {
                "task": row["task_id"],
                "seed": int(row["seed"]),
                "train_recurrence": int(row["train_recurrence"]),
                "inference_recurrence": int(row["inference_recurrence"]),
                "train_accuracy": float(row["train_accuracy"]),
                "heldout_accuracy": float(row["heldout_mean_accuracy"]),
            }
        )
    expected = len(ALL_TASKS) * len(SEED_OFFSETS) * len(RECURRENCES)
    if len(recurrence_rows) != expected:
        raise ValueError(f"expected {expected} final-checkpoint recurrence rows, found {len(recurrence_rows)}")

    lookup: dict[tuple[str, int, int], dict[str, object]] = {}
    for row in recurrence_rows:
        key = (str(row["task"]), int(row["seed"]), int(row["inference_recurrence"]))
        if key in lookup:
            raise ValueError(f"duplicate recurrence key {key}")
        lookup[key] = row

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.25), sharex=True)
    panels = [
        (axes[0, 0], EASY_TASKS, "train_accuracy", (0, 105), "a  Easy — full train"),
        (axes[0, 1], EASY_TASKS, "heldout_accuracy", (0, 6.0), "b  Easy — held-out"),
        (axes[1, 0], MEDIUM_TASKS, "train_accuracy", (0, 105), "c  Medium — full train"),
        (axes[1, 1], MEDIUM_TASKS, "heldout_accuracy", (0, 0.35), "d  Medium — held-out"),
    ]
    seeds = sorted(SEED_OFFSETS)
    for ax, tasks, metric, ylim, title in panels:
        for task_index, task in enumerate(tasks):
            color = TASK_COLORS[task_index]
            raw_by_seed = []
            for seed in seeds:
                values = [100.0 * float(lookup[(task, seed, recurrence)][metric]) for recurrence in RECURRENCES]
                raw_by_seed.append(values)
                ax.plot(RECURRENCES, values, color=color, alpha=0.11, linewidth=0.75, zorder=1)
            array = np.asarray(raw_by_seed)
            means = array.mean(axis=0)
            sds = array.std(axis=0, ddof=1)
            ax.fill_between(RECURRENCES, np.maximum(0, means - sds), means + sds, color=color, alpha=0.09, linewidth=0)
            ax.plot(RECURRENCES, means, color=color, linewidth=1.65, marker="o", markersize=2.9, label=task_label(task), zorder=3)
            native = int(lookup[(task, seeds[0], RECURRENCES[0])]["train_recurrence"])
            native_index = RECURRENCES.index(native)
            ax.scatter(native, means[native_index], s=47, facecolor="white", edgecolor=color, linewidth=1.45, zorder=4)
            if metric == "heldout_accuracy":
                easy_label_positions = {"e1": 4.08, "e3": 1.04, "e2": 0.72, "e5": 0.36, "e4": 0.08}
                label_y = easy_label_positions.get(task, means[-1])
                ax.annotate(
                    task_label(task),
                    (RECURRENCES[-1], means[-1]),
                    xytext=(34.5, label_y),
                    textcoords="data",
                    ha="left",
                    va="center",
                    fontsize=6.8,
                    color=color,
                    fontweight="bold",
                    clip_on=False,
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.65, "shrinkA": 0, "shrinkB": 0},
                )
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.86, 41)
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontweight="bold", pad=6)
        ax.grid(axis="both", which="major")
        ax.set_axisbelow(True)
        ax.set_ylabel("Strict accuracy (%)")
        ax.xaxis.set_major_locator(FixedLocator(RECURRENCES))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{int(value)}" if value in RECURRENCES else ""))
    for ax in axes[1, :]:
        ax.set_xlabel("Inference recurrence")
    native_handle = Line2D([], [], marker="o", markersize=6, markerfacecolor="white", markeredgecolor=BLACK, linestyle="none", label="Training-matched recurrence")
    fig.legend(handles=[native_handle], loc="lower center", bbox_to_anchor=(0.5, 0.045), ncol=1)

    add_title(
        fig,
        "Extra recurrent passes trade away fit rather than improve generalization",
        "Final checkpoint • thin paths are individual seeds; solid lines are three-seed means; bands show ±1 SD; held-out curves are directly labelled",
    )
    add_footer(fig, "Open circles mark the recurrence used during training. Panel scales are shared within metric/task family and labelled explicitly.")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.865, bottom=0.14, hspace=0.42, wspace=0.25)
    return save_figure(fig, output_dir, "figure2_recurrence_saturation"), recurrence_rows


def build_selection_replication(
    finalists: list[dict[str, str]], seed_rows: list[dict[str, str]]
) -> list[dict[str, object]]:
    by_key: dict[tuple[str, str, int], list[dict[str, str]]] = defaultdict(list)
    final_native: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in seed_rows:
        key = (row["task_id"], row["checkpoint_label"], int(row["inference_recurrence"]))
        by_key[key].append(row)
        if row["checkpoint_label"] == "f100" and int(row["inference_recurrence"]) == int(row["train_recurrence"]):
            final_native[row["task_id"]].append(row)

    output = []
    for finalist in finalists:
        task = finalist["task_id"]
        checkpoint = finalist["checkpoint_label"]
        native = int(finalist["train_recurrence"])
        matched = by_key[(task, checkpoint, native)]
        if len(matched) != 3:
            raise ValueError(f"expected three matched replication rows for {(task, checkpoint, native)}, found {len(matched)}")
        replicated_by_seed = {int(row["seed"]): float(row["heldout_mean_accuracy"]) for row in matched}
        if set(replicated_by_seed) != set(SEED_OFFSETS):
            raise ValueError(f"replication seed coverage mismatch for {(task, checkpoint, native)}: {sorted(replicated_by_seed)}")
        replicated = [replicated_by_seed[seed] for seed in sorted(SEED_OFFSETS)]
        final_values = [float(row["heldout_mean_accuracy"]) for row in final_native[task]]
        replicated_mean, replicated_sd = mean_sd(replicated)
        final_mean, final_sd = mean_sd(final_values)
        output.append(
            {
                "task": task,
                "selected_checkpoint": checkpoint,
                "native_recurrence": native,
                "screen_heldout_accuracy": float(finalist["heldout_mean_accuracy"]),
                "replicated_matched_heldout_mean": replicated_mean,
                "replicated_matched_heldout_sample_sd": replicated_sd,
                "replicated_final_heldout_mean": final_mean,
                "replicated_final_heldout_sample_sd": final_sd,
                "replicated_seed_17": replicated[0],
                "replicated_seed_31": replicated[1],
                "replicated_seed_53": replicated[2],
            }
        )
    return sorted(output, key=lambda row: ALL_TASKS.index(str(row["task"])))


def figure_selection_replication(
    output_dir: Path, rows: list[dict[str, object]]
) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45))
    for ax, tasks, xlim, title, decimals in (
        (axes[0], EASY_TASKS, (0, 6.1), "a  Easy tasks", 2),
        (axes[1], MEDIUM_TASKS, (0, 1.45), "b  Medium tasks", 3),
    ):
        positions = np.arange(len(tasks))[::-1]
        row_by_task = {str(row["task"]): row for row in rows}
        for y, task in zip(positions, tasks):
            row = row_by_task[task]
            screen = pct(float(row["screen_heldout_accuracy"]))
            replicated = pct(float(row["replicated_matched_heldout_mean"]))
            sd = pct(float(row["replicated_matched_heldout_sample_sd"]))
            raw = [pct(float(row[f"replicated_seed_{seed}"])) for seed in sorted(SEED_OFFSETS)]
            ax.plot([replicated, screen], [y, y], color=LIGHT_GRAY, linewidth=1.4, zorder=1)
            for seed, value in zip(sorted(SEED_OFFSETS), raw):
                ax.scatter(value, y + SEED_OFFSETS[seed], s=12, color=BLUE, alpha=0.30, linewidth=0, zorder=2)
            ax.errorbar(replicated, y, xerr=sd, fmt="none", ecolor=BLUE, elinewidth=1.25, capsize=2.3, zorder=3)
            ax.scatter(replicated, y, s=34, color=BLUE, edgecolor="white", linewidth=0.7, zorder=4)
            ax.scatter(screen, y, s=39, marker="D", color=ORANGE, edgecolor="white", linewidth=0.7, zorder=4)
            delta = replicated - screen
            ax.annotate(f"{delta:+.{decimals}f} pp", (max(screen, replicated), y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=6.3, color=GRAY)
        ax.set_yticks(positions, [task_label(task) for task in tasks])
        ax.set_ylim(-0.6, len(tasks) - 0.4)
        ax.set_xlim(*xlim)
        ax.set_xlabel("Held-out strict accuracy (%)  ↑")
        ax.set_title(title, loc="left", fontweight="bold", pad=6)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    fig.legend(
        handles=[
            Line2D([], [], marker="D", markersize=5.2, markerfacecolor=ORANGE, markeredgecolor="white", linestyle="none", label="Selected public screen (one run)"),
            Line2D([], [], marker="o", markersize=5.2, markerfacecolor=BLUE, markeredgecolor="white", linestyle="none", label="Matched checkpoint replication (mean ± SD, n=3)"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        ncol=2,
        columnspacing=1.2,
    )
    add_title(
        fig,
        "Public-screen winners regress under full-split seeded replication",
        "The replicated point uses the same checkpoint fraction and native recurrence selected in Stage A/B; blue points are seeds",
    )
    add_footer(fig, "Screen evaluations capped each split at 512 examples; replication evaluates every public train/ID/OOD example. Δ is replicated minus screen.")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.81, bottom=0.23, wspace=0.34)
    return save_figure(fig, output_dir, "figure3_selection_replication")


def build_cross_family_rows(
    final_rows: list[dict[str, object]],
    diffusion_runs: list[dict[str, str]],
    diffusion_best: list[dict[str, str]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for row in final_rows:
        if row["task"] not in ("e1", "e3"):
            continue
        output.append(
            {
                "task": row["task"],
                "method": "Direct recurrent",
                "seed": row["seed"],
                "train_accuracy": row["train_accuracy"],
                "heldout_accuracy": row["heldout_accuracy"],
                "selection_note": "Stage C finalist; final checkpoint; native recurrence",
            }
        )

    wanted_best = [row for row in diffusion_best if row["task"] in ("e1", "e3")]
    if len(wanted_best) != 4:
        raise ValueError(f"expected four selected diffusion rows for E1/E3, found {len(wanted_best)}")
    for best in wanted_best:
        task = best["task"]
        endpoint = best["endpoint"]
        method = "Masked p0" if endpoint == "masked-p0" else "Uniform p1"
        matches = [
            row
            for row in diffusion_runs
            if row["task"] == task
            and row["endpoint"] == endpoint
            and int(row["depth"]) == int(best["depth"])
            and int(row["width"]) == int(best["width"])
            and math.isclose(float(row["learning_rate"]), float(best["learning_rate"]), rel_tol=1e-9, abs_tol=1e-12)
        ]
        if len(matches) != 3:
            raise ValueError(f"expected three diffusion seed rows for {task}/{endpoint}, found {len(matches)}")
        for row in matches:
            output.append(
                {
                    "task": task,
                    "method": method,
                    "seed": int(row["seed"]),
                    "train_accuracy": float(row["train_strict"]),
                    "heldout_accuracy": float(row["heldout_strict"]),
                    "selection_note": f"Grid-selected {endpoint}; depth={best['depth']}; width={best['width']}; lr={best['learning_rate']}",
                }
            )
    expected = {(task, method, seed) for task in ("e1", "e3") for method in METHOD_ORDER for seed in SEED_OFFSETS}
    observed = {(str(row["task"]), str(row["method"]), int(row["seed"])) for row in output}
    if observed != expected:
        raise ValueError(f"cross-family coverage mismatch: missing={expected-observed}, extra={observed-expected}")
    return sorted(output, key=lambda row: (("e1", "e3").index(str(row["task"])), METHOD_ORDER.index(str(row["method"])), int(row["seed"])))


def figure_cross_family(output_dir: Path, rows: list[dict[str, object]]) -> list[Path]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["task"]), str(row["method"]))].append(row)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharey=True)
    for row_index, task in enumerate(("e1", "e3")):
        for col_index, metric in enumerate(("train_accuracy", "heldout_accuracy")):
            ax = axes[row_index, col_index]
            for method_index, method in enumerate(METHOD_ORDER):
                method_rows = grouped[(task, method)]
                values = [100.0 * float(row[metric]) for row in method_rows]
                mean, sd = mean_sd(values)
                color = METHOD_COLORS[method]
                for row in method_rows:
                    seed = int(row["seed"])
                    ax.scatter(method_index + SEED_OFFSETS[seed], 100.0 * float(row[metric]), s=18, color=color, alpha=0.34, linewidth=0, zorder=2)
                ax.errorbar(method_index, mean, yerr=sd, fmt="none", ecolor=color, elinewidth=1.3, capsize=2.5, zorder=3)
                ax.scatter(method_index, mean, s=42, marker="D", color=color, edgecolor="white", linewidth=0.7, zorder=4)
                label = f"{mean:.2f}" if mean < 10 else f"{mean:.1f}"
                label_offset = -13 if mean > 85 else 6
                label_va = "top" if mean > 85 else "bottom"
                ax.annotate(label, (method_index, mean), xytext=(0, label_offset), textcoords="offset points", ha="center", va=label_va, fontsize=6.5, color=BLACK)
            ax.set_yscale("log")
            ax.set_ylim(0.25, 130)
            ax.yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30, 100]))
            ax.yaxis.set_major_formatter(FuncFormatter(percent_tick))
            ax.set_xlim(-0.45, 2.45)
            ax.set_xticks(range(3), ["Direct\nrecurrent", "Masked\np0", "Uniform\np1"])
            ax.grid(axis="y", which="major")
            ax.set_axisbelow(True)
            panel = chr(ord("a") + row_index * 2 + col_index)
            split = "Full train" if metric == "train_accuracy" else "Held-out"
            ax.set_title(f"{panel}  {task_label(task)} — {split}", loc="left", fontweight="bold", pad=6)
            if col_index == 0:
                ax.set_ylabel("Strict accuracy (%) — log scale")
    add_title(
        fig,
        "Direct recurrence fits more completely, but does not generalize better",
        "Selected E1/E3 configurations • three raw training seeds per method; diamonds are means and whiskers show ±1 sample SD",
    )
    add_footer(fig, "Context only: every method was hyperparameter-selected over a different grid. This is not a paired significance comparison.")
    fig.subplots_adjust(left=0.09, right=0.985, top=0.855, bottom=0.11, hspace=0.40, wspace=0.16)
    return save_figure(fig, output_dir, "figure4_cross_family_context")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-c-root", type=Path, default=DEFAULT_STAGE_C_ROOT)
    parser.add_argument("--diffusion-root", type=Path, default=DEFAULT_DIFFUSION_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    stage_c_root = args.stage_c_root.resolve()
    diffusion_root = args.diffusion_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    source_paths = {
        "stage_c_seed_results": stage_c_root / "analysis/seed-results.tsv",
        "stage_c_finalists": stage_c_root / "configs/stage-c-finalists.tsv",
        "diffusion_runs": diffusion_root / "runs.tsv",
        "diffusion_best": diffusion_root / "best-overall.tsv",
    }
    for label, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing {label}: {path}")

    seed_rows = read_tsv(source_paths["stage_c_seed_results"])
    finalists = read_tsv(source_paths["stage_c_finalists"])
    diffusion_runs = read_tsv(source_paths["diffusion_runs"])
    diffusion_best = read_tsv(source_paths["diffusion_best"])

    final_rows = build_final_native_rows(seed_rows)
    selection_rows = build_selection_replication(finalists, seed_rows)
    cross_family_rows = build_cross_family_rows(final_rows, diffusion_runs, diffusion_best)

    set_style()
    generated: list[Path] = []
    generated.extend(figure_generalization_gap(output_dir, final_rows))
    recurrence_figures, recurrence_rows = figure_recurrence_saturation(output_dir, seed_rows)
    generated.extend(recurrence_figures)
    generated.extend(figure_selection_replication(output_dir, selection_rows))
    generated.extend(figure_cross_family(output_dir, cross_family_rows))

    final_path = data_dir / "final-native-seeds.tsv"
    write_tsv(
        final_path,
        final_rows,
        ["task", "seed", "train_recurrence", "train_accuracy", "test_accuracy", "ood_accuracy", "heldout_accuracy"],
    )
    generated.append(final_path)

    recurrence_path = data_dir / "recurrence-final-checkpoint-seeds.tsv"
    write_tsv(
        recurrence_path,
        recurrence_rows,
        ["task", "seed", "train_recurrence", "inference_recurrence", "train_accuracy", "heldout_accuracy"],
    )
    generated.append(recurrence_path)

    selection_path = data_dir / "selection-replication.tsv"
    write_tsv(
        selection_path,
        selection_rows,
        [
            "task",
            "selected_checkpoint",
            "native_recurrence",
            "screen_heldout_accuracy",
            "replicated_matched_heldout_mean",
            "replicated_matched_heldout_sample_sd",
            "replicated_final_heldout_mean",
            "replicated_final_heldout_sample_sd",
            "replicated_seed_17",
            "replicated_seed_31",
            "replicated_seed_53",
        ],
    )
    generated.append(selection_path)

    cross_path = data_dir / "cross-family-seeds.tsv"
    write_tsv(
        cross_path,
        cross_family_rows,
        ["task", "method", "seed", "train_accuracy", "heldout_accuracy", "selection_note"],
    )
    generated.append(cross_path)

    notes_path = output_dir / "README.md"
    notes_path.write_text(
        "# Direct fixed-loop conference figures\n\n"
        "All percentages are strict exact-match accuracy. Held-out is the equal-weight mean of public ID-test and OOD accuracy. "
        "Whiskers are one sample standard deviation across the three training seeds 17, 31, and 53; translucent points or paths are the raw seeds.\n\n"
        "- Figure 1: complete-split final/native recurrent results and the train-to-held-out gap.\n"
        "- Figure 2: final-checkpoint recurrence saturation. Open circles mark each model's training recurrence.\n"
        "- Figure 3: the one-run public screen against the three-seed, full-split replication at the same selected checkpoint and recurrence.\n"
        "- Figure 4: grid-selected direct recurrent, corrected masked-p0, and corrected uniform-p1 context on E1/E3. It is not a paired comparison.\n\n"
        "The public ID/OOD splits informed architecture/checkpoint selection, so these public results are selection-biased and are not hidden-test estimates.\n",
        encoding="utf-8",
    )
    generated.append(notes_path)

    provenance_path = output_dir / "provenance.json"
    provenance = {
        "title": "Direct fixed-loop recurrent campaign conference figure pack",
        "generated_by": str(Path(__file__).resolve()),
        "source_artifacts": {
            label: {"path": str(path), "sha256": sha256(path)} for label, path in source_paths.items()
        },
        "definitions": {
            "strict_accuracy": "exact answer equality",
            "heldout_accuracy": "equal-weight mean of public ID-test and OOD strict accuracy",
            "whiskers": "one sample standard deviation across training seeds 17, 31, and 53",
            "selection_caveat": "public ID/OOD results informed configuration selection; these are not independent hidden-test estimates",
        },
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    generated.append(provenance_path)

    checksum_path = output_dir / "SHA256SUMS"
    checksum_lines = [f"{sha256(path)}  {path.relative_to(output_dir)}" for path in sorted(generated)]
    checksum_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    print(json.dumps({"output_dir": str(output_dir), "generated": len(generated) + 1}, indent=2))


if __name__ == "__main__":
    main()
