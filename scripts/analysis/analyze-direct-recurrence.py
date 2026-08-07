#!/usr/bin/env python3
"""Aggregate direct recurrence versus DLM/LDDM sweeps and draw honest SVGs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import html
import json
import math
from pathlib import Path


COLORS = {
    "feedforward": "#111827",
    "fixed_loop": "#2563eb",
    "ut_act": "#7c3aed",
    "deq": "#db2777",
    "deep_thinking_recall": "#059669",
    "huginn": "#d97706",
    "dlm_p0": "#64748b",
    "lddm_p0": "#0891b2",
    "dlm_p1": "#a16207",
    "lddm_p1": "#dc2626",
}
LABELS = {
    "feedforward": "Feed-forward",
    "fixed_loop": "Fixed loop",
    "ut_act": "UT + ACT",
    "deq": "DEQ",
    "deep_thinking_recall": "Deep Thinking",
    "huginn": "Huginn",
    "dlm_p0": "DLM p0",
    "lddm_p0": "L-DLM p0",
    "dlm_p1": "DLM p1",
    "lddm_p1": "L-DLM p1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-a-direct", required=True, type=Path)
    parser.add_argument("--stage-a-comparators", required=True, type=Path)
    parser.add_argument("--stage-b", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def family_key(row: dict[str, str]) -> str:
    return row["family"]


def native_setting(config: dict[str, str]) -> tuple[str, int]:
    if config["model_kind"] == "diffusion":
        return "adaptive", 4
    if config["family"] == "feedforward":
        return "forward", int(config["blocks"])
    return "forward", int(config["train_recurrence"])


def build_run_rows(root: Path, campaign: str) -> tuple[list[dict], list[dict]]:
    training = read_tsv(root / "training-summary.tsv")
    evaluation = read_tsv(root / "evaluation-summary.tsv")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in evaluation:
        grouped[row["run_id"]].append(row)
    run_rows = []
    eval_rows = []
    for config in training:
        run_id = config["run_id"]
        method, budget = native_setting(config)
        native = [
            row for row in grouped[run_id]
            if row["method"] == method and int(row["budget"]) == budget
        ]
        native_scores = {
            split: float(next(row for row in native if row["split"] == split)["strict_accuracy"])
            for split in ("train", "test", "ood")
        }
        best = None
        best_train = None
        settings = {(row["method"], int(row["budget"])) for row in grouped[run_id]}
        for candidate_method, candidate_budget in settings:
            cells = [
                row for row in grouped[run_id]
                if row["method"] == candidate_method
                and int(row["budget"]) == candidate_budget
            ]
            test = float(next(row for row in cells if row["split"] == "test")["strict_accuracy"])
            ood = float(next(row for row in cells if row["split"] == "ood")["strict_accuracy"])
            candidate = ((test + ood) / 2, test, ood, candidate_method, candidate_budget)
            if best is None or candidate > best:
                best = candidate
            train = float(next(row for row in cells if row["split"] == "train")["strict_accuracy"])
            train_candidate = (
                train, (test + ood) / 2, test, ood, candidate_method,
                candidate_budget,
            )
            if best_train is None or train_candidate > best_train:
                best_train = train_candidate
        assert best is not None
        assert best_train is not None
        run_rows.append(
            {
                "campaign": campaign,
                "run_id": run_id,
                "model_kind": config["model_kind"],
                "family": family_key(config),
                "variant": config["variant"],
                "width": int(config["width"]),
                "blocks": int(config["blocks"]),
                "train_recurrence": int(config["train_recurrence"] or 0),
                "learning_rate": float(config["learning_rate"]),
                "parameters": int(config["parameters"]),
                "final_training_objective": float(config["final_loss"]),
                "training_seconds": float(config["training_seconds"]),
                "native_method": method,
                "native_budget": budget,
                "native_train_accuracy": native_scores["train"],
                "native_test_accuracy": native_scores["test"],
                "native_ood_accuracy": native_scores["ood"],
                "native_heldout_accuracy": (
                    native_scores["test"] + native_scores["ood"]
                ) / 2,
                "best_heldout_accuracy": best[0],
                "best_test_accuracy": best[1],
                "best_ood_accuracy": best[2],
                "best_method": best[3],
                "best_budget": best[4],
                "best_train_accuracy": best_train[0],
                "heldout_at_best_train": best_train[1],
                "test_at_best_train": best_train[2],
                "ood_at_best_train": best_train[3],
                "best_train_method": best_train[4],
                "best_train_budget": best_train[5],
            }
        )
        for row in grouped[run_id]:
            eval_rows.append(
                {
                    "campaign": campaign,
                    "run_id": run_id,
                    "model_kind": config["model_kind"],
                    "family": family_key(config),
                    "variant": config["variant"],
                    "width": int(config["width"]),
                    "blocks": int(config["blocks"]),
                    "train_recurrence": int(config["train_recurrence"] or 0),
                    "learning_rate": float(config["learning_rate"]),
                    "parameters": int(config["parameters"]),
                    "method": row["method"],
                    "budget": int(row["budget"]),
                    "split": row["split"],
                    "strict_accuracy": float(row["strict_accuracy"]),
                    "loss": float(row["loss"]) if row["loss"] else "",
                    "seconds": float(row["seconds"]),
                    "milliseconds_per_example": (
                        float(row["milliseconds_per_example"])
                        if row["milliseconds_per_example"] else ""
                    ),
                    "dense_block_evaluations": (
                        float(row["dense_block_evaluations"])
                        if row["dense_block_evaluations"] else ""
                    ),
                    "logical_block_evaluations": (
                        float(row["logical_block_evaluations"])
                        if row["logical_block_evaluations"] else ""
                    ),
                    "mean_token_updates": (
                        float(row["mean_token_updates"])
                        if row["mean_token_updates"] else ""
                    ),
                    "forward_nfe": float(row["forward_nfe"]) if row["forward_nfe"] else "",
                    "forward_residual": (
                        float(row["forward_residual"])
                        if row["forward_residual"] else ""
                    ),
                }
            )
    return run_rows, eval_rows


def svg_open(width: int, height: int, title: str, description: str) -> list[str]:
    return [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' role='img' aria-labelledby='title desc'>",
        f"<title id='title'>{html.escape(title)}</title>",
        f"<desc id='desc'>{html.escape(description)}</desc>",
        "<rect width='100%' height='100%' fill='white'/>",
        f"<text x='24' y='30' font-family='sans-serif' font-size='20' font-weight='700'>{html.escape(title)}</text>",
        f"<text x='24' y='51' font-family='sans-serif' font-size='11' fill='#555'>{html.escape(description)}</text>",
    ]


def draw_panel(
    parts: list[str],
    *,
    x0: float,
    y0: float,
    width: float,
    height: float,
    title: str,
    x_values: list[float],
    x_labels: list[str],
    y_max: float,
    y_label: str,
) -> tuple:
    left, right, top, bottom = 58, 16, 32, 48
    plot_left, plot_right = x0 + left, x0 + width - right
    plot_top, plot_bottom = y0 + top, y0 + height - bottom
    parts.append(f"<text x='{plot_left}' y='{y0 + 18}' font-family='sans-serif' font-size='14' font-weight='700'>{html.escape(title)}</text>")
    for index in range(5):
        value = y_max * index / 4
        y = plot_bottom - (plot_bottom - plot_top) * index / 4
        parts.append(f"<line x1='{plot_left}' y1='{y:.2f}' x2='{plot_right}' y2='{y:.2f}' stroke='#e5e7eb'/>")
        parts.append(f"<text x='{plot_left - 7}' y='{y + 4:.2f}' text-anchor='end' font-family='sans-serif' font-size='10' fill='#555'>{100 * value:.1f}%</text>")
    x_min, x_max = min(x_values), max(x_values)
    def xp(value: float) -> float:
        if x_max == x_min:
            return (plot_left + plot_right) / 2
        return plot_left + (value - x_min) * (plot_right - plot_left) / (x_max - x_min)
    def yp(value: float) -> float:
        return plot_bottom - min(max(value, 0), y_max) * (plot_bottom - plot_top) / y_max
    for value, label in zip(x_values, x_labels, strict=True):
        x = xp(value)
        parts.append(f"<text x='{x:.2f}' y='{plot_bottom + 18}' text-anchor='middle' font-family='sans-serif' font-size='10' fill='#555'>{html.escape(label)}</text>")
    parts.append(f"<text x='{plot_left - 42}' y='{(plot_top + plot_bottom) / 2:.2f}' transform='rotate(-90 {plot_left - 42} {(plot_top + plot_bottom) / 2:.2f})' text-anchor='middle' font-family='sans-serif' font-size='10'>{html.escape(y_label)}</text>")
    return xp, yp, plot_left, plot_right, plot_top, plot_bottom


def legend(parts: list[str], families: list[str], y: float, width: int) -> None:
    columns = 5
    cell = (width - 48) / columns
    for index, family in enumerate(families):
        row, column = divmod(index, columns)
        x = 24 + column * cell
        yy = y + row * 20
        parts.append(f"<circle cx='{x + 5:.1f}' cy='{yy:.1f}' r='4' fill='{COLORS[family]}'/>")
        parts.append(f"<text x='{x + 14:.1f}' y='{yy + 4:.1f}' font-family='sans-serif' font-size='10'>{html.escape(LABELS[family])}</text>")


def stage_a_lr_figure(rows: list[dict], output: Path) -> None:
    width, height = 1080, 440
    description = "Native-compute strict accuracy; one seed, raw points, no uncertainty interval."
    parts = svg_open(width, height, "Stage A learning-rate response", description)
    lrs = sorted({row["learning_rate"] for row in rows})
    xvals = [math.log10(value) for value in lrs]
    families = sorted({row["family"] for row in rows}, key=lambda x: list(COLORS).index(x))
    panels = (
        ("Strict train accuracy", "native_train_accuracy", 1.0),
        ("Mean ID-test/OOD strict accuracy", "native_heldout_accuracy", 0.10),
    )
    for panel_index, (title, metric, ymax) in enumerate(panels):
        xp, yp, *_ = draw_panel(
            parts, x0=panel_index * 540, y0=65, width=540, height=300,
            title=title, x_values=xvals, x_labels=[f"{lr:.0e}" for lr in lrs],
            y_max=ymax, y_label="strict accuracy",
        )
        for family in families:
            family_rows = [row for row in rows if row["family"] == family]
            by_lr: dict[float, list[float]] = defaultdict(list)
            for row in family_rows:
                by_lr[row["learning_rate"]].append(row[metric])
            points = []
            for lr in lrs:
                if lr not in by_lr:
                    continue
                for value in by_lr[lr]:
                    parts.append(f"<circle cx='{xp(math.log10(lr)):.2f}' cy='{yp(value):.2f}' r='3' fill='{COLORS[family]}' opacity='0.42'/>")
                mean = sum(by_lr[lr]) / len(by_lr[lr])
                points.append((xp(math.log10(lr)), yp(mean)))
            if len(points) > 1:
                parts.append("<polyline points='" + " ".join(f"{x:.2f},{y:.2f}" for x, y in points) + f"' fill='none' stroke='{COLORS[family]}' stroke-width='1.8'/>")
    legend(parts, families, 382, width)
    parts.append("</svg>")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def stage_b_scaling_figure(rows: list[dict], output: Path) -> None:
    width, height = 1080, 440
    description = "Architecture-grid raw points and per-family envelopes; one seed. X axis is persistent parameter count."
    parts = svg_open(width, height, "Stage B scaling: fit versus generalization", description)
    xraw = [math.log10(row["parameters"]) for row in rows]
    x_ticks = [5, 6, 7, 8]
    families = sorted({row["family"] for row in rows}, key=lambda x: list(COLORS).index(x))
    panels = (
        ("Strict train accuracy", "native_train_accuracy", 1.0),
        ("Mean ID-test/OOD strict accuracy", "native_heldout_accuracy", 0.12),
    )
    for panel_index, (title, metric, ymax) in enumerate(panels):
        xp, yp, *_ = draw_panel(
            parts, x0=panel_index * 540, y0=65, width=540, height=300,
            title=title, x_values=x_ticks, x_labels=[f"10^{tick}" for tick in x_ticks],
            y_max=ymax, y_label="strict accuracy",
        )
        for family in families:
            family_rows = [row for row in rows if row["family"] == family]
            by_parameters: dict[int, list[float]] = defaultdict(list)
            for row in family_rows:
                by_parameters[row["parameters"]].append(row[metric])
                parts.append(f"<circle cx='{xp(math.log10(row['parameters'])):.2f}' cy='{yp(row[metric]):.2f}' r='3' fill='{COLORS[family]}' opacity='0.34'/>")
            envelope = [
                (math.log10(parameters), max(values))
                for parameters, values in sorted(by_parameters.items())
            ]
            if len(envelope) > 1:
                parts.append("<polyline points='" + " ".join(f"{xp(x):.2f},{yp(y):.2f}" for x, y in envelope) + f"' fill='none' stroke='{COLORS[family]}' stroke-width='2'/>")
    legend(parts, families, 382, width)
    parts.append("</svg>")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def fit_prioritized_rows(run_rows: list[dict]) -> list[dict]:
    selected = []
    for family in sorted({row["family"] for row in run_rows}):
        candidates = [row for row in run_rows if row["family"] == family]
        qualified = [row for row in candidates if row["best_train_accuracy"] >= 0.90]
        if qualified:
            winner = max(
                qualified,
                key=lambda row: (
                    row["heldout_at_best_train"], row["best_train_accuracy"]
                ),
            )
            qualification = "train_accuracy_at_least_0.90"
        else:
            winner = max(
                candidates,
                key=lambda row: (
                    row["best_train_accuracy"], row["heldout_at_best_train"]
                ),
            )
            qualification = "unqualified_maximum_train_accuracy"
        selected.append({**winner, "fit_qualification": qualification})
    return selected


def saturation_figure(run_rows: list[dict], eval_rows: list[dict], output: Path) -> None:
    best_runs = {}
    for row in fit_prioritized_rows(run_rows):
        best_runs[row["family"]] = row["run_id"]
    selected = [
        row for row in eval_rows
        if best_runs.get(row["family"]) == row["run_id"]
        and (row["model_kind"] == "direct" or row["method"] == "adaptive")
    ]
    width, height = 1080, 440
    description = "Fit-prioritized Stage B checkpoint per family (>=90% train when available, otherwise max train); one draw/seed."
    parts = svg_open(width, height, "Inference-compute saturation", description)
    budgets = [1, 2, 4, 8, 16, 32]
    xvals = [math.log2(value) for value in budgets]
    families = sorted(best_runs, key=lambda x: list(COLORS).index(x))
    panels = (("Strict train accuracy", "train", 1.0), ("Mean ID-test/OOD strict accuracy", "heldout", 0.12))
    for panel_index, (title, split, ymax) in enumerate(panels):
        xp, yp, *_ = draw_panel(
            parts, x0=panel_index * 540, y0=65, width=540, height=300,
            title=title, x_values=xvals, x_labels=[str(x) for x in budgets],
            y_max=ymax, y_label="strict accuracy",
        )
        for family in families:
            family_rows = [row for row in selected if row["family"] == family]
            points = []
            for budget in sorted({row["budget"] for row in family_rows}):
                if split == "train":
                    cell = next(row for row in family_rows if row["budget"] == budget and row["split"] == "train")
                    value = cell["strict_accuracy"]
                else:
                    test = next(row for row in family_rows if row["budget"] == budget and row["split"] == "test")["strict_accuracy"]
                    ood = next(row for row in family_rows if row["budget"] == budget and row["split"] == "ood")["strict_accuracy"]
                    value = (test + ood) / 2
                point = (xp(math.log2(budget)), yp(value))
                points.append(point)
                parts.append(f"<circle cx='{point[0]:.2f}' cy='{point[1]:.2f}' r='3' fill='{COLORS[family]}'/>")
            if len(points) > 1:
                parts.append("<polyline points='" + " ".join(f"{x:.2f},{y:.2f}" for x, y in points) + f"' fill='none' stroke='{COLORS[family]}' stroke-width='2'/>")
    legend(parts, families, 382, width)
    parts.append("</svg>")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage_a_runs, stage_a_evals = [], []
    for root, campaign in (
        (args.stage_a_direct, "stage_a_direct"),
        (args.stage_a_comparators, "stage_a_comparators"),
    ):
        runs, evaluations = build_run_rows(root, campaign)
        stage_a_runs.extend(runs)
        stage_a_evals.extend(evaluations)
    stage_b_runs, stage_b_evals = build_run_rows(args.stage_b, "stage_b")
    all_runs = stage_a_runs + stage_b_runs
    all_evals = stage_a_evals + stage_b_evals
    write_tsv(args.output_dir / "run-summary.tsv", all_runs)
    write_tsv(args.output_dir / "evaluation-summary.tsv", all_evals)

    best_stage_b = []
    for family in sorted({row["family"] for row in stage_b_runs}):
        group = [row for row in stage_b_runs if row["family"] == family]
        best_stage_b.append(max(group, key=lambda row: (row["native_heldout_accuracy"], row["native_train_accuracy"])))
    write_tsv(args.output_dir / "stage-b-best-by-family.tsv", best_stage_b)
    fit_stage_b = fit_prioritized_rows(stage_b_runs)
    write_tsv(args.output_dir / "stage-b-fit-prioritized-by-family.tsv", fit_stage_b)

    figures = (
        args.output_dir / "stage-a-lr-native.svg",
        args.output_dir / "stage-b-scaling.svg",
        args.output_dir / "stage-b-inference-saturation.svg",
    )
    stage_a_lr_figure(stage_a_runs, figures[0])
    stage_b_scaling_figure(stage_b_runs, figures[1])
    saturation_figure(stage_b_runs, stage_b_evals, figures[2])
    summary = {
        "stage_a_runs": len(stage_a_runs),
        "stage_b_runs": len(stage_b_runs),
        "single_training_seed": 17,
        "uncertainty_intervals": False,
        "loss_comparison_warning": (
            "Direct answer-token objectives and diffusion denoising objectives are not numerically comparable."
        ),
        "best_stage_b": {
            row["family"]: {
                key: row[key]
                for key in (
                    "run_id", "width", "blocks", "train_recurrence", "parameters",
                    "learning_rate", "native_budget", "native_train_accuracy",
                    "native_test_accuracy", "native_ood_accuracy",
                    "native_heldout_accuracy", "best_budget", "best_heldout_accuracy",
                )
            }
            for row in best_stage_b
        },
        "fit_prioritized_stage_b": {
            row["family"]: {
                key: row[key]
                for key in (
                    "run_id", "fit_qualification", "width", "blocks",
                    "train_recurrence", "parameters", "learning_rate",
                    "best_train_accuracy", "best_train_budget",
                    "heldout_at_best_train", "test_at_best_train",
                    "ood_at_best_train",
                )
            }
            for row in fit_stage_b
        },
        "artifacts": {
            path.name: {"path": str(path), "sha256": sha256(path)}
            for path in (
                args.output_dir / "run-summary.tsv",
                args.output_dir / "evaluation-summary.tsv",
                args.output_dir / "stage-b-best-by-family.tsv",
                args.output_dir / "stage-b-fit-prioritized-by-family.tsv",
                *figures,
            )
        },
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
