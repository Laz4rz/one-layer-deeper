#!/usr/bin/env python3
"""Analyze checkpoint screens from the all-task direct fixed-loop campaign."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path


STAGE_COLORS = {"stage-a": "#2563eb", "stage-b": "#d97706"}
TASKS = ("e1", "e2", "e3", "e4", "e5", "m1", "m2", "m3", "m4", "m5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--screen",
        action="append",
        required=True,
        metavar="STAGE=PATH",
        help="checkpoint screen, for example stage-a=/path/to/screen.tsv",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def read_screens(specs: list[str]) -> list[dict]:
    rows = []
    for spec in specs:
        stage, separator, value = spec.partition("=")
        if not separator or not stage or not value:
            raise ValueError(f"screen must be STAGE=PATH, got {spec!r}")
        path = Path(value)
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                rows.append(
                    {
                        **row,
                        "stage": stage,
                        "source_screen": str(path),
                        "checkpoint_fraction_value": float(row["checkpoint_fraction"]),
                        "train_accuracy_value": float(row["train_accuracy"]),
                        "test_accuracy_value": float(row["test_accuracy"]),
                        "ood_accuracy_value": float(row["ood_accuracy"]),
                        "heldout_mean_accuracy_value": float(row["heldout_mean_accuracy"]),
                    }
                )
    if not rows:
        raise ValueError("no checkpoint rows found")
    return rows


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def public_row(row: dict) -> dict:
    return {key: value for key, value in row.items() if not key.endswith("_value")}


def select_leaders(rows: list[dict]) -> tuple[list[dict], dict[str, float]]:
    leaders = []
    fit_floors = {}
    for task in TASKS:
        candidates = [row for row in rows if row["task_id"] == task]
        if not candidates:
            continue
        best_fit = max(
            candidates,
            key=lambda row: (row["train_accuracy_value"], row["heldout_mean_accuracy_value"]),
        )
        fit_floor = max(0.01, 0.8 * best_fit["train_accuracy_value"])
        fit_floors[task] = fit_floor
        qualified = [row for row in candidates if row["train_accuracy_value"] >= fit_floor]
        best_heldout = max(
            qualified,
            key=lambda row: (row["heldout_mean_accuracy_value"], row["train_accuracy_value"]),
            default=best_fit,
        )
        for role, row in (("maximum_train_fit", best_fit), ("fit_qualified_heldout", best_heldout)):
            leaders.append(
                {
                    "task_id": task,
                    "role": role,
                    "fit_floor": fit_floor,
                    **public_row(row),
                }
            )
    return leaders, fit_floors


def svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' role='img' aria-labelledby='title desc'>",
        f"<title id='title'>{html.escape(title)}</title>",
        f"<desc id='desc'>{html.escape(subtitle)}</desc>",
        "<rect width='100%' height='100%' fill='white'/>",
        f"<text x='28' y='34' font-family='sans-serif' font-size='21' font-weight='700'>{html.escape(title)}</text>",
        f"<text x='28' y='56' font-family='sans-serif' font-size='11' fill='#4b5563'>{html.escape(subtitle)}</text>",
    ]


def envelope_figure(
    rows: list[dict],
    fit_floors: dict[str, float],
    output: Path,
    *,
    metric: str,
) -> None:
    is_train = metric == "train_accuracy_value"
    title = (
        "All Easy tasks can be fit; Medium fit depends strongly on configuration"
        if is_train
        else "Held-out gains remain small after requiring substantial train fit"
    )
    subtitle = (
        "Envelope is the maximum strict train accuracy at each elapsed-budget checkpoint. One seed per cell."
        if is_train
        else "Envelope is the maximum equal-split mean(ID, OOD) among cells meeting 80% of that task's maximum train fit (minimum 1%)."
    )
    width, height = 1260, 610
    parts = svg_header(width, height, title, subtitle)
    stages = sorted({row["stage"] for row in rows})
    for index, stage in enumerate(stages):
        color = STAGE_COLORS.get(stage, "#64748b")
        x = 30 + 140 * index
        parts.append(f"<line x1='{x}' y1='79' x2='{x + 24}' y2='79' stroke='{color}' stroke-width='2'/>")
        parts.append(f"<text x='{x + 31}' y='83' font-family='sans-serif' font-size='10'>{html.escape(stage)}</text>")

    panel_w, panel_h = 242, 242
    qualified_heldout_values = [
        row[metric]
        for row in rows
        if not is_train and row["train_accuracy_value"] >= fit_floors[row["task_id"]]
    ]
    heldout_y_max = max(0.02, max(qualified_heldout_values, default=0.02) * 1.1)
    for index, task in enumerate(TASKS):
        row_index, column_index = divmod(index, 5)
        x0, y0 = 8 + column_index * 250, 94 + row_index * 250
        left, right, top, bottom = 48, 12, 27, 36
        xl, xr, yt, yb = x0 + left, x0 + panel_w - right, y0 + top, y0 + panel_h - bottom
        parts.append(f"<text x='{xl}' y='{y0 + 16}' font-family='sans-serif' font-size='12' font-weight='700'>{task.upper()}</text>")
        y_max = 1.0 if is_train else heldout_y_max
        tick_values = (0, 0.25, 0.5, 0.75, 1.0) if is_train else tuple(y_max * value / 4 for value in range(5))
        for tick in tick_values:
            y = yb - tick / y_max * (yb - yt)
            parts.append(f"<line x1='{xl}' y1='{y:.2f}' x2='{xr}' y2='{y:.2f}' stroke='#e5e7eb'/>")
            parts.append(f"<text x='{xl - 5}' y='{y + 3:.2f}' text-anchor='end' font-family='sans-serif' font-size='8' fill='#6b7280'>{100*tick:.1f}%</text>")
        for fraction in (0.25, 0.5, 0.75, 1.0):
            x = xl + (fraction - 0.25) / 0.75 * (xr - xl)
            parts.append(f"<text x='{x:.2f}' y='{yb + 15}' text-anchor='middle' font-family='sans-serif' font-size='8'>{fraction:g}</text>")
        for stage in stages:
            points = []
            for fraction in (0.25, 0.5, 0.75, 1.0):
                candidates = [
                    row for row in rows
                    if row["task_id"] == task
                    and row["stage"] == stage
                    and row["checkpoint_fraction_value"] == fraction
                    and (is_train or row["train_accuracy_value"] >= fit_floors[task])
                ]
                if not candidates:
                    continue
                value = max(row[metric] for row in candidates)
                x = xl + (fraction - 0.25) / 0.75 * (xr - xl)
                y = yb - value / y_max * (yb - yt)
                points.append((x, y))
            color = STAGE_COLORS.get(stage, "#64748b")
            if len(points) > 1:
                parts.append("<polyline fill='none' stroke='{}' stroke-width='1.8' points='{}'/>".format(color, " ".join(f"{x:.2f},{y:.2f}" for x, y in points)))
            for x, y in points:
                parts.append(f"<circle cx='{x:.2f}' cy='{y:.2f}' r='3' fill='{color}'/>")
        parts.append(f"<text x='{(xl+xr)/2:.2f}' y='{yb+29}' text-anchor='middle' font-family='sans-serif' font-size='8'>elapsed budget fraction</text>")
    parts.append("<text x='28' y='598' font-family='sans-serif' font-size='9' fill='#4b5563'>Strict sequence accuracy; ID and OOD rates retain their native denominators and are averaged with equal split weight. Missing qualified checkpoints are not plotted as zero.</text>")
    parts.append("</svg>")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_screens(args.screen)
    leaders, fit_floors = select_leaders(rows)
    write_tsv(args.output_dir / "task-leaders.tsv", leaders)
    envelope_figure(rows, fit_floors, args.output_dir / "train-fit-envelope.svg", metric="train_accuracy_value")
    envelope_figure(rows, fit_floors, args.output_dir / "fit-qualified-heldout-envelope.svg", metric="heldout_mean_accuracy_value")
    summary = {
        "checkpoint_rows": len(rows),
        "stages": sorted({row["stage"] for row in rows}),
        "tasks": sorted({row["task_id"] for row in rows}),
        "fit_rule": "train accuracy >= max(0.01, 0.8 * task maximum train accuracy)",
        "heldout_metric": "equal-split mean of strict ID-test and strict OOD accuracy",
        "seed_status": "one seed per Stage A/B cell; no uncertainty interval",
        "sha256": {},
    }
    for name in ("task-leaders.tsv", "train-fit-envelope.svg", "fit-qualified-heldout-envelope.svg"):
        summary["sha256"][name] = hashlib.sha256((args.output_dir / name).read_bytes()).hexdigest()
    (args.output_dir / "analysis-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
