#!/usr/bin/env python3
"""Render dependency-free SVG figures for the p1 schedule extension study."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import xml.etree.ElementTree as ET


SCHEDULES = ("constant", "cosine", "wsd")
SEEDS = (17, 31, 53)
TIMES = (60, 120, 240, 480)
COLORS = {"constant": "#4e79a7", "cosine": "#f28e2b", "wsd": "#59a14f"}
DASHES = {"constant": None, "cosine": "8 5", "wsd": "2 5"}
LABELS = {"constant": "Constant", "cosine": "Cosine", "wsd": "WSD"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def load_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def add(parent: ET.Element, tag: str, **attributes: object) -> ET.Element:
    return ET.SubElement(
        parent,
        tag,
        {key.replace("_", "-"): str(value) for key, value in attributes.items()},
    )


def text(
    parent: ET.Element,
    value: str,
    *,
    x: float,
    y: float,
    size: int = 13,
    anchor: str = "start",
    weight: int = 400,
    fill: str = "#24292f",
    transform: str | None = None,
) -> ET.Element:
    attributes: dict[str, object] = {
        "x": x,
        "y": y,
        "font_size": size,
        "font_family": "system-ui, sans-serif",
        "text_anchor": anchor,
        "font_weight": weight,
        "fill": fill,
    }
    if transform is not None:
        attributes["transform"] = transform
    node = add(parent, "text", **attributes)
    node.text = value
    return node


def marker(
    parent: ET.Element,
    schedule: str,
    x: float,
    y: float,
    *,
    size: float = 4.5,
) -> None:
    common = {
        "fill": "#ffffff",
        "stroke": COLORS[schedule],
        "stroke_width": 2,
    }
    if schedule == "constant":
        add(parent, "circle", cx=x, cy=y, r=size, **common)
    elif schedule == "cosine":
        add(
            parent,
            "rect",
            x=x - size,
            y=y - size,
            width=2 * size,
            height=2 * size,
            **common,
        )
    else:
        points = (
            f"{x},{y-size-1} {x-size-0.5},{y+size} "
            f"{x+size+0.5},{y+size}"
        )
        add(parent, "polygon", points=points, **common)


def base_svg(width: int, height: int, title_value: str, description: str) -> ET.Element:
    root = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
            "role": "img",
            "aria-labelledby": "figure-title figure-description",
        },
    )
    title = add(root, "title", id="figure-title")
    title.text = title_value
    desc = add(root, "desc", id="figure-description")
    desc.text = description
    add(root, "rect", x=0, y=0, width=width, height=height, fill="#ffffff")
    return root


def write_svg(path: Path, root: ET.Element) -> None:
    ET.indent(root, space="  ")
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def index_raw(rows: list[dict[str, str]]) -> dict[tuple[str, str, int, int], dict[str, str]]:
    return {
        (
            row["task"],
            row["schedule"],
            int(row["seed"]),
            int(row["nominal_total_training_seconds"]),
        ): row
        for row in rows
    }


def index_aggregate(rows: list[dict[str, str]]) -> dict[tuple[str, str, int], dict[str, str]]:
    return {
        (
            row["task"],
            row["schedule"],
            int(row["nominal_total_training_seconds"]),
        ): row
        for row in rows
    }


def raw_series(index: dict, task: str, schedule: str, seed: int) -> list[dict[str, str]]:
    return [
        index[(task, "source", seed, 60)],
        *(index[(task, schedule, seed, time)] for time in TIMES[1:]),
    ]


def aggregate_series(index: dict, task: str, schedule: str) -> list[dict[str, str]]:
    return [
        index[(task, "source", 60)],
        *(index[(task, schedule, time)] for time in TIMES[1:]),
    ]


def legend(root: ET.Element, *, x: float, y: float) -> None:
    cursor = x
    for schedule in SCHEDULES:
        add(
            root,
            "line",
            x1=cursor,
            x2=cursor + 30,
            y1=y,
            y2=y,
            stroke=COLORS[schedule],
            stroke_width=3,
            stroke_dasharray=DASHES[schedule] or "none",
        )
        marker(root, schedule, cursor + 15, y)
        text(root, LABELS[schedule], x=cursor + 39, y=y + 5, size=13)
        cursor += 140


def panel_axes(
    root: ET.Element,
    *,
    panel_x: float,
    panel_y: float,
    panel_width: float,
    panel_height: float,
    y_min: float,
    y_max: float,
    y_ticks: list[float],
    y_format,
    y_label: str,
    panel_title: str,
    log_y: bool = False,
):
    left, right, top, bottom = 72, 20, 34, 56
    x0, x1 = panel_x + left, panel_x + panel_width - right
    y0, y1 = panel_y + top, panel_y + panel_height - bottom

    def x_scale(value: float) -> float:
        return x0 + (value - TIMES[0]) / (TIMES[-1] - TIMES[0]) * (x1 - x0)

    if log_y:
        lo, hi = math.log10(y_min), math.log10(y_max)

        def y_scale(value: float) -> float:
            return y1 - (math.log10(value) - lo) / (hi - lo) * (y1 - y0)

    else:

        def y_scale(value: float) -> float:
            return y1 - (value - y_min) / (y_max - y_min) * (y1 - y0)

    text(root, panel_title, x=panel_x + 4, y=panel_y + 17, size=15, weight=500)
    for tick in y_ticks:
        yy = y_scale(tick)
        add(root, "line", x1=x0, x2=x1, y1=yy, y2=yy, stroke="#d8dee4", stroke_width=1)
        text(root, y_format(tick), x=x0 - 9, y=yy + 4, size=11, anchor="end", fill="#57606a")
    for tick in TIMES:
        xx = x_scale(tick)
        add(root, "line", x1=xx, x2=xx, y1=y1, y2=y1 + 5, stroke="#8c959f")
        text(root, str(tick), x=xx, y=y1 + 20, size=11, anchor="middle", fill="#57606a")
    add(root, "rect", x=x0, y=y0, width=x1 - x0, height=y1 - y0, fill="none", stroke="#8c959f", stroke_width=1)
    source_x = x_scale(60)
    add(root, "line", x1=source_x, x2=source_x, y1=y0, y2=y1, stroke="#8c959f", stroke_width=1, stroke_dasharray="3 4")
    text(root, "source", x=source_x + 5, y=y0 + 13, size=11, fill="#57606a")
    text(root, "Nominal total training time (seconds)", x=(x0 + x1) / 2, y=panel_y + panel_height - 8, size=12, anchor="middle", weight=500)
    transform = f"rotate(-90 {panel_x + 16} {(y0 + y1) / 2})"
    text(root, y_label, x=panel_x + 16, y=(y0 + y1) / 2, size=12, anchor="middle", weight=500, transform=transform)
    return x_scale, y_scale, (x0, x1, y0, y1)


def draw_series(
    root: ET.Element,
    *,
    task: str,
    metric: str,
    sem_metric: str,
    raw_index: dict,
    aggregate_index: dict,
    x_scale,
    y_scale,
    y_floor: float,
) -> None:
    mean_metric = f"{metric}_mean"
    for schedule in SCHEDULES:
        for seed in SEEDS:
            points = [
                f"{x_scale(float(row['nominal_total_training_seconds'])):.2f},"
                f"{y_scale(float(row[metric])):.2f}"
                for row in raw_series(raw_index, task, schedule, seed)
            ]
            add(
                root,
                "polyline",
                points=" ".join(points),
                fill="none",
                stroke=COLORS[schedule],
                stroke_width=1,
                stroke_opacity=0.24,
                stroke_dasharray=DASHES[schedule] or "none",
            )
        means = aggregate_series(aggregate_index, task, schedule)
        points = []
        for row in means:
            xx = x_scale(float(row["nominal_total_training_seconds"]))
            value = float(row[mean_metric])
            sem = float(row[sem_metric])
            yy = y_scale(value)
            low = y_scale(max(y_floor, value - sem))
            high = y_scale(value + sem)
            add(root, "line", x1=xx, x2=xx, y1=low, y2=high, stroke=COLORS[schedule], stroke_width=1.5)
            add(root, "line", x1=xx - 4, x2=xx + 4, y1=low, y2=low, stroke=COLORS[schedule], stroke_width=1.5)
            add(root, "line", x1=xx - 4, x2=xx + 4, y1=high, y2=high, stroke=COLORS[schedule], stroke_width=1.5)
            points.append(f"{xx:.2f},{yy:.2f}")
        add(
            root,
            "polyline",
            points=" ".join(points),
            fill="none",
            stroke=COLORS[schedule],
            stroke_width=2.7,
            stroke_dasharray=DASHES[schedule] or "none",
        )
        for row in means:
            marker(
                root,
                schedule,
                x_scale(float(row["nominal_total_training_seconds"])),
                y_scale(float(row[mean_metric])),
            )


def accuracy_figure(raw: list[dict[str, str]], aggregate: list[dict[str, str]]) -> ET.Element:
    width, height = 1200, 560
    root = base_svg(
        width,
        height,
        "Longer p1 training does not improve E1; E3 gains stay small",
        "Held-out strict accuracy trajectories for E1 and E3 across constant, cosine, and WSD schedules. Faint lines are three seeds; strong lines are means with seed SEM.",
    )
    text(root, "Longer p1 training does not improve E1; E3 gains stay small", x=36, y=36, size=22, weight=500)
    text(root, "12×512 · base LR 4.64e−4 · weights-only restart at 60 s · n=3 seeds · whiskers are seed SEM", x=36, y=61, size=13, fill="#57606a")
    legend(root, x=735, y=46)
    raw_index = index_raw(raw)
    aggregate_indexed = index_aggregate(aggregate)
    for task, panel_x in (("e1", 20), ("e3", 610)):
        values = [
            float(row["heldout_strict_exact_accuracy"]) * 100
            for row in raw
            if row["task"] == task
        ]
        bounds = []
        for row in aggregate:
            if row["task"] != task:
                continue
            mean = float(row["heldout_strict_exact_accuracy_mean"]) * 100
            sem = float(row["heldout_strict_exact_accuracy_sem"]) * 100
            bounds.extend((mean - sem, mean + sem))
        lo, hi = min((*values, *bounds)), max((*values, *bounds))
        padding = max(0.08, (hi - lo) * 0.13)
        y_min = max(0.0, lo - padding)
        y_max = hi + padding
        step = (y_max - y_min) / 5
        ticks = [y_min + index * step for index in range(6)]
        x_scale, y_scale, _ = panel_axes(
            root,
            panel_x=panel_x,
            panel_y=88,
            panel_width=570,
            panel_height=450,
            y_min=y_min,
            y_max=y_max,
            y_ticks=ticks,
            y_format=lambda value: f"{value:.2f}%",
            y_label="Held-out strict accuracy (%)",
            panel_title=task.upper(),
        )
        draw_series(
            root,
            task=task,
            metric="heldout_strict_exact_accuracy",
            sem_metric="heldout_strict_exact_accuracy_sem",
            raw_index=raw_index,
            aggregate_index=aggregate_indexed,
            x_scale=x_scale,
            y_scale=y_scale,
            y_floor=y_min,
        )
    return root


def loss_figure(raw: list[dict[str, str]], aggregate: list[dict[str, str]]) -> ET.Element:
    width, height = 1200, 930
    root = base_svg(
        width,
        height,
        "Training fit collapses while held-out denoising loss rises",
        "Train and held-out GIDD loss on a shared log scale for E1 and E3. Faint paths are seeds; strong paths are means with seed SEM.",
    )
    text(root, "Training fit collapses while held-out denoising loss rises", x=36, y=36, size=22, weight=500)
    text(root, "Same corruption seeds and eight draws at every checkpoint · shared log scale · n=3 training seeds", x=36, y=61, size=13, fill="#57606a")
    legend(root, x=735, y=46)
    raw_index = index_raw(raw)
    aggregate_indexed = index_aggregate(aggregate)
    values = []
    for row in raw:
        values.extend((float(row["train_gidd_loss"]), float(row["heldout_gidd_loss"])))
    for row in aggregate:
        for metric in ("train", "heldout"):
            mean = float(row[f"{metric}_gidd_loss_mean"])
            sem = float(row[f"{metric}_gidd_loss_sem"])
            values.extend((max(1e-300, mean - sem), mean + sem))
    min_power = math.floor(math.log10(min(value for value in values if value > 0)))
    max_power = math.ceil(math.log10(max(values)))
    y_min, y_max = 10**min_power, 10**max_power
    ticks = [10**power for power in range(min_power, max_power + 1)]
    panels = (
        ("e1", "train", "train_gidd_loss", "train_gidd_loss_sem", 20, 88, "E1 · Train"),
        ("e1", "heldout", "heldout_gidd_loss", "heldout_gidd_loss_sem", 610, 88, "E1 · Held-out"),
        ("e3", "train", "train_gidd_loss", "train_gidd_loss_sem", 20, 508, "E3 · Train"),
        ("e3", "heldout", "heldout_gidd_loss", "heldout_gidd_loss_sem", 610, 508, "E3 · Held-out"),
    )
    for task, _, metric, sem_metric, panel_x, panel_y, title_value in panels:
        x_scale, y_scale, _ = panel_axes(
            root,
            panel_x=panel_x,
            panel_y=panel_y,
            panel_width=570,
            panel_height=400,
            y_min=y_min,
            y_max=y_max,
            y_ticks=ticks,
            y_format=lambda value: f"1e{round(math.log10(value)):+d}",
            y_label="GIDD loss (log scale)",
            panel_title=title_value,
            log_y=True,
        )
        draw_series(
            root,
            task=task,
            metric=metric,
            sem_metric=sem_metric,
            raw_index=raw_index,
            aggregate_index=aggregate_indexed,
            x_scale=x_scale,
            y_scale=y_scale,
            y_floor=y_min,
        )
    return root


def main() -> None:
    args = parse_args()
    raw = load_tsv(args.analysis_dir / "runs.tsv")
    aggregate = load_tsv(args.analysis_dir / "aggregate.tsv")
    write_svg(
        args.output_dir / "heldout-strict-trajectories.svg",
        accuracy_figure(raw, aggregate),
    )
    write_svg(
        args.output_dir / "gidd-loss-trajectories.svg",
        loss_figure(raw, aggregate),
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
