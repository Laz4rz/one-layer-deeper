#!/usr/bin/env python3
"""Render scaling-paper figures from the DLMS Easy1 sweep summary tables."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from html import escape
import math
from pathlib import Path
import statistics
from typing import Any, Iterable


IMPLEMENTATIONS = ("dlms", "loopholing_dlms")
COMMON_SAMPLERS = ("ancestral", "adaptive")
SPLITS = ("train", "test", "ood")
SWEEP_LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3)
SWEEP_PAD_WEIGHTS = (0.0, 0.1, 0.3, 1.0)
IMPLEMENTATION_LABELS = {
    "dlms": "Plain DLMS",
    "loopholing_dlms": "Loopholing DLMS",
}
IMPLEMENTATION_COLORS = {
    "dlms": "#0072B2",
    "loopholing_dlms": "#D55E00",
}
ARCHITECTURES = (
    (2, 128),
    (2, 256),
    (2, 512),
    (4, 128),
    (4, 256),
    (4, 512),
    (8, 128),
    (8, 256),
    (8, 512),
)
ARCHITECTURE_COLORS = {
    (2, 128): "#0072B2",
    (2, 256): "#56B4E9",
    (2, 512): "#009E73",
    (4, 128): "#E69F00",
    (4, 256): "#D55E00",
    (4, 512): "#CC79A7",
    (8, 128): "#7A5195",
    (8, 256): "#666666",
    (8, 512): "#000000",
}
SPLIT_LABELS = {
    "train": "Train (n=600)",
    "test": "ID / test (n=150)",
    "ood": "OOD (n=100)",
}
PROCESS_LABEL = "masked p0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--endpoint", choices=("p0", "p1"), default="p0")
    parser.add_argument("--expected-runs", default=288, type=int)
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_env(path: Path) -> dict[str, str]:
    values = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line_value = raw_line.strip()
        if line_value and not line_value.startswith("#"):
            key, value = line_value.split("=", 1)
            values[key] = value
    return values


def expected_cells(run_dir: Path) -> dict[str, dict[str, Any]]:
    cells = {}
    for path in sorted((run_dir / "configs" / "runs").glob("*.env")):
        config = read_env(path)
        run_id = config["RUN_ID"]
        result_exists = (run_dir / "results" / f"{run_id}.json").is_file()
        status_path = run_dir / "status" / "runs" / f"{run_id}.exit-code"
        if result_exists:
            status = "completed"
        elif status_path.is_file():
            status = "failed"
        else:
            status = "pending"
        cells[run_id] = {
            "run_id": run_id,
            "implementation": config["IMPLEMENTATION"],
            "depth": int(config["NUM_BLOCKS"]),
            "width": int(config["D_MODEL"]),
            "learning_rate": float(config["LEARNING_RATE"]),
            "pad_loss_weight": float(config["PAD_LOSS_WEIGHT"]),
            "status": status,
        }
    return cells


def write_tsv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def attrs(values: dict[str, Any]) -> str:
    return " ".join(
        f'{(key[:-1] if key.endswith("_") else key).replace("_", "-")}="{escape(str(value))}"'
        for key, value in values.items()
    )


def text(x: float, y: float, value: str, **settings: Any) -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" {attrs(settings)}>'
        f"{escape(value)}</text>"
    )


def line(x1: float, y1: float, x2: float, y2: float, **settings: Any) -> str:
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" '
        f'x2="{x2:.2f}" y2="{y2:.2f}" {attrs(settings)}/>'
    )


def rect(x: float, y: float, width: float, height: float, **settings: Any) -> str:
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" '
        f'height="{height:.2f}" {attrs(settings)}/>'
    )


def circle(x: float, y: float, radius: float, **settings: Any) -> str:
    return (
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" '
        f'{attrs(settings)}/>'
    )


def svg_start(width: int, height: int, title_value: str, description: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        f"<title>{escape(title_value)}</title>",
        f"<desc>{escape(description)}</desc>",
        rect(0, 0, width, height, fill="#FFFFFF"),
        '<style>text{font-family:Inter,Arial,sans-serif;fill:#222}.axis{stroke:#444;stroke-width:1}.grid{stroke:#E2E5E9;stroke-width:1}</style>',
    ]


def write_svg(path: Path, elements: list[str]) -> None:
    elements.append("</svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


def nice_ceiling(value: float) -> float:
    if value <= 0:
        return 1.0
    exponent = 10 ** math.floor(math.log10(value))
    fraction = value / exponent
    step = 1 if fraction <= 1 else 2 if fraction <= 2 else 5 if fraction <= 5 else 10
    return step * exponent


def parameter_label(value: float) -> str:
    if value < 1e6:
        return f"{value / 1e3:.0f}K"
    if value < 10e6:
        return f"{value / 1e6:.1f}M"
    return f"{value / 1e6:.0f}M"


def log_bounds(values: Iterable[float]) -> tuple[float, float]:
    values = list(values)
    low = math.log10(min(values))
    high = math.log10(max(values))
    padding = max((high - low) * 0.07, 0.04)
    return low - padding, high + padding


def x_ticks(log_min: float, log_max: float) -> list[float]:
    candidates = (3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8)
    return [value for value in candidates if log_min <= math.log10(value) <= log_max]


def lerp_color(low: str, high: str, fraction: float) -> str:
    fraction = min(max(fraction, 0.0), 1.0)
    low_rgb = tuple(int(low[index : index + 2], 16) for index in (1, 3, 5))
    high_rgb = tuple(int(high[index : index + 2], 16) for index in (1, 3, 5))
    values = tuple(
        round(start + fraction * (end - start))
        for start, end in zip(low_rgb, high_rgb, strict=True)
    )
    return "#" + "".join(f"{value:02X}" for value in values)


def luminance(color: str) -> float:
    channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def status_line(completed: int, expected: int) -> str:
    status = "complete" if completed == expected else "partial"
    return (
        f"{PROCESS_LABEL} · {status} sweep: {completed}/{expected} training cells · one seed (74), "
        "so points have no uncertainty estimate"
    )


def select_frontier(accuracy: list[dict[str, str]]) -> list[dict[str, Any]]:
    test_rows = [
        row
        for row in accuracy
        if row["split"] == "test" and row["sampler"] in COMMON_SAMPLERS
    ]
    groups: dict[tuple[str, str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in test_rows:
        groups[
            (
                row["implementation"],
                row["sampler"],
                int(row["depth"]),
                int(row["width"]),
            )
        ].append(row)

    by_run_split = {
        (row["run_id"], row["sampler"], row["split"]): row for row in accuracy
    }
    selected: list[dict[str, Any]] = []
    for (implementation, sampler, depth, width), candidates in sorted(groups.items()):
        best = max(
            candidates,
            key=lambda row: (
                float(row["strict_exact_accuracy"]),
                -float(row["configured_learning_rate"]),
                -float(row["pad_loss_weight"]),
            ),
        )
        for split in SPLITS:
            row = by_run_split.get((best["run_id"], sampler, split))
            if row is None:
                continue
            selected.append(
                {
                    "implementation": implementation,
                    "sampler": sampler,
                    "split": split,
                    "depth": depth,
                    "width": width,
                    "parameters": int(row["parameters"]),
                    "selected_run_id": best["run_id"],
                    "selected_learning_rate": float(best["configured_learning_rate"]),
                    "selected_pad_loss_weight": float(best["pad_loss_weight"]),
                    "selection_split": "test",
                    "correct": int(row["correct"]),
                    "total": int(row["total"]),
                    "strict_exact_accuracy": float(row["strict_exact_accuracy"]),
                }
            )
    return selected


def plot_scaling_frontier(
    rows: list[dict[str, Any]],
    output: Path,
    *,
    completed: int,
    expected: int,
) -> None:
    width, height = 1510, 1260
    left, top = 110, 160
    panel_width, panel_height = 590, 280
    column_gap, row_gap = 95, 95
    parameters = [float(row["parameters"]) for row in rows]
    log_min, log_max = log_bounds(parameters)
    ticks = x_ticks(log_min, log_max)
    row_max = {
        split: nice_ceiling(
            max(
                [
                    100 * float(row["strict_exact_accuracy"])
                    for row in rows
                    if row["split"] == split
                ]
                or [1.0]
            )
            * 1.08
        )
        for split in SPLITS
    }

    svg = svg_start(
        width,
        height,
        "ID-selected DLMS accuracy scaling frontiers",
        "Strict exact accuracy versus model parameters. Hyperparameters are selected on ID/test only and reused unchanged for train and OOD.",
    )
    svg.extend(
        [
            text(55, 43, "How do plain and Loopholing DLMS scale?", font_size=25, font_weight=700),
            text(55, 72, "Each architecture selects LR and PAD weight on ID; OOD is reported from that same run", font_size=14, fill="#555"),
            text(55, 98, status_line(completed, expected), font_size=12, fill="#666"),
        ]
    )
    for index, implementation in enumerate(IMPLEMENTATIONS):
        x = 920 + index * 210
        svg.append(circle(x, 115, 5, fill=IMPLEMENTATION_COLORS[implementation]))
        svg.append(text(x + 10, 120, IMPLEMENTATION_LABELS[implementation], font_size=12))

    for row_index, split in enumerate(SPLITS):
        for column_index, sampler in enumerate(COMMON_SAMPLERS):
            panel_x = left + column_index * (panel_width + column_gap)
            panel_y = top + row_index * (panel_height + row_gap)
            y_max = row_max[split]

            def px(value: float) -> float:
                return panel_x + panel_width * (
                    (math.log10(value) - log_min) / (log_max - log_min)
                )

            def py(value: float) -> float:
                return panel_y + panel_height * (1 - value / y_max)

            svg.append(
                text(
                    panel_x,
                    panel_y - 17,
                    f"{SPLIT_LABELS[split]} · {sampler}",
                    font_size=15,
                    font_weight=700,
                )
            )
            for tick_index in range(5):
                value = y_max * tick_index / 4
                y = py(value)
                svg.append(line(panel_x, y, panel_x + panel_width, y, class_="grid"))
                svg.append(text(panel_x - 10, y + 4, f"{value:.2f}%", font_size=10, text_anchor="end", fill="#555"))
            for tick in ticks:
                x = px(tick)
                svg.append(line(x, panel_y, x, panel_y + panel_height, class_="grid"))
                svg.append(text(x, panel_y + panel_height + 20, parameter_label(tick), font_size=10, text_anchor="middle", fill="#555"))
            svg.append(line(panel_x, panel_y, panel_x, panel_y + panel_height, class_="axis"))
            svg.append(line(panel_x, panel_y + panel_height, panel_x + panel_width, panel_y + panel_height, class_="axis"))

            panel_rows = [
                row
                for row in rows
                if row["split"] == split and row["sampler"] == sampler
            ]
            for implementation in IMPLEMENTATIONS:
                series = sorted(
                    [row for row in panel_rows if row["implementation"] == implementation],
                    key=lambda row: row["parameters"],
                )
                for first, second in zip(series, series[1:]):
                    svg.append(
                        line(
                            px(first["parameters"]),
                            py(100 * first["strict_exact_accuracy"]),
                            px(second["parameters"]),
                            py(100 * second["strict_exact_accuracy"]),
                            stroke=IMPLEMENTATION_COLORS[implementation],
                            stroke_width=1.7,
                            stroke_opacity=0.72,
                        )
                    )
                for point in series:
                    svg.append(
                        circle(
                            px(point["parameters"]),
                            py(100 * point["strict_exact_accuracy"]),
                            4.2,
                            fill=IMPLEMENTATION_COLORS[implementation],
                            stroke="#FFFFFF",
                            stroke_width=1,
                        )
                    )
    svg.append(text(width / 2, height - 25, "Model state elements (log scale)", font_size=13, font_weight=700, text_anchor="middle"))
    svg.append(text(22, height / 2, "Strict exact accuracy", font_size=13, font_weight=700, transform=f"rotate(-90 22 {height / 2:.0f})"))
    svg.append(text(55, height - 7, "Source: accuracy-summary.tsv; exact selected points: scaling-frontier.tsv", font_size=10, fill="#777"))
    write_svg(output, svg)


def paired_gain(accuracy: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    indexed: dict[tuple[Any, ...], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in accuracy:
        if row["sampler"] not in COMMON_SAMPLERS:
            continue
        key = (
            float(row["configured_learning_rate"]),
            int(row["depth"]),
            int(row["width"]),
            float(row["pad_loss_weight"]),
            row["sampler"],
            row["split"],
        )
        indexed[key][row["implementation"]] = row

    raw: list[dict[str, Any]] = []
    for key, methods in sorted(indexed.items()):
        if set(methods) != set(IMPLEMENTATIONS):
            continue
        learning_rate, depth, width, pad_weight, sampler, split = key
        plain = methods["dlms"]
        loophole = methods["loopholing_dlms"]
        raw.append(
            {
                "learning_rate": learning_rate,
                "depth": depth,
                "width": width,
                "pad_loss_weight": pad_weight,
                "sampler": sampler,
                "split": split,
                "plain_run_id": plain["run_id"],
                "loopholing_run_id": loophole["run_id"],
                "plain_parameters": int(plain["parameters"]),
                "loopholing_parameters": int(loophole["parameters"]),
                "plain_accuracy": float(plain["strict_exact_accuracy"]),
                "loopholing_accuracy": float(loophole["strict_exact_accuracy"]),
                "delta_pp": 100
                * (
                    float(loophole["strict_exact_accuracy"])
                    - float(plain["strict_exact_accuracy"])
                ),
            }
        )

    groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in raw:
        groups[(row["sampler"], row["split"], row["depth"], row["width"])].append(row)
    summary = []
    for (sampler, split, depth, width), group in sorted(groups.items()):
        deltas = [row["delta_pp"] for row in group]
        summary.append(
            {
                "sampler": sampler,
                "split": split,
                "depth": depth,
                "width": width,
                "matched_hyperparameter_cells": len(group),
                "parameters_mean": statistics.fmean(
                    (row["plain_parameters"] + row["loopholing_parameters"]) / 2
                    for row in group
                ),
                "delta_pp_median": statistics.median(deltas),
                "delta_pp_min": min(deltas),
                "delta_pp_max": max(deltas),
            }
        )
    return raw, summary


def plot_loopholing_gain(
    raw: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    output: Path,
    *,
    completed: int,
    expected: int,
) -> None:
    width, height = 1510, 1260
    left, top = 110, 160
    panel_width, panel_height = 590, 280
    column_gap, row_gap = 95, 95
    parameters = [row["parameters_mean"] for row in summary] or [1e6, 1e7]
    log_min, log_max = log_bounds(parameters)
    ticks = x_ticks(log_min, log_max)
    magnitude = max([abs(row["delta_pp"]) for row in raw] or [1.0])
    y_limit = nice_ceiling(magnitude * 1.08)
    learning_rates = sorted({row["learning_rate"] for row in raw})
    pad_weights = sorted({row["pad_loss_weight"] for row in raw})

    svg = svg_start(
        width,
        height,
        "Matched Loopholing accuracy gains",
        "Loopholing minus plain DLMS strict exact accuracy for matched architecture and hyperparameter cells.",
    )
    svg.extend(
        [
            text(55, 43, "Where does Loopholing help at matched settings?", font_size=25, font_weight=700),
            text(55, 72, "Faint dots are all matched LR × PAD cells; large dots show the median and whiskers the full sweep range", font_size=14, fill="#555"),
            text(55, 98, status_line(completed, expected), font_size=12, fill="#666"),
        ]
    )

    for row_index, split in enumerate(SPLITS):
        for column_index, sampler in enumerate(COMMON_SAMPLERS):
            panel_x = left + column_index * (panel_width + column_gap)
            panel_y = top + row_index * (panel_height + row_gap)

            def px(value: float) -> float:
                return panel_x + panel_width * ((math.log10(value) - log_min) / (log_max - log_min))

            def py(value: float) -> float:
                return panel_y + panel_height * (y_limit - value) / (2 * y_limit)

            svg.append(text(panel_x, panel_y - 17, f"{SPLIT_LABELS[split]} · {sampler}", font_size=15, font_weight=700))
            for tick_index in range(5):
                value = -y_limit + 2 * y_limit * tick_index / 4
                y = py(value)
                svg.append(line(panel_x, y, panel_x + panel_width, y, stroke="#777" if value == 0 else "#E2E5E9", stroke_width=1.2 if value == 0 else 1))
                svg.append(text(panel_x - 10, y + 4, f"{value:+.2f}", font_size=10, text_anchor="end", fill="#555"))
            for tick in ticks:
                x = px(tick)
                svg.append(line(x, panel_y, x, panel_y + panel_height, class_="grid"))
                svg.append(text(x, panel_y + panel_height + 20, parameter_label(tick), font_size=10, text_anchor="middle", fill="#555"))
            svg.append(line(panel_x, panel_y, panel_x, panel_y + panel_height, class_="axis"))
            svg.append(line(panel_x, panel_y + panel_height, panel_x + panel_width, panel_y + panel_height, class_="axis"))

            panel_raw = [row for row in raw if row["split"] == split and row["sampler"] == sampler]
            for point in panel_raw:
                lr_rank = learning_rates.index(point["learning_rate"])
                pad_rank = pad_weights.index(point["pad_loss_weight"])
                offset = ((lr_rank * len(pad_weights) + pad_rank) - 7.5) * 0.0018
                parameter = (point["plain_parameters"] + point["loopholing_parameters"]) / 2
                svg.append(circle(px(parameter * 10**offset), py(point["delta_pp"]), 2.0, fill="#7A5195", fill_opacity=0.20))
            panel_summary = [row for row in summary if row["split"] == split and row["sampler"] == sampler]
            for point in panel_summary:
                x = px(point["parameters_mean"])
                svg.append(line(x, py(point["delta_pp_min"]), x, py(point["delta_pp_max"]), stroke="#7A5195", stroke_width=1.4))
                svg.append(circle(x, py(point["delta_pp_median"]), 4.2, fill="#7A5195", stroke="#FFFFFF", stroke_width=1))
    svg.append(text(width / 2, height - 25, "Mean matched model state elements (log scale)", font_size=13, font_weight=700, text_anchor="middle"))
    svg.append(text(22, height / 2, "Loopholing − plain strict accuracy (percentage points)", font_size=13, font_weight=700, transform=f"rotate(-90 22 {height / 2:.0f})"))
    svg.append(text(55, height - 7, "Sweep ranges summarize hyperparameter sensitivity, not statistical uncertainty", font_size=10, fill="#777"))
    write_svg(output, svg)


def atlas_rows(
    accuracy: list[dict[str, str]], expected: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    measured = {
        row["run_id"]: row
        for row in accuracy
        if row["sampler"] == "ancestral" and row["split"] == "test"
    }
    rows = []
    for run_id, cell in sorted(expected.items()):
        item = measured.get(run_id)
        status = cell["status"]
        if status == "completed" and item is None:
            status = "missing_eval"
        rows.append(
            {
                **cell,
                "status": status,
                "sampler": "ancestral",
                "split": "test",
                "parameters": int(item["parameters"]) if item is not None else None,
                "correct": int(item["correct"]) if item is not None else None,
                "total": int(item["total"]) if item is not None else None,
                "strict_exact_accuracy": (
                    float(item["strict_exact_accuracy"]) if item is not None else None
                ),
            }
        )
    return rows


def plot_atlas(
    rows: list[dict[str, Any]],
    implementation: str,
    output: Path,
    *,
    shared_max_percent: float,
    completed: int,
    expected: int,
) -> None:
    width, height = 1430, 1120
    left, top = 105, 165
    panel_width, panel_height = 390, 250
    column_gap, row_gap = 65, 70
    cell_width, cell_height = 70, 42
    learning_rates = SWEEP_LEARNING_RATES
    pad_weights = SWEEP_PAD_WEIGHTS
    indexed = {
        (row["depth"], row["width"], row["learning_rate"], row["pad_loss_weight"]): row
        for row in rows
        if row["implementation"] == implementation
    }
    svg = svg_start(
        width,
        height,
        f"{IMPLEMENTATION_LABELS[implementation]} hyperparameter atlas",
        "ID strict exact accuracy across learning rate and PAD loss weight for every architecture under ancestral sampling.",
    )
    svg.extend(
        [
            text(55, 43, f"{IMPLEMENTATION_LABELS[implementation]}: LR × PAD-weight response", font_size=25, font_weight=700),
            text(55, 72, "ID / test strict exact accuracy with native ancestral sampling; all panels share one color scale", font_size=14, fill="#555"),
            text(55, 98, status_line(completed, expected), font_size=12, fill="#666"),
        ]
    )
    for legend_index in range(6):
        fraction = legend_index / 5
        color = lerp_color("#F7FBFF", "#0868AC", fraction)
        x = 900 + legend_index * 58
        svg.append(rect(x, 110, 58, 15, fill=color))
        svg.append(text(x + 29, 141, f"{shared_max_percent * fraction:.2f}%", font_size=9, text_anchor="middle", fill="#555"))

    for depth_index, depth in enumerate((2, 4, 8)):
        for width_index, model_width in enumerate((128, 256, 512)):
            panel_x = left + width_index * (panel_width + column_gap)
            panel_y = top + depth_index * (panel_height + row_gap)
            parameter_values = [
                row["parameters"]
                for row in rows
                if row["implementation"] == implementation
                and row["depth"] == depth
                and row["width"] == model_width
                and row["parameters"] is not None
            ]
            parameter_text = parameter_label(statistics.fmean(parameter_values)) if parameter_values else "pending"
            svg.append(text(panel_x, panel_y - 17, f"depth {depth} × width {model_width} · {parameter_text}", font_size=14, font_weight=700))
            grid_x, grid_y = panel_x + 90, panel_y + 18
            for column, pad_weight in enumerate(pad_weights):
                svg.append(text(grid_x + column * cell_width + cell_width / 2, grid_y - 8, f"pad {pad_weight:g}", font_size=9, text_anchor="middle", fill="#555"))
            for row_index, learning_rate in enumerate(learning_rates):
                y = grid_y + row_index * cell_height
                svg.append(text(grid_x - 8, y + cell_height / 2 + 4, f"{learning_rate:.0e}", font_size=9, text_anchor="end", fill="#555"))
                for column, pad_weight in enumerate(pad_weights):
                    x = grid_x + column * cell_width
                    item = indexed.get((depth, model_width, learning_rate, pad_weight))
                    if item is None or item["status"] == "pending":
                        svg.append(rect(x, y, cell_width - 2, cell_height - 2, fill="#ECEFF1", stroke="#FFFFFF", stroke_width=1))
                        svg.append(text(x + (cell_width - 2) / 2, y + cell_height / 2 + 4, "…", font_size=11, text_anchor="middle", fill="#777"))
                        continue
                    if item["status"] != "completed":
                        label = "fail" if item["status"] == "failed" else "no eval"
                        svg.append(rect(x, y, cell_width - 2, cell_height - 2, fill="#FDE2E2", stroke="#FFFFFF", stroke_width=1))
                        svg.append(text(x + (cell_width - 2) / 2, y + cell_height / 2 + 4, label, font_size=9, font_weight=700, text_anchor="middle", fill="#9B1C1C"))
                        continue
                    value = 100 * item["strict_exact_accuracy"]
                    fraction = value / shared_max_percent if shared_max_percent else 0
                    color = lerp_color("#F7FBFF", "#0868AC", fraction)
                    svg.append(rect(x, y, cell_width - 2, cell_height - 2, fill=color, stroke="#FFFFFF", stroke_width=1))
                    svg.append(text(x + (cell_width - 2) / 2, y + cell_height / 2 + 4, f"{value:.2f}%", font_size=10, font_weight=700, text_anchor="middle", fill="#FFFFFF" if luminance(color) < 0.42 else "#222222"))
            svg.append(text(panel_x + panel_width / 2, panel_y + panel_height - 8, "PAD loss weight →", font_size=10, text_anchor="middle", fill="#555"))
    svg.append(text(20, height / 2, "Learning rate", font_size=12, font_weight=700, transform=f"rotate(-90 20 {height / 2:.0f})"))
    svg.append(text(55, height - 12, "Gray = pending; red = failed/missing evaluation; neither is encoded as zero · exact values: hyperparameter-atlas.tsv", font_size=10, fill="#777"))
    write_svg(output, svg)


def select_loss_runs(accuracy: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    selected = {}
    for implementation in IMPLEMENTATIONS:
        candidates = [
            row
            for row in accuracy
            if row["implementation"] == implementation
            and row["sampler"] == "ancestral"
            and row["split"] == "test"
        ]
        if candidates:
            selected[implementation] = max(
                candidates,
                key=lambda row: (
                    float(row["strict_exact_accuracy"]),
                    -int(row["parameters"]),
                    -float(row["configured_learning_rate"]),
                ),
            )
    return selected


def plot_loss_dynamics(
    trace: list[dict[str, str]],
    selected: dict[str, dict[str, str]],
    output: Path,
    *,
    completed: int,
    expected: int,
) -> list[dict[str, Any]]:
    selected_ids = {row["run_id"] for row in selected.values()}
    rows = [row for row in trace if row["run_id"] in selected_ids]
    width, height = 1510, 1250
    left, top = 110, 190
    panel_width, panel_height = 590, 255
    column_gap, row_gap = 95, 100
    metrics = (
        ("loss", "Total weighted objective", 1.0),
        ("pad_loss_unweighted", "PAD loss before PAD multiplier", 1.0),
        ("nonpad_loss", "Non-PAD loss", 1.0),
        ("digit_loss", "Digit loss", 1.0),
        ("eos_loss", "EOS loss", 1.0),
        ("supervised_token_accuracy", "Supervised token accuracy", 100.0),
    )
    svg = svg_start(
        width,
        height,
        "Unsmoothed loss dynamics of ID-selected DLMS cells",
        "Raw training trajectories for the globally ID-best ancestral configuration of each implementation.",
    )
    svg.extend(
        [
            text(55, 43, "What happens inside the 60-second training budget?", font_size=25, font_weight=700),
            text(55, 72, "Raw, unsmoothed trajectories for each implementation’s globally ID-best ancestral run", font_size=14, fill="#555"),
            text(55, 98, "Selections may use different architectures, LRs, and PAD weights; component panels keep that visible", font_size=12, fill="#666"),
            text(55, 120, status_line(completed, expected), font_size=12, fill="#666"),
        ]
    )
    for index, implementation in enumerate(IMPLEMENTATIONS):
        x = 70 + index * 620
        item = selected.get(implementation)
        label = IMPLEMENTATION_LABELS[implementation]
        if item is not None:
            label += (
                f" · d{item['depth']} w{item['width']} · lr {float(item['configured_learning_rate']):.0e}"
                f" · pad {float(item['pad_loss_weight']):g}"
            )
        else:
            label += " · pending"
        svg.append(circle(x, 151, 5, fill=IMPLEMENTATION_COLORS[implementation]))
        svg.append(text(x + 10, 156, label, font_size=11))

    for panel_index, (metric, label, factor) in enumerate(metrics):
        row_index, column_index = divmod(panel_index, 2)
        panel_x = left + column_index * (panel_width + column_gap)
        panel_y = top + row_index * (panel_height + row_gap)
        values = [
            factor * float(row[metric])
            for row in rows
            if row.get(metric) not in (None, "")
        ]
        y_max = nice_ceiling(max(values or [1.0]) * 1.06)

        def px(value: float) -> float:
            return panel_x + panel_width * min(max(value / 60.0, 0.0), 1.0)

        def py(value: float) -> float:
            return panel_y + panel_height * (1 - value / y_max)

        svg.append(text(panel_x, panel_y - 17, label, font_size=15, font_weight=700))
        for tick_index in range(5):
            value = y_max * tick_index / 4
            y = py(value)
            svg.append(line(panel_x, y, panel_x + panel_width, y, class_="grid"))
            suffix = "%" if factor == 100 else ""
            svg.append(text(panel_x - 10, y + 4, f"{value:.2f}{suffix}", font_size=10, text_anchor="end", fill="#555"))
        for second in (0, 15, 30, 45, 60):
            x = px(second)
            svg.append(line(x, panel_y, x, panel_y + panel_height, class_="grid"))
            svg.append(text(x, panel_y + panel_height + 20, str(second), font_size=10, text_anchor="middle", fill="#555"))
        svg.append(line(panel_x, panel_y, panel_x, panel_y + panel_height, class_="axis"))
        svg.append(line(panel_x, panel_y + panel_height, panel_x + panel_width, panel_y + panel_height, class_="axis"))
        for implementation in IMPLEMENTATIONS:
            item = selected.get(implementation)
            if item is None:
                continue
            series = sorted(
                [
                    row
                    for row in rows
                    if row["run_id"] == item["run_id"]
                    and row.get(metric) not in (None, "")
                ],
                key=lambda row: float(row["elapsed_seconds"]),
            )
            for first, second in zip(series, series[1:]):
                svg.append(line(px(float(first["elapsed_seconds"])), py(factor * float(first[metric])), px(float(second["elapsed_seconds"])), py(factor * float(second[metric])), stroke=IMPLEMENTATION_COLORS[implementation], stroke_width=1.7, stroke_opacity=0.82))
            if series:
                final = series[-1]
                svg.append(circle(px(float(final["elapsed_seconds"])), py(factor * float(final[metric])), 4, fill=IMPLEMENTATION_COLORS[implementation], stroke="#FFFFFF", stroke_width=1))
    svg.append(text(width / 2, height - 25, "Training wall time (seconds)", font_size=13, font_weight=700, text_anchor="middle"))
    svg.append(text(55, height - 7, "No smoothing; exact traces: loss-dynamics.tsv", font_size=10, fill="#777"))
    write_svg(output, svg)
    return rows


def compute_rows(run_summary: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw = []
    for row in run_summary:
        if row["status"] != "completed":
            continue
        seconds = float(row["training_seconds"])
        raw.append(
            {
                "run_id": row["run_id"],
                "implementation": row["implementation"],
                "depth": int(row["depth"]),
                "width": int(row["width"]),
                "parameters": int(row["parameters"]),
                "learning_rate": float(row["configured_learning_rate"]),
                "pad_loss_weight": float(row["pad_loss_weight"]),
                "completed_training_steps": int(row["completed_training_steps"]),
                "training_examples_processed": int(row["training_examples_processed"]),
                "training_seconds": seconds,
                "examples_per_second": int(row["training_examples_processed"]) / seconds,
            }
        )
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in raw:
        groups[(row["implementation"], row["depth"], row["width"])].append(row)
    summary = []
    for (implementation, depth, width), group in sorted(groups.items()):
        steps = [row["completed_training_steps"] for row in group]
        throughput = [row["examples_per_second"] for row in group]
        summary.append(
            {
                "implementation": implementation,
                "depth": depth,
                "width": width,
                "hyperparameter_cells": len(group),
                "parameters_median": statistics.median(row["parameters"] for row in group),
                "steps_median": statistics.median(steps),
                "steps_min": min(steps),
                "steps_max": max(steps),
                "examples_per_second_median": statistics.median(throughput),
                "examples_per_second_min": min(throughput),
                "examples_per_second_max": max(throughput),
            }
        )
    return raw, summary


def plot_compute_scaling(
    raw: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    output: Path,
    *,
    completed: int,
    expected: int,
) -> None:
    width, height = 1510, 650
    left, top = 110, 165
    panel_width, panel_height = 590, 330
    column_gap = 95
    parameters = [row["parameters"] for row in raw] or [1e6, 1e7]
    log_min, log_max = log_bounds(parameters)
    ticks = x_ticks(log_min, log_max)
    metrics = (
        ("steps", "Optimizer steps completed in 60 s"),
        ("examples_per_second", "Training examples per second"),
    )
    svg = svg_start(
        width,
        height,
        "DLMS compute scaling under a fixed wall-time budget",
        "Training progress and throughput versus parameter count for plain and Loopholing DLMS.",
    )
    svg.extend(
        [
            text(55, 43, "What does Loopholing cost under fixed wall time?", font_size=25, font_weight=700),
            text(55, 72, "Faint points are LR × PAD cells; large points are medians and whiskers the full sweep range", font_size=14, fill="#555"),
            text(55, 98, status_line(completed, expected), font_size=12, fill="#666"),
        ]
    )
    for index, implementation in enumerate(IMPLEMENTATIONS):
        x = 920 + index * 210
        svg.append(circle(x, 115, 5, fill=IMPLEMENTATION_COLORS[implementation]))
        svg.append(text(x + 10, 120, IMPLEMENTATION_LABELS[implementation], font_size=12))

    for panel_index, (metric, label) in enumerate(metrics):
        panel_x = left + panel_index * (panel_width + column_gap)
        panel_y = top
        raw_key = "completed_training_steps" if metric == "steps" else "examples_per_second"
        summary_key = "steps_median" if metric == "steps" else "examples_per_second_median"
        minimum_key = "steps_min" if metric == "steps" else "examples_per_second_min"
        maximum_key = "steps_max" if metric == "steps" else "examples_per_second_max"
        y_max = nice_ceiling(max([float(row[raw_key]) for row in raw] or [1.0]) * 1.06)

        def px(value: float) -> float:
            return panel_x + panel_width * ((math.log10(value) - log_min) / (log_max - log_min))

        def py(value: float) -> float:
            return panel_y + panel_height * (1 - value / y_max)

        svg.append(text(panel_x, panel_y - 17, label, font_size=15, font_weight=700))
        for tick_index in range(5):
            value = y_max * tick_index / 4
            y = py(value)
            svg.append(line(panel_x, y, panel_x + panel_width, y, class_="grid"))
            svg.append(text(panel_x - 10, y + 4, f"{value:.0f}", font_size=10, text_anchor="end", fill="#555"))
        for tick in ticks:
            x = px(tick)
            svg.append(line(x, panel_y, x, panel_y + panel_height, class_="grid"))
            svg.append(text(x, panel_y + panel_height + 20, parameter_label(tick), font_size=10, text_anchor="middle", fill="#555"))
        svg.append(line(panel_x, panel_y, panel_x, panel_y + panel_height, class_="axis"))
        svg.append(line(panel_x, panel_y + panel_height, panel_x + panel_width, panel_y + panel_height, class_="axis"))
        for point in raw:
            svg.append(circle(px(point["parameters"]), py(point[raw_key]), 2.0, fill=IMPLEMENTATION_COLORS[point["implementation"]], fill_opacity=0.16))
        for implementation in IMPLEMENTATIONS:
            series = sorted(
                [row for row in summary if row["implementation"] == implementation],
                key=lambda row: row["parameters_median"],
            )
            for first, second in zip(series, series[1:]):
                svg.append(line(px(first["parameters_median"]), py(first[summary_key]), px(second["parameters_median"]), py(second[summary_key]), stroke=IMPLEMENTATION_COLORS[implementation], stroke_width=1.7, stroke_opacity=0.72))
            for point in series:
                x = px(point["parameters_median"])
                svg.append(line(x, py(point[minimum_key]), x, py(point[maximum_key]), stroke=IMPLEMENTATION_COLORS[implementation], stroke_width=1.2))
                svg.append(circle(x, py(point[summary_key]), 4.2, fill=IMPLEMENTATION_COLORS[implementation], stroke="#FFFFFF", stroke_width=1))
    svg.append(text(width / 2, height - 35, "Model state elements (log scale)", font_size=13, font_weight=700, text_anchor="middle"))
    svg.append(text(55, height - 10, "Sweep ranges summarize runtime variation across LR/PAD cells, not statistical uncertainty", font_size=10, fill="#777"))
    write_svg(output, svg)


def accuracy_line_rows(
    accuracy: list[dict[str, str]],
    expected: dict[str, dict[str, Any]],
    *,
    sampler: str,
    split: str,
) -> list[dict[str, Any]]:
    measured = {
        row["run_id"]: row
        for row in accuracy
        if row["sampler"] == sampler and row["split"] == split
    }
    rows = []
    for run_id, cell in sorted(expected.items()):
        item = measured.get(run_id)
        status = cell["status"]
        if status == "completed" and item is None:
            status = "missing_eval"
        rows.append(
            {
                **cell,
                "sampler": sampler,
                "split": split,
                "parameters": int(item["parameters"]) if item is not None else None,
                "correct": int(item["correct"]) if item is not None else None,
                "total": int(item["total"]) if item is not None else None,
                "strict_exact_accuracy": (
                    float(item["strict_exact_accuracy"]) if item is not None else None
                ),
            }
        )
    return rows


def plot_accuracy_lines(
    rows: list[dict[str, Any]],
    output: Path,
    *,
    sampler: str,
    split: str,
    completed: int,
    expected: int,
) -> None:
    width, height = 1840, 980
    left, top = 120, 195
    panel_width, panel_height = 370, 300
    column_gap, row_gap = 55, 105
    max_accuracy = max(
        [
            100 * row["strict_exact_accuracy"]
            for row in rows
            if row["strict_exact_accuracy"] is not None
        ]
        or [0.0]
    )
    y_max = min(100.0, max(5.0, math.ceil(max_accuracy * 1.04 / 5) * 5))
    indexed = {
        (
            row["implementation"],
            row["pad_loss_weight"],
            row["depth"],
            row["width"],
            row["learning_rate"],
        ): row
        for row in rows
    }
    svg = svg_start(
        width,
        height,
        f"{PROCESS_LABEL} {sampler} {split} accuracy by model size and learning rate",
        "Strict exact accuracy versus learning rate. Panels are grouped by method and PAD loss weight; each line is one depth and width architecture.",
    )
    svg.extend(
        [
            text(55, 43, f"{PROCESS_LABEL}: {sampler} sampler — {SPLIT_LABELS[split]}", font_size=25, font_weight=700),
            text(55, 72, "Panels: method × PAD loss weight. Lines: depth × width model size. One seed; no uncertainty estimate.", font_size=14, fill="#555"),
            text(55, 98, status_line(completed, expected), font_size=12, fill="#666"),
        ]
    )
    for legend_index, (depth, model_width) in enumerate(ARCHITECTURES):
        legend_row, legend_column = divmod(legend_index, 5)
        x = 650 + legend_column * 220
        y = 123 + legend_row * 24
        svg.append(line(x, y - 4, x + 18, y - 4, stroke=ARCHITECTURE_COLORS[(depth, model_width)], stroke_width=2.2))
        svg.append(circle(x + 9, y - 4, 2.7, fill=ARCHITECTURE_COLORS[(depth, model_width)]))
        svg.append(text(x + 25, y, f"d{depth} × w{model_width}", font_size=10, fill="#444"))

    for method_index, implementation in enumerate(IMPLEMENTATIONS):
        panel_y = top + method_index * (panel_height + row_gap)
        svg.append(text(55, panel_y + panel_height / 2, IMPLEMENTATION_LABELS[implementation], font_size=13, font_weight=700, text_anchor="middle", transform=f"rotate(-90 55 {panel_y + panel_height / 2:.0f})"))
        for pad_index, pad_weight in enumerate(SWEEP_PAD_WEIGHTS):
            panel_x = left + pad_index * (panel_width + column_gap)

            def px(value: float) -> float:
                position = SWEEP_LEARNING_RATES.index(value)
                return panel_x + 38 + (panel_width - 54) * position / (len(SWEEP_LEARNING_RATES) - 1)

            def py(value: float) -> float:
                return panel_y + panel_height * (1 - value / y_max)

            svg.append(text(panel_x, panel_y - 18, f"PAD weight {pad_weight:g}", font_size=14, font_weight=700))
            for tick_index in range(5):
                value = y_max * tick_index / 4
                y = py(value)
                svg.append(line(panel_x, y, panel_x + panel_width, y, class_="grid"))
                svg.append(text(panel_x - 8, y + 4, f"{value:.1f}%", font_size=9, text_anchor="end", fill="#555"))
            for learning_rate in SWEEP_LEARNING_RATES:
                x = px(learning_rate)
                svg.append(line(x, panel_y, x, panel_y + panel_height, class_="grid"))
                svg.append(text(x, panel_y + panel_height + 19, f"{learning_rate:.0e}", font_size=9, text_anchor="middle", fill="#555"))
            svg.append(line(panel_x, panel_y, panel_x, panel_y + panel_height, class_="axis"))
            svg.append(line(panel_x, panel_y + panel_height, panel_x + panel_width, panel_y + panel_height, class_="axis"))

            panel_rows = [
                row
                for row in rows
                if row["implementation"] == implementation
                and row["pad_loss_weight"] == pad_weight
            ]
            completed_cells = sum(row["status"] == "completed" for row in panel_rows)
            failed_cells = sum(row["status"] not in {"completed", "pending"} for row in panel_rows)
            svg.append(text(panel_x + panel_width, panel_y + panel_height - 8, f"{completed_cells}/36 cells complete" + (f" · {failed_cells} failed" if failed_cells else ""), font_size=9, text_anchor="end", fill="#9B1C1C" if failed_cells else "#666"))

            for depth, model_width in ARCHITECTURES:
                points = []
                for learning_rate in SWEEP_LEARNING_RATES:
                    item = indexed.get((implementation, pad_weight, depth, model_width, learning_rate))
                    if item is not None and item["status"] == "completed":
                        points.append((learning_rate, item["strict_exact_accuracy"]))
                    else:
                        points.append((learning_rate, None))
                color = ARCHITECTURE_COLORS[(depth, model_width)]
                for (left_lr, left_value), (right_lr, right_value) in zip(points, points[1:]):
                    if left_value is not None and right_value is not None:
                        svg.append(line(px(left_lr), py(100 * left_value), px(right_lr), py(100 * right_value), stroke=color, stroke_width=1.55, stroke_opacity=0.82))
                for learning_rate, value in points:
                    if value is not None:
                        svg.append(circle(px(learning_rate), py(100 * value), 3.1, fill=color, stroke="#FFFFFF", stroke_width=0.7))
    svg.append(text(width / 2, height - 30, "Learning rate", font_size=13, font_weight=700, text_anchor="middle"))
    svg.append(text(21, height / 2, "Strict exact accuracy", font_size=13, font_weight=700, transform=f"rotate(-90 21 {height / 2:.0f})"))
    svg.append(text(55, height - 9, "Gaps represent pending, failed, or missing-evaluation cells; exact values/status: matching accuracy-lines-*.tsv", font_size=10, fill="#777"))
    write_svg(output, svg)


def main() -> None:
    global PROCESS_LABEL
    args = parse_args()
    PROCESS_LABEL = "masked p0" if args.endpoint == "p0" else "uniform p1"
    output_dir = args.output_dir or args.run_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_summary = read_tsv(args.run_dir / "run-summary.tsv")
    trace = read_tsv(args.run_dir / "training-trace.tsv")
    accuracy = read_tsv(args.run_dir / "accuracy-summary.tsv")
    completed = sum(row["status"] == "completed" for row in run_summary)
    if completed == 0:
        raise ValueError("plotting requires at least one completed sweep cell")

    expected = expected_cells(args.run_dir)
    accuracy_line_fields = [
        "run_id", "implementation", "sampler", "split", "depth", "width",
        "status", "parameters", "learning_rate", "pad_loss_weight", "correct", "total",
        "strict_exact_accuracy",
    ]
    for sampler in COMMON_SAMPLERS:
        for split in SPLITS:
            line_rows = accuracy_line_rows(
                accuracy,
                expected,
                sampler=sampler,
                split=split,
            )
            stem = f"accuracy-lines-{sampler}-{split}"
            write_tsv(output_dir / f"{stem}.tsv", line_rows, accuracy_line_fields)
            plot_accuracy_lines(
                line_rows,
                output_dir / f"{stem}.svg",
                sampler=sampler,
                split=split,
                completed=completed,
                expected=args.expected_runs,
            )

    selected_loss = select_loss_runs(accuracy)
    loss_rows = plot_loss_dynamics(
        trace,
        selected_loss,
        output_dir / "loss-dynamics.svg",
        completed=completed,
        expected=args.expected_runs,
    )
    loss_fields = list(trace[0].keys())
    write_tsv(output_dir / "loss-dynamics.tsv", loss_rows, loss_fields)

    compute_raw, compute_summary = compute_rows(run_summary)
    compute_raw_fields = [
        "run_id", "implementation", "depth", "width", "parameters", "learning_rate",
        "pad_loss_weight", "completed_training_steps", "training_examples_processed",
        "training_seconds", "examples_per_second",
    ]
    compute_summary_fields = [
        "implementation", "depth", "width", "hyperparameter_cells",
        "parameters_median", "steps_median", "steps_min", "steps_max",
        "examples_per_second_median", "examples_per_second_min",
        "examples_per_second_max",
    ]
    write_tsv(output_dir / "compute-scaling-raw.tsv", compute_raw, compute_raw_fields)
    write_tsv(output_dir / "compute-scaling-summary.tsv", compute_summary, compute_summary_fields)
    plot_compute_scaling(
        compute_raw,
        compute_summary,
        output_dir / "compute-scaling.svg",
        completed=completed,
        expected=args.expected_runs,
    )

    for path in sorted(output_dir.glob("*.svg")):
        print(path)


if __name__ == "__main__":
    main()
