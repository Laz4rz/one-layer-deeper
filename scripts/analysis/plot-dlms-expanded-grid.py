#!/usr/bin/env python3
"""Merge the Easy1 DLMS base/expansion runs and render publication figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from html import escape
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any, Iterable


ENDPOINTS = ("p0", "p1")
IMPLEMENTATIONS = ("dlms", "loopholing_dlms")
SAMPLERS = ("ancestral", "adaptive")
SPLITS = ("train", "test", "ood")
LEARNING_RATES = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
WIDTHS = (64, 128, 256, 512, 1024)
DEPTHS = (2, 4, 8)
PAD_WEIGHTS = (0.0, 0.1, 0.3, 1.0)
ARCHITECTURES = tuple((depth, width) for depth in DEPTHS for width in WIDTHS)
ENDPOINT_LABELS = {"p0": "Masked p0", "p1": "Uniform p1"}
IMPLEMENTATION_LABELS = {
    "dlms": "Plain DLMS",
    "loopholing_dlms": "Loopholing DLMS",
}
SPLIT_LABELS = {
    "train": "Train (n=600)",
    "test": "ID / test (n=150)",
    "ood": "OOD (n=100)",
}
WIDTH_COLORS = {
    64: "#0072B2",
    128: "#56B4E9",
    256: "#009E73",
    512: "#D55E00",
    1024: "#7A5195",
}
SERIES_COLORS = {
    ("p0", "dlms"): "#0072B2",
    ("p0", "loopholing_dlms"): "#D55E00",
    ("p1", "dlms"): "#009E73",
    ("p1", "loopholing_dlms"): "#7A5195",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-p0-run-dir", required=True, type=Path)
    parser.add_argument("--base-p1-run-dir", required=True, type=Path)
    parser.add_argument("--expansion-run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def attrs(values: dict[str, Any]) -> str:
    return " ".join(
        f'{(key[:-1] if key.endswith("_") else key).replace("_", "-")}="{escape(str(value))}"'
        for key, value in values.items()
    )


def text(x: float, y: float, value: str, **settings: Any) -> str:
    return f'<text x="{x:.2f}" y="{y:.2f}" {attrs(settings)}>{escape(value)}</text>'


def line(x1: float, y1: float, x2: float, y2: float, **settings: Any) -> str:
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'{attrs(settings)}/>'
    )


def rect(x: float, y: float, width: float, height: float, **settings: Any) -> str:
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
        f'{attrs(settings)}/>'
    )


def circle(x: float, y: float, radius: float, **settings: Any) -> str:
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" {attrs(settings)}/>'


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


def write_tsv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def lerp_color(low: str, high: str, fraction: float) -> str:
    fraction = min(max(fraction, 0.0), 1.0)
    low_rgb = tuple(int(low[index : index + 2], 16) for index in (1, 3, 5))
    high_rgb = tuple(int(high[index : index + 2], 16) for index in (1, 3, 5))
    values = tuple(
        round(start + fraction * (end - start))
        for start, end in zip(low_rgb, high_rgb, strict=True)
    )
    return "#" + "".join(f"{value:02X}" for value in values)


def diverging_color(value: float, limit: float) -> str:
    if limit <= 0:
        return "#F7F7F7"
    fraction = min(abs(value) / limit, 1.0)
    return (
        lerp_color("#F7F7F7", "#B2182B", fraction)
        if value >= 0
        else lerp_color("#F7F7F7", "#2166AC", fraction)
    )


def luminance(color: str) -> float:
    channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def parameter_label(value: float) -> str:
    if value < 1e6:
        return f"{value / 1e3:.0f}K"
    if value < 10e6:
        return f"{value / 1e6:.1f}M"
    return f"{value / 1e6:.0f}M"


def accuracy_ceiling(values: Iterable[float]) -> float:
    maximum = max(list(values) or [0.0])
    return min(100.0, max(5.0, math.ceil(maximum * 1.04 / 5) * 5))


def config_key(config: dict[str, Any]) -> tuple[Any, ...]:
    return (
        config["endpoint"],
        config["implementation"],
        float(config["learning_rate"]),
        int(config["depth"]),
        int(config["width"]),
        float(config["pad_loss_weight"]),
        int(config["seed"]),
    )


def load_results(
    sources: list[tuple[str, Path]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    run_rows: list[dict[str, Any]] = []
    accuracy_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    seen: dict[tuple[Any, ...], str] = {}
    for source_name, run_dir in sources:
        for result_path in sorted((run_dir / "results").glob("*.json")):
            result = json.loads(result_path.read_text(encoding="utf-8"))
            config = result["config"]
            key = config_key(config)
            if key in seen:
                duplicates.append(
                    {
                        "key": repr(key),
                        "first_run_id": seen[key],
                        "duplicate_run_id": config["run_id"],
                    }
                )
                continue
            seen[key] = config["run_id"]
            common = {
                "source": source_name,
                "source_run_dir": str(run_dir),
                "run_id": config["run_id"],
                "endpoint": config["endpoint"],
                "implementation": config["implementation"],
                "learning_rate": float(config["learning_rate"]),
                "width": int(config["width"]),
                "depth": int(config["depth"]),
                "heads": int(config["heads"]),
                "pad_loss_weight": float(config["pad_loss_weight"]),
                "parameters": int(config["parameters"]),
                "seed": int(config["seed"]),
            }
            run_rows.append(
                {
                    **common,
                    "status": result["status"],
                    "completed_training_steps": result["completed_training_steps"],
                    "training_examples_processed": result["training_examples_processed"],
                    "training_seconds": result["training_seconds"],
                    "final_train_loss": result["final_train_loss"],
                }
            )
            for item in result["evaluations"]:
                accuracy_rows.append({**common, **item})
            for item in result["training_trace"]:
                trace_rows.append({**common, **item})
    return run_rows, accuracy_rows, trace_rows, duplicates


def load_failed_cells(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for status_path in sorted((run_dir / "status" / "runs").glob("*.exit-code")):
        if status_path.name.endswith(".wandb-exit-code"):
            continue
        if status_path.read_text(encoding="utf-8").strip() == "0":
            continue
        run_id = status_path.name.removesuffix(".exit-code")
        config_path = run_dir / "configs" / "runs" / f"{run_id}.env"
        if not config_path.exists():
            rows.append(
                {
                    "run_id": run_id,
                    "status": "failed",
                    "failure_reason": "missing immutable run config",
                    "divergence_step": "",
                }
            )
            continue
        config = {}
        for line_value in config_path.read_text(encoding="utf-8").splitlines():
            if "=" in line_value:
                key, value = line_value.split("=", 1)
                config[key] = value
        log_path = run_dir / "logs" / "runs" / f"{run_id}.log"
        log_value = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        divergence = re.search(
            r"FloatingPointError: non-finite training loss at step (\d+)",
            log_value,
        )
        rows.append(
            {
                "run_id": run_id,
                "endpoint": config["ENDPOINT"],
                "implementation": config["IMPLEMENTATION"],
                "learning_rate": float(config["LEARNING_RATE"]),
                "depth": int(config["NUM_BLOCKS"]),
                "width": int(config["D_MODEL"]),
                "pad_loss_weight": float(config["PAD_LOSS_WEIGHT"]),
                "status": "diverged" if divergence else "failed",
                "failure_reason": (
                    "non-finite training loss" if divergence else "unclassified nonzero exit"
                ),
                "divergence_step": int(divergence.group(1)) if divergence else "",
            }
        )
    return rows


def coverage_rows(
    run_rows: list[dict[str, Any]], failed_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    indexed = {
        (
            row["endpoint"],
            row["implementation"],
            row["learning_rate"],
            row["depth"],
            row["width"],
            row["pad_loss_weight"],
        ): row
        for row in run_rows
    }
    failed_indexed = {
        (
            row.get("endpoint"),
            row.get("implementation"),
            row.get("learning_rate"),
            row.get("depth"),
            row.get("width"),
            row.get("pad_loss_weight"),
        ): row
        for row in failed_rows
        if row.get("endpoint") is not None
    }
    rows = []
    for endpoint in ENDPOINTS:
        for implementation in IMPLEMENTATIONS:
            for learning_rate in LEARNING_RATES:
                for depth in DEPTHS:
                    for width in WIDTHS:
                        for pad_weight in PAD_WEIGHTS:
                            key = (
                                endpoint,
                                implementation,
                                learning_rate,
                                depth,
                                width,
                                pad_weight,
                            )
                            item = indexed.get(key)
                            failed_item = failed_indexed.get(key)
                            rows.append(
                                {
                                    "endpoint": endpoint,
                                    "implementation": implementation,
                                    "learning_rate": learning_rate,
                                    "depth": depth,
                                    "width": width,
                                    "pad_loss_weight": pad_weight,
                                    "status": (
                                        item["status"]
                                        if item is not None
                                        else failed_item["status"]
                                        if failed_item is not None
                                        else "missing"
                                    ),
                                    "run_id": (
                                        item["run_id"]
                                        if item is not None
                                        else failed_item["run_id"]
                                        if failed_item is not None
                                        else ""
                                    ),
                                    "source": item["source"] if item is not None else "",
                                    "parameters": item["parameters"] if item is not None else "",
                                    "failure_reason": failed_item["failure_reason"] if failed_item is not None else "",
                                    "divergence_step": failed_item["divergence_step"] if failed_item is not None else "",
                                }
                            )
    return rows


def accuracy_index(rows: list[dict[str, Any]]) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {
        (
            row["endpoint"],
            row["implementation"],
            row["sampler"],
            row["split"],
            row["learning_rate"],
            row["depth"],
            row["width"],
            row["pad_loss_weight"],
        ): row
        for row in rows
        if row["sampler"] in SAMPLERS
    }


def filtered_accuracy(
    rows: list[dict[str, Any]], *, endpoint: str, sampler: str, split: str
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["endpoint"] == endpoint
        and row["sampler"] == sampler
        and row["split"] == split
    ]


def plot_lr_response(
    rows: list[dict[str, Any]],
    coverage: list[dict[str, Any]],
    output: Path,
    *,
    endpoint: str,
    sampler: str,
    split: str,
) -> None:
    width, height = 1840, 990
    left, top = 120, 205
    panel_width, panel_height = 370, 300
    column_gap, row_gap = 55, 110
    y_max = accuracy_ceiling(100 * row["strict_exact_accuracy"] for row in rows)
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
    coverage_indexed = {
        (
            row["implementation"], row["pad_loss_weight"], row["depth"],
            row["width"], row["learning_rate"],
        ): row["status"]
        for row in coverage
        if row["endpoint"] == endpoint
    }
    divergence_count = sum(status == "diverged" for status in coverage_indexed.values())
    measured_count = sum(status == "completed" for status in coverage_indexed.values())
    svg = svg_start(
        width,
        height,
        f"{ENDPOINT_LABELS[endpoint]} {sampler} {split} learning-rate response",
        "Strict exact accuracy against learning rate. Panels are method by PAD weight; color encodes width and stroke/marker size encodes depth.",
    )
    svg.extend(
        [
            text(55, 43, f"{ENDPOINT_LABELS[endpoint]}: learning-rate response — {SPLIT_LABELS[split]}", font_size=25, font_weight=700),
            text(55, 72, f"{sampler} sampler · panels: method × PAD weight · color: width · line weight: depth", font_size=14, fill="#555"),
            text(55, 98, f"{measured_count} measured + {divergence_count} numerically diverged endpoint cells · seed 74 only; no uncertainty estimate", font_size=12, fill="#666"),
            text(1490, 152, "×n = diverged architectures (not 0% accuracy)", font_size=10, fill="#9B2226"),
        ]
    )
    for index, model_width in enumerate(WIDTHS):
        x = 650 + index * 190
        svg.append(line(x, 120, x + 20, 120, stroke=WIDTH_COLORS[model_width], stroke_width=2))
        svg.append(circle(x + 10, 120, 3, fill=WIDTH_COLORS[model_width]))
        svg.append(text(x + 27, 124, f"width {model_width}", font_size=10))
    for index, depth in enumerate(DEPTHS):
        x = 870 + index * 220
        stroke_width = {2: 1.1, 4: 1.8, 8: 2.6}[depth]
        radius = {2: 2.2, 4: 3.1, 8: 4.0}[depth]
        svg.append(line(x, 148, x + 24, 148, stroke="#444", stroke_width=stroke_width))
        svg.append(circle(x + 12, 148, radius, fill="#444"))
        svg.append(text(x + 32, 152, f"depth {depth}", font_size=10))

    log_min, log_max = math.log10(LEARNING_RATES[0]), math.log10(LEARNING_RATES[-1])
    for method_index, implementation in enumerate(IMPLEMENTATIONS):
        panel_y = top + method_index * (panel_height + row_gap)
        svg.append(text(55, panel_y + panel_height / 2, IMPLEMENTATION_LABELS[implementation], font_size=13, font_weight=700, text_anchor="middle", transform=f"rotate(-90 55 {panel_y + panel_height / 2:.0f})"))
        for pad_index, pad_weight in enumerate(PAD_WEIGHTS):
            panel_x = left + pad_index * (panel_width + column_gap)

            def px(value: float) -> float:
                return panel_x + 34 + (panel_width - 50) * (
                    (math.log10(value) - log_min) / (log_max - log_min)
                )

            def py(value: float) -> float:
                return panel_y + panel_height * (1 - value / y_max)

            svg.append(text(panel_x, panel_y - 18, f"PAD weight {pad_weight:g}", font_size=14, font_weight=700))
            for learning_rate in LEARNING_RATES:
                count = sum(
                    coverage_indexed.get(
                        (implementation, pad_weight, depth, model_width, learning_rate)
                    ) == "diverged"
                    for depth, model_width in ARCHITECTURES
                )
                if count:
                    svg.append(text(px(learning_rate), panel_y - 3, f"×{count}", font_size=9, font_weight=700, text_anchor="middle", fill="#9B2226"))
            for tick_index in range(5):
                value = y_max * tick_index / 4
                y = py(value)
                svg.append(line(panel_x, y, panel_x + panel_width, y, class_="grid"))
                svg.append(text(panel_x - 8, y + 4, f"{value:.1f}%", font_size=9, text_anchor="end", fill="#555"))
            for learning_rate in LEARNING_RATES:
                x = px(learning_rate)
                svg.append(line(x, panel_y, x, panel_y + panel_height, class_="grid"))
                svg.append(text(x, panel_y + panel_height + 19, f"{learning_rate:.0e}", font_size=8, text_anchor="middle", fill="#555"))
            svg.append(line(panel_x, panel_y, panel_x, panel_y + panel_height, class_="axis"))
            svg.append(line(panel_x, panel_y + panel_height, panel_x + panel_width, panel_y + panel_height, class_="axis"))
            for depth, model_width in ARCHITECTURES:
                points = []
                for learning_rate in LEARNING_RATES:
                    item = indexed.get((implementation, pad_weight, depth, model_width, learning_rate))
                    points.append((learning_rate, None if item is None else item["strict_exact_accuracy"]))
                color = WIDTH_COLORS[model_width]
                stroke_width = {2: 1.1, 4: 1.8, 8: 2.6}[depth]
                radius = {2: 2.2, 4: 3.1, 8: 4.0}[depth]
                for (left_lr, left_value), (right_lr, right_value) in zip(points, points[1:]):
                    if left_value is not None and right_value is not None:
                        svg.append(line(px(left_lr), py(100 * left_value), px(right_lr), py(100 * right_value), stroke=color, stroke_width=stroke_width, stroke_opacity=0.78))
                for learning_rate, value in points:
                    if value is not None:
                        svg.append(circle(px(learning_rate), py(100 * value), radius, fill=color, stroke="#FFFFFF", stroke_width=0.7))
    svg.append(text(width / 2, height - 28, "Learning rate (log scale)", font_size=13, font_weight=700, text_anchor="middle"))
    svg.append(text(21, height / 2, "Strict exact accuracy", font_size=13, font_weight=700, transform=f"rotate(-90 21 {height / 2:.0f})"))
    svg.append(text(55, height - 8, "All panels share the displayed accuracy scale · diverged segments are omitted and counted above their LR · exact cells: matching TSV", font_size=10, fill="#777"))
    write_svg(output, svg)


def architecture_order(run_rows: list[dict[str, Any]]) -> list[tuple[int, int]]:
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for row in run_rows:
        groups[(row["depth"], row["width"])].append(row["parameters"])
    return sorted(
        ARCHITECTURES,
        key=lambda item: statistics.median(groups[item]) if groups[item] else math.inf,
    )


def draw_color_legend(
    svg: list[str], *, x: float, y: float, width: float, low: float, high: float,
    low_color: str, high_color: str, suffix: str = "%"
) -> None:
    steps = 8
    for index in range(steps):
        fraction = index / (steps - 1)
        svg.append(rect(x + index * width / steps, y, width / steps + 0.5, 14, fill=lerp_color(low_color, high_color, fraction)))
    svg.append(text(x, y + 30, f"{low:.1f}{suffix}", font_size=9, fill="#555"))
    svg.append(text(x + width, y + 30, f"{high:.1f}{suffix}", font_size=9, text_anchor="end", fill="#555"))


def plot_accuracy_heatmap(
    rows: list[dict[str, Any]],
    run_rows: list[dict[str, Any]],
    coverage: list[dict[str, Any]],
    output: Path,
    *,
    endpoint: str,
    sampler: str,
    split: str,
) -> None:
    width, height = 1980, 1120
    left, top = 150, 185
    panel_width, panel_height = 400, 350
    column_gap, row_gap = 75, 105
    cell_width, cell_height = 35, 20
    y_max = accuracy_ceiling(100 * row["strict_exact_accuracy"] for row in rows)
    architectures = architecture_order(run_rows)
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
    coverage_indexed = {
        (
            row["implementation"], row["pad_loss_weight"], row["depth"],
            row["width"], row["learning_rate"],
        ): row["status"]
        for row in coverage
        if row["endpoint"] == endpoint
    }
    divergence_count = sum(status == "diverged" for status in coverage_indexed.values())
    measured_count = sum(status == "completed" for status in coverage_indexed.values())
    svg = svg_start(
        width,
        height,
        f"{ENDPOINT_LABELS[endpoint]} {sampler} {split} accuracy heatmap",
        "Strict exact accuracy heatmaps with model size ordered by parameter count and learning rate on a log-ordered categorical axis.",
    )
    svg.extend(
        [
            text(55, 43, f"{ENDPOINT_LABELS[endpoint]}: accuracy landscape — {SPLIT_LABELS[split]}", font_size=25, font_weight=700),
            text(55, 72, f"{sampler} sampler · rows ordered by parameter count · columns are learning rates", font_size=14, fill="#555"),
            text(55, 98, f"{measured_count} measured + {divergence_count} numerically diverged endpoint cells · one seed (74); color is accuracy", font_size=12, fill="#666"),
            rect(1510, 146, 13, 13, fill="#FDE2E1", stroke="#9B2226", stroke_width=0.8),
            line(1512, 148, 1521, 157, stroke="#9B2226", stroke_width=1.4),
            line(1521, 148, 1512, 157, stroke="#9B2226", stroke_width=1.4),
            text(1529, 157, "numerical divergence", font_size=9, fill="#555"),
        ]
    )
    draw_color_legend(svg, x=1510, y=112, width=330, low=0, high=y_max, low_color="#F7FBFF", high_color="#0868AC")
    for method_index, implementation in enumerate(IMPLEMENTATIONS):
        panel_y = top + method_index * (panel_height + row_gap)
        svg.append(text(55, panel_y + panel_height / 2, IMPLEMENTATION_LABELS[implementation], font_size=13, font_weight=700, text_anchor="middle", transform=f"rotate(-90 55 {panel_y + panel_height / 2:.0f})"))
        for pad_index, pad_weight in enumerate(PAD_WEIGHTS):
            panel_x = left + pad_index * (panel_width + column_gap)
            grid_x, grid_y = panel_x + 110, panel_y + 25
            svg.append(text(panel_x, panel_y - 14, f"PAD weight {pad_weight:g}", font_size=14, font_weight=700))
            for column, learning_rate in enumerate(LEARNING_RATES):
                svg.append(text(grid_x + column * cell_width + cell_width / 2, grid_y - 8, f"{learning_rate:.0e}", font_size=8, text_anchor="middle", fill="#555"))
            for row_index, (depth, model_width) in enumerate(architectures):
                y = grid_y + row_index * cell_height
                svg.append(text(grid_x - 7, y + cell_height / 2 + 3, f"d{depth}×w{model_width}", font_size=8, text_anchor="end", fill="#555"))
                for column, learning_rate in enumerate(LEARNING_RATES):
                    x = grid_x + column * cell_width
                    item = indexed.get((implementation, pad_weight, depth, model_width, learning_rate))
                    status = coverage_indexed.get((implementation, pad_weight, depth, model_width, learning_rate))
                    if status == "diverged":
                        color = "#FDE2E1"
                    elif item is None:
                        color = "#ECEFF1"
                    else:
                        value = 100 * item["strict_exact_accuracy"]
                        color = lerp_color("#F7FBFF", "#0868AC", value / y_max)
                    svg.append(rect(x, y, cell_width - 1, cell_height - 1, fill=color, stroke="#FFFFFF", stroke_width=0.5))
                    if status == "diverged":
                        svg.append(line(x + 6, y + 4, x + cell_width - 7, y + cell_height - 5, stroke="#9B2226", stroke_width=1.3))
                        svg.append(line(x + cell_width - 7, y + 4, x + 6, y + cell_height - 5, stroke="#9B2226", stroke_width=1.3))
            svg.append(text(grid_x + 4 * cell_width, grid_y + len(architectures) * cell_height + 24, "Learning rate →", font_size=9, text_anchor="middle", fill="#555"))
    svg.append(text(22, height / 2, "Model size (ascending parameters)", font_size=12, font_weight=700, transform=f"rotate(-90 22 {height / 2:.0f})"))
    svg.append(text(55, height - 10, "Red × cells numerically diverged; gray cells are unobserved; neither means zero · exact values/status: matching TSV + grid-coverage.tsv", font_size=10, fill="#777"))
    write_svg(output, svg)


def paired_method_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (
            row["endpoint"], row["sampler"], row["split"], row["learning_rate"],
            row["depth"], row["width"], row["pad_loss_weight"],
        )
        indexed[key][row["implementation"]] = row
    result = []
    for key, methods in sorted(indexed.items()):
        if set(methods) != set(IMPLEMENTATIONS):
            continue
        endpoint, sampler, split, learning_rate, depth, width, pad_weight = key
        plain, loophole = methods["dlms"], methods["loopholing_dlms"]
        result.append(
            {
                "endpoint": endpoint,
                "sampler": sampler,
                "split": split,
                "learning_rate": learning_rate,
                "depth": depth,
                "width": width,
                "pad_loss_weight": pad_weight,
                "plain_run_id": plain["run_id"],
                "loopholing_run_id": loophole["run_id"],
                "plain_accuracy": plain["strict_exact_accuracy"],
                "loopholing_accuracy": loophole["strict_exact_accuracy"],
                "delta_pp": 100 * (loophole["strict_exact_accuracy"] - plain["strict_exact_accuracy"]),
            }
        )
    return result


def paired_endpoint_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (
            row["implementation"], row["sampler"], row["split"], row["learning_rate"],
            row["depth"], row["width"], row["pad_loss_weight"],
        )
        indexed[key][row["endpoint"]] = row
    result = []
    for key, endpoints in sorted(indexed.items()):
        if set(endpoints) != set(ENDPOINTS):
            continue
        implementation, sampler, split, learning_rate, depth, width, pad_weight = key
        p0, p1 = endpoints["p0"], endpoints["p1"]
        result.append(
            {
                "implementation": implementation,
                "sampler": sampler,
                "split": split,
                "learning_rate": learning_rate,
                "depth": depth,
                "width": width,
                "pad_loss_weight": pad_weight,
                "p0_run_id": p0["run_id"],
                "p1_run_id": p1["run_id"],
                "p0_accuracy": p0["strict_exact_accuracy"],
                "p1_accuracy": p1["strict_exact_accuracy"],
                "delta_pp": 100 * (p1["strict_exact_accuracy"] - p0["strict_exact_accuracy"]),
            }
        )
    return result


def plot_delta_heatmap(
    rows: list[dict[str, Any]],
    run_rows: list[dict[str, Any]],
    output: Path,
    *,
    title_value: str,
    subtitle: str,
    diverged_coordinates: set[tuple[float, int, int, float]],
) -> None:
    width, height = 1940, 690
    left, top = 135, 175
    panel_width, panel_height = 400, 390
    column_gap = 70
    cell_width, cell_height = 35, 23
    architectures = architecture_order(run_rows)
    limit = max(1.0, math.ceil(max([abs(row["delta_pp"]) for row in rows] or [0.0])))
    indexed = {
        (row["pad_loss_weight"], row["depth"], row["width"], row["learning_rate"]): row
        for row in rows
    }
    svg = svg_start(width, height, title_value, subtitle)
    svg.extend(
        [
            text(55, 43, title_value, font_size=25, font_weight=700),
            text(55, 72, subtitle, font_size=14, fill="#555"),
            text(55, 98, "Paired cells only · red is positive, blue is negative · percentage-point scale centered at zero", font_size=12, fill="#666"),
        ]
    )
    legend_x, legend_y, legend_width = 1460, 112, 330
    for index in range(9):
        value = -limit + 2 * limit * index / 8
        svg.append(rect(legend_x + index * legend_width / 9, legend_y, legend_width / 9 + 0.5, 14, fill=diverging_color(value, limit)))
    svg.append(text(legend_x, legend_y + 30, f"−{limit:.1f} pp", font_size=9, fill="#555"))
    svg.append(text(legend_x + legend_width / 2, legend_y + 30, "0", font_size=9, text_anchor="middle", fill="#555"))
    svg.append(text(legend_x + legend_width, legend_y + 30, f"+{limit:.1f} pp", font_size=9, text_anchor="end", fill="#555"))
    for pad_index, pad_weight in enumerate(PAD_WEIGHTS):
        panel_x = left + pad_index * (panel_width + column_gap)
        grid_x, grid_y = panel_x + 105, top + 25
        svg.append(text(panel_x, top - 14, f"PAD weight {pad_weight:g}", font_size=14, font_weight=700))
        for column, learning_rate in enumerate(LEARNING_RATES):
            svg.append(text(grid_x + column * cell_width + cell_width / 2, grid_y - 8, f"{learning_rate:.0e}", font_size=8, text_anchor="middle", fill="#555"))
        for row_index, (depth, model_width) in enumerate(architectures):
            y = grid_y + row_index * cell_height
            svg.append(text(grid_x - 7, y + cell_height / 2 + 3, f"d{depth}×w{model_width}", font_size=8, text_anchor="end", fill="#555"))
            for column, learning_rate in enumerate(LEARNING_RATES):
                x = grid_x + column * cell_width
                item = indexed.get((pad_weight, depth, model_width, learning_rate))
                coordinate = (pad_weight, depth, model_width, learning_rate)
                is_diverged = coordinate in diverged_coordinates and item is None
                color = "#FDE2E1" if is_diverged else "#ECEFF1" if item is None else diverging_color(item["delta_pp"], limit)
                svg.append(rect(x, y, cell_width - 1, cell_height - 1, fill=color, stroke="#FFFFFF", stroke_width=0.5))
                if is_diverged:
                    svg.append(line(x + 6, y + 5, x + cell_width - 7, y + cell_height - 6, stroke="#9B2226", stroke_width=1.3))
                    svg.append(line(x + cell_width - 7, y + 5, x + 6, y + cell_height - 6, stroke="#9B2226", stroke_width=1.3))
        svg.append(text(grid_x + 4 * cell_width, grid_y + len(architectures) * cell_height + 24, "Learning rate →", font_size=9, text_anchor="middle", fill="#555"))
    svg.append(text(22, height / 2, "Model size (ascending parameters)", font_size=12, font_weight=700, transform=f"rotate(-90 22 {height / 2:.0f})"))
    svg.append(text(55, height - 10, "Red × means at least one paired run diverged; gray is otherwise unmatched/missing · exact paired values: matching TSV", font_size=10, fill="#777"))
    write_svg(output, svg)


def select_id_frontier(accuracy_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: dict[tuple[str, str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in accuracy_rows:
        if row["sampler"] in SAMPLERS and row["split"] == "test":
            candidates[(row["endpoint"], row["implementation"], row["sampler"], row["depth"], row["width"])].append(row)
    by_run = {(row["run_id"], row["sampler"], row["split"]): row for row in accuracy_rows}
    selected = []
    for key, group in sorted(candidates.items()):
        endpoint, implementation, sampler, depth, width = key
        best = max(
            group,
            key=lambda row: (
                row["strict_exact_accuracy"],
                -row["learning_rate"],
                -row["pad_loss_weight"],
            ),
        )
        for split in SPLITS:
            item = by_run.get((best["run_id"], sampler, split))
            if item is None:
                continue
            selected.append(
                {
                    "endpoint": endpoint,
                    "implementation": implementation,
                    "sampler": sampler,
                    "split": split,
                    "depth": depth,
                    "width": width,
                    "parameters": item["parameters"],
                    "selected_run_id": best["run_id"],
                    "selected_learning_rate": best["learning_rate"],
                    "selected_pad_loss_weight": best["pad_loss_weight"],
                    "selection_split": "test",
                    "correct": item["correct"],
                    "total": item["total"],
                    "strict_exact_accuracy": item["strict_exact_accuracy"],
                }
            )
    return selected


def plot_scaling_frontier(rows: list[dict[str, Any]], output: Path) -> None:
    width, height = 1510, 1260
    left, top = 110, 165
    panel_width, panel_height = 590, 280
    column_gap, row_gap = 95, 95
    parameters = [row["parameters"] for row in rows]
    log_min, log_max = math.log10(min(parameters)) - 0.05, math.log10(max(parameters)) + 0.05
    tick_candidates = (1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8)
    ticks = [value for value in tick_candidates if log_min <= math.log10(value) <= log_max]
    y_max_by_split = {
        split: accuracy_ceiling(
            100 * row["strict_exact_accuracy"] for row in rows if row["split"] == split
        )
        for split in SPLITS
    }
    svg = svg_start(
        width,
        height,
        "ID-selected DLMS scaling frontiers",
        "Strict exact accuracy versus persistent model-state elements. Learning rate and PAD weight are selected on ID/test only for every endpoint, method, sampler, and architecture.",
    )
    svg.extend(
        [
            text(55, 43, "How do endpoint and Loopholing scale with model state?", font_size=25, font_weight=700),
            text(55, 72, "LR and PAD weight selected on ID only; train and OOD reuse the exact same selected run", font_size=14, fill="#555"),
            text(55, 98, "15 architectures × four method/endpoint series · one seed; no uncertainty estimate", font_size=12, fill="#666"),
        ]
    )
    for index, series_key in enumerate(SERIES_COLORS):
        endpoint, implementation = series_key
        x = 690 + (index % 2) * 340
        y = 117 + (index // 2) * 24
        svg.append(line(x, y - 4, x + 20, y - 4, stroke=SERIES_COLORS[series_key], stroke_width=2))
        svg.append(circle(x + 10, y - 4, 3, fill=SERIES_COLORS[series_key]))
        svg.append(text(x + 28, y, f"{ENDPOINT_LABELS[endpoint]} · {IMPLEMENTATION_LABELS[implementation]}", font_size=10))
    for row_index, split in enumerate(SPLITS):
        for column_index, sampler in enumerate(SAMPLERS):
            panel_x = left + column_index * (panel_width + column_gap)
            panel_y = top + row_index * (panel_height + row_gap)
            y_max = y_max_by_split[split]

            def px(value: float) -> float:
                return panel_x + panel_width * ((math.log10(value) - log_min) / (log_max - log_min))

            def py(value: float) -> float:
                return panel_y + panel_height * (1 - value / y_max)

            svg.append(text(panel_x, panel_y - 17, f"{SPLIT_LABELS[split]} · {sampler}", font_size=15, font_weight=700))
            for tick_index in range(5):
                value = y_max * tick_index / 4
                y = py(value)
                svg.append(line(panel_x, y, panel_x + panel_width, y, class_="grid"))
                svg.append(text(panel_x - 10, y + 4, f"{value:.1f}%", font_size=9, text_anchor="end", fill="#555"))
            for tick in ticks:
                x = px(tick)
                svg.append(line(x, panel_y, x, panel_y + panel_height, class_="grid"))
                svg.append(text(x, panel_y + panel_height + 19, parameter_label(tick), font_size=9, text_anchor="middle", fill="#555"))
            svg.append(line(panel_x, panel_y, panel_x, panel_y + panel_height, class_="axis"))
            svg.append(line(panel_x, panel_y + panel_height, panel_x + panel_width, panel_y + panel_height, class_="axis"))
            for series_key, color in SERIES_COLORS.items():
                endpoint, implementation = series_key
                series = sorted(
                    [
                        row for row in rows
                        if row["endpoint"] == endpoint
                        and row["implementation"] == implementation
                        and row["sampler"] == sampler
                        and row["split"] == split
                    ],
                    key=lambda row: row["parameters"],
                )
                for first, second in zip(series, series[1:]):
                    svg.append(line(px(first["parameters"]), py(100 * first["strict_exact_accuracy"]), px(second["parameters"]), py(100 * second["strict_exact_accuracy"]), stroke=color, stroke_width=1.6, stroke_opacity=0.72))
                for item in series:
                    svg.append(circle(px(item["parameters"]), py(100 * item["strict_exact_accuracy"]), 3.6, fill=color, stroke="#FFFFFF", stroke_width=0.8))
    svg.append(text(width / 2, height - 25, "Persistent model-state elements (log scale)", font_size=13, font_weight=700, text_anchor="middle"))
    svg.append(text(22, height / 2, "Strict exact accuracy", font_size=13, font_weight=700, transform=f"rotate(-90 22 {height / 2:.0f})"))
    svg.append(text(55, height - 7, "Exact selections and scores: id-selected-scaling-frontier.tsv", font_size=10, fill="#777"))
    write_svg(output, svg)


def select_best_runs(accuracy_rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    selected = {}
    for endpoint in ENDPOINTS:
        for implementation in IMPLEMENTATIONS:
            candidates = [
                row for row in accuracy_rows
                if row["endpoint"] == endpoint
                and row["implementation"] == implementation
                and row["sampler"] == "ancestral"
                and row["split"] == "test"
            ]
            selected[(endpoint, implementation)] = max(
                candidates,
                key=lambda row: (
                    row["strict_exact_accuracy"],
                    -row["learning_rate"],
                    -row["parameters"],
                ),
            )
    return selected


def plot_selected_dynamics(
    trace_rows: list[dict[str, Any]],
    selected: dict[tuple[str, str], dict[str, Any]],
    output: Path,
    *,
    metric: str,
    title_value: str,
    factor: float,
    shared_y: bool,
) -> list[dict[str, Any]]:
    selected_ids = {item["run_id"] for item in selected.values()}
    rows = [row for row in trace_rows if row["run_id"] in selected_ids]
    width, height = 1460, 850
    left, top = 115, 170
    panel_width, panel_height = 560, 245
    column_gap, row_gap = 120, 105
    all_values = [factor * float(row[metric]) for row in rows if row.get(metric) is not None]
    shared_max = max(all_values or [1.0]) * 1.04
    svg = svg_start(width, height, title_value, "Raw unsmoothed training dynamics for the globally ID-best ancestral run of each endpoint and method.")
    svg.extend(
        [
            text(55, 43, title_value, font_size=25, font_weight=700),
            text(55, 72, "Globally ID-best ancestral configuration per endpoint/method · raw, unsmoothed traces", font_size=14, fill="#555"),
            text(55, 98, "Selection uses ID/test only; one seed. Loss panels use local scales because objectives differ by endpoint/PAD weighting.", font_size=11, fill="#666"),
        ]
    )
    for panel_index, series_key in enumerate(SERIES_COLORS):
        panel_row, panel_column = divmod(panel_index, 2)
        panel_x = left + panel_column * (panel_width + column_gap)
        panel_y = top + panel_row * (panel_height + row_gap)
        endpoint, implementation = series_key
        item = selected[series_key]
        series = sorted(
            [row for row in rows if row["run_id"] == item["run_id"] and row.get(metric) is not None],
            key=lambda row: float(row["elapsed_seconds"]),
        )
        values = [factor * float(row[metric]) for row in series]
        y_max = shared_max if shared_y else max(values or [1.0]) * 1.04

        def px(value: float) -> float:
            return panel_x + panel_width * min(max(value / 60.0, 0.0), 1.0)

        def py(value: float) -> float:
            return panel_y + panel_height * (1 - value / y_max)

        svg.append(text(panel_x, panel_y - 35, f"{ENDPOINT_LABELS[endpoint]} · {IMPLEMENTATION_LABELS[implementation]}", font_size=14, font_weight=700))
        svg.append(text(panel_x, panel_y - 17, f"d{item['depth']}×w{item['width']} · lr {item['learning_rate']:.0e} · pad {item['pad_loss_weight']:g}", font_size=10, fill="#555"))
        for tick_index in range(5):
            value = y_max * tick_index / 4
            y = py(value)
            svg.append(line(panel_x, y, panel_x + panel_width, y, class_="grid"))
            suffix = "%" if factor == 100 else ""
            svg.append(text(panel_x - 8, y + 4, f"{value:.1f}{suffix}", font_size=9, text_anchor="end", fill="#555"))
        for second in (0, 15, 30, 45, 60):
            x = px(second)
            svg.append(line(x, panel_y, x, panel_y + panel_height, class_="grid"))
            svg.append(text(x, panel_y + panel_height + 18, str(second), font_size=9, text_anchor="middle", fill="#555"))
        svg.append(line(panel_x, panel_y, panel_x, panel_y + panel_height, class_="axis"))
        svg.append(line(panel_x, panel_y + panel_height, panel_x + panel_width, panel_y + panel_height, class_="axis"))
        color = SERIES_COLORS[series_key]
        for first, second in zip(series, series[1:]):
            svg.append(line(px(float(first["elapsed_seconds"])), py(factor * float(first[metric])), px(float(second["elapsed_seconds"])), py(factor * float(second[metric])), stroke=color, stroke_width=1.8, stroke_opacity=0.85))
        if series:
            svg.append(circle(px(float(series[-1]["elapsed_seconds"])), py(factor * float(series[-1][metric])), 4, fill=color, stroke="#FFFFFF", stroke_width=0.8))
    svg.append(text(width / 2, height - 20, "Training wall time (seconds)", font_size=13, font_weight=700, text_anchor="middle"))
    write_svg(output, svg)
    return rows


def compute_summary(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        groups[(row["endpoint"], row["implementation"], row["depth"], row["width"])].append(row)
    rows = []
    for key, group in sorted(groups.items()):
        endpoint, implementation, depth, width = key
        throughput = [row["training_examples_processed"] / row["training_seconds"] for row in group]
        steps = [row["completed_training_steps"] for row in group]
        rows.append(
            {
                "endpoint": endpoint,
                "implementation": implementation,
                "depth": depth,
                "width": width,
                "cells": len(group),
                "parameters_median": statistics.median(row["parameters"] for row in group),
                "steps_median": statistics.median(steps),
                "steps_min": min(steps),
                "steps_max": max(steps),
                "examples_per_second_median": statistics.median(throughput),
                "examples_per_second_min": min(throughput),
                "examples_per_second_max": max(throughput),
            }
        )
    return rows


def plot_compute(rows: list[dict[str, Any]], output: Path) -> None:
    width, height = 1510, 650
    left, top = 110, 165
    panel_width, panel_height = 590, 330
    column_gap = 95
    parameters = [row["parameters_median"] for row in rows]
    log_min, log_max = math.log10(min(parameters)) - 0.05, math.log10(max(parameters)) + 0.05
    ticks = [value for value in (1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8) if log_min <= math.log10(value) <= log_max]
    metrics = (
        ("steps_median", "steps_min", "steps_max", "Optimizer steps completed in 60 s"),
        ("examples_per_second_median", "examples_per_second_min", "examples_per_second_max", "Training examples per second"),
    )
    svg = svg_start(width, height, "DLMS fixed-wall-time compute scaling", "Median training progress and throughput across the eight learning rates and four PAD weights for every architecture.")
    svg.extend(
        [
            text(55, 43, "How does usable training compute scale with model state?", font_size=25, font_weight=700),
            text(55, 72, "Points are architecture medians across 32 LR×PAD cells; whiskers are the full cell range", font_size=14, fill="#555"),
            text(55, 98, "Ranges show hyperparameter/runtime sensitivity, not statistical uncertainty", font_size=12, fill="#666"),
        ]
    )
    for index, series_key in enumerate(SERIES_COLORS):
        endpoint, implementation = series_key
        x = 770 + (index % 2) * 330
        y = 116 + (index // 2) * 22
        svg.append(circle(x, y - 4, 4, fill=SERIES_COLORS[series_key]))
        svg.append(text(x + 10, y, f"{ENDPOINT_LABELS[endpoint]} · {IMPLEMENTATION_LABELS[implementation]}", font_size=10))
    for panel_index, (median_key, min_key, max_key, label) in enumerate(metrics):
        panel_x = left + panel_index * (panel_width + column_gap)
        panel_y = top
        y_max = max(row[max_key] for row in rows) * 1.05

        def px(value: float) -> float:
            return panel_x + panel_width * ((math.log10(value) - log_min) / (log_max - log_min))

        def py(value: float) -> float:
            return panel_y + panel_height * (1 - value / y_max)

        svg.append(text(panel_x, panel_y - 17, label, font_size=15, font_weight=700))
        for tick_index in range(5):
            value = y_max * tick_index / 4
            y = py(value)
            svg.append(line(panel_x, y, panel_x + panel_width, y, class_="grid"))
            svg.append(text(panel_x - 8, y + 4, f"{value:.0f}", font_size=9, text_anchor="end", fill="#555"))
        for tick in ticks:
            x = px(tick)
            svg.append(line(x, panel_y, x, panel_y + panel_height, class_="grid"))
            svg.append(text(x, panel_y + panel_height + 18, parameter_label(tick), font_size=9, text_anchor="middle", fill="#555"))
        svg.append(line(panel_x, panel_y, panel_x, panel_y + panel_height, class_="axis"))
        svg.append(line(panel_x, panel_y + panel_height, panel_x + panel_width, panel_y + panel_height, class_="axis"))
        for series_key, color in SERIES_COLORS.items():
            endpoint, implementation = series_key
            series = sorted([row for row in rows if row["endpoint"] == endpoint and row["implementation"] == implementation], key=lambda row: row["parameters_median"])
            for first, second in zip(series, series[1:]):
                svg.append(line(px(first["parameters_median"]), py(first[median_key]), px(second["parameters_median"]), py(second[median_key]), stroke=color, stroke_width=1.5, stroke_opacity=0.7))
            for item in series:
                x = px(item["parameters_median"])
                svg.append(line(x, py(item[min_key]), x, py(item[max_key]), stroke=color, stroke_width=1.1))
                svg.append(circle(x, py(item[median_key]), 3.8, fill=color, stroke="#FFFFFF", stroke_width=0.7))
    svg.append(text(width / 2, height - 30, "Persistent model-state elements (log scale)", font_size=13, font_weight=700, text_anchor="middle"))
    write_svg(output, svg)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sources = [
        ("base_p0", args.base_p0_run_dir),
        ("base_p1", args.base_p1_run_dir),
        ("expansion", args.expansion_run_dir),
    ]
    run_rows, accuracy_rows, trace_rows, duplicates = load_results(sources)
    failed_rows = load_failed_cells(args.expansion_run_dir)
    coverage = coverage_rows(run_rows, failed_rows)
    divergences = [row for row in coverage if row["status"] == "diverged"]
    unexpected = [
        row for row in coverage if row["status"] not in {"completed", "diverged"}
    ]

    run_fields = [
        "source", "source_run_dir", "run_id", "endpoint", "implementation",
        "learning_rate", "width", "depth", "heads", "pad_loss_weight",
        "parameters", "seed", "status", "completed_training_steps",
        "training_examples_processed", "training_seconds", "final_train_loss",
    ]
    accuracy_fields = [
        "source", "source_run_dir", "run_id", "endpoint", "implementation",
        "learning_rate", "width", "depth", "heads", "pad_loss_weight",
        "parameters", "seed", "sampler", "split", "correct", "total",
        "strict_exact_accuracy", "denoiser_calls", "seconds",
    ]
    trace_fields = sorted({key for row in trace_rows for key in row})
    coverage_fields = [
        "endpoint", "implementation", "learning_rate", "depth", "width",
        "pad_loss_weight", "status", "run_id", "source", "parameters",
        "failure_reason", "divergence_step",
    ]
    write_tsv(args.output_dir / "merged-run-summary.tsv", run_rows, run_fields)
    write_tsv(args.output_dir / "merged-accuracy-summary.tsv", accuracy_rows, accuracy_fields)
    write_tsv(args.output_dir / "merged-training-trace.tsv", trace_rows, trace_fields)
    write_tsv(args.output_dir / "grid-coverage.tsv", coverage, coverage_fields)
    write_tsv(
        args.output_dir / "divergence-cells.tsv",
        failed_rows,
        [
            "run_id", "endpoint", "implementation", "learning_rate", "depth",
            "width", "pad_loss_weight", "status", "failure_reason",
            "divergence_step",
        ],
    )
    write_tsv(args.output_dir / "duplicate-cells.tsv", duplicates, ["key", "first_run_id", "duplicate_run_id"])

    figure_index = []
    figure_accuracy_fields = accuracy_fields
    for endpoint in ENDPOINTS:
        for sampler in SAMPLERS:
            for split in SPLITS:
                rows = filtered_accuracy(accuracy_rows, endpoint=endpoint, sampler=sampler, split=split)
                response_stem = f"lr-response-{endpoint}-{sampler}-{split}"
                write_tsv(args.output_dir / f"{response_stem}.tsv", rows, figure_accuracy_fields)
                plot_lr_response(rows, coverage, args.output_dir / f"{response_stem}.svg", endpoint=endpoint, sampler=sampler, split=split)
                figure_index.append({"figure": f"{response_stem}.svg", "kind": "lr_response", "endpoint": endpoint, "implementation": "both", "sampler": sampler, "split": split, "data": f"{response_stem}.tsv"})

                heatmap_stem = f"accuracy-heatmap-{endpoint}-{sampler}-{split}"
                write_tsv(args.output_dir / f"{heatmap_stem}.tsv", rows, figure_accuracy_fields)
                plot_accuracy_heatmap(rows, run_rows, coverage, args.output_dir / f"{heatmap_stem}.svg", endpoint=endpoint, sampler=sampler, split=split)
                figure_index.append({"figure": f"{heatmap_stem}.svg", "kind": "accuracy_heatmap", "endpoint": endpoint, "implementation": "both", "sampler": sampler, "split": split, "data": f"{heatmap_stem}.tsv"})

    method_pairs = paired_method_rows(accuracy_rows)
    method_fields = [
        "endpoint", "sampler", "split", "learning_rate", "depth", "width",
        "pad_loss_weight", "plain_run_id", "loopholing_run_id",
        "plain_accuracy", "loopholing_accuracy", "delta_pp",
    ]
    for endpoint in ENDPOINTS:
        for sampler in SAMPLERS:
            for split in SPLITS:
                rows = [row for row in method_pairs if row["endpoint"] == endpoint and row["sampler"] == sampler and row["split"] == split]
                stem = f"loopholing-minus-plain-{endpoint}-{sampler}-{split}"
                write_tsv(args.output_dir / f"{stem}.tsv", rows, method_fields)
                diverged_coordinates = {
                    (row["pad_loss_weight"], row["depth"], row["width"], row["learning_rate"])
                    for row in divergences if row["endpoint"] == endpoint
                }
                plot_delta_heatmap(rows, run_rows, args.output_dir / f"{stem}.svg", title_value=f"{ENDPOINT_LABELS[endpoint]}: Loopholing − plain — {SPLIT_LABELS[split]}", subtitle=f"{sampler} sampler · paired strict exact accuracy difference", diverged_coordinates=diverged_coordinates)
                figure_index.append({"figure": f"{stem}.svg", "kind": "method_delta", "endpoint": endpoint, "implementation": "paired", "sampler": sampler, "split": split, "data": f"{stem}.tsv"})

    endpoint_pairs = paired_endpoint_rows(accuracy_rows)
    endpoint_fields = [
        "implementation", "sampler", "split", "learning_rate", "depth", "width",
        "pad_loss_weight", "p0_run_id", "p1_run_id", "p0_accuracy",
        "p1_accuracy", "delta_pp",
    ]
    for implementation in IMPLEMENTATIONS:
        for sampler in SAMPLERS:
            for split in SPLITS:
                rows = [row for row in endpoint_pairs if row["implementation"] == implementation and row["sampler"] == sampler and row["split"] == split]
                stem = f"p1-minus-p0-{implementation.replace('_', '-')}-{sampler}-{split}"
                write_tsv(args.output_dir / f"{stem}.tsv", rows, endpoint_fields)
                diverged_coordinates = {
                    (row["pad_loss_weight"], row["depth"], row["width"], row["learning_rate"])
                    for row in divergences if row["implementation"] == implementation
                }
                plot_delta_heatmap(rows, run_rows, args.output_dir / f"{stem}.svg", title_value=f"{IMPLEMENTATION_LABELS[implementation]}: uniform p1 − masked p0 — {SPLIT_LABELS[split]}", subtitle=f"{sampler} sampler · paired strict exact accuracy difference", diverged_coordinates=diverged_coordinates)
                figure_index.append({"figure": f"{stem}.svg", "kind": "endpoint_delta", "endpoint": "paired", "implementation": implementation, "sampler": sampler, "split": split, "data": f"{stem}.tsv"})

    frontier = select_id_frontier(accuracy_rows)
    frontier_fields = [
        "endpoint", "implementation", "sampler", "split", "depth", "width",
        "parameters", "selected_run_id", "selected_learning_rate",
        "selected_pad_loss_weight", "selection_split", "correct", "total",
        "strict_exact_accuracy",
    ]
    write_tsv(args.output_dir / "id-selected-scaling-frontier.tsv", frontier, frontier_fields)
    plot_scaling_frontier(frontier, args.output_dir / "id-selected-scaling-frontier.svg")
    figure_index.append({"figure": "id-selected-scaling-frontier.svg", "kind": "scaling_frontier", "endpoint": "all", "implementation": "all", "sampler": "ancestral/adaptive", "split": "train/test/ood", "data": "id-selected-scaling-frontier.tsv"})

    selected = select_best_runs(accuracy_rows)
    selected_trace_rows = plot_selected_dynamics(trace_rows, selected, args.output_dir / "selected-loss-dynamics.svg", metric="loss", title_value="Loss dynamics of globally ID-best configurations", factor=1.0, shared_y=False)
    plot_selected_dynamics(trace_rows, selected, args.output_dir / "selected-token-accuracy-dynamics.svg", metric="supervised_token_accuracy", title_value="Supervised-token accuracy dynamics of globally ID-best configurations", factor=100.0, shared_y=True)
    write_tsv(args.output_dir / "selected-training-traces.tsv", selected_trace_rows, trace_fields)
    figure_index.extend([
        {"figure": "selected-loss-dynamics.svg", "kind": "training_dynamics", "endpoint": "all", "implementation": "all", "sampler": "ancestral selection", "split": "test selection", "data": "selected-training-traces.tsv"},
        {"figure": "selected-token-accuracy-dynamics.svg", "kind": "training_dynamics", "endpoint": "all", "implementation": "all", "sampler": "ancestral selection", "split": "test selection", "data": "selected-training-traces.tsv"},
    ])

    compute_rows = compute_summary(run_rows)
    compute_fields = [
        "endpoint", "implementation", "depth", "width", "cells",
        "parameters_median", "steps_median", "steps_min", "steps_max",
        "examples_per_second_median", "examples_per_second_min",
        "examples_per_second_max",
    ]
    write_tsv(args.output_dir / "compute-scaling-summary.tsv", compute_rows, compute_fields)
    plot_compute(compute_rows, args.output_dir / "compute-scaling.svg")
    figure_index.append({"figure": "compute-scaling.svg", "kind": "compute_scaling", "endpoint": "all", "implementation": "all", "sampler": "none", "split": "training", "data": "compute-scaling-summary.tsv"})

    figure_index_fields = ["figure", "kind", "endpoint", "implementation", "sampler", "split", "data"]
    write_tsv(args.output_dir / "figure-index.tsv", figure_index, figure_index_fields)
    summary = {
        "status": (
            "complete_with_divergences"
            if not unexpected and not duplicates
            else "partial"
        ),
        "expected_cells": 1920,
        "measured_cells": len(run_rows),
        "diverged_cells": len(divergences),
        "accounted_cells": len(run_rows) + len(divergences),
        "unexpected_missing_or_failed_cells": len(unexpected),
        "duplicate_cells": len(duplicates),
        "figures": len(figure_index),
        "one_seed": 74,
    }
    (args.output_dir / "analysis-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True), flush=True)
    if unexpected or duplicates:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
