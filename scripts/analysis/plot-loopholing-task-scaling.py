#!/usr/bin/env python3
"""Render parameter-scaling figures for the Loopholing p1 task transfer."""

from __future__ import annotations

import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
from typing import Any


TASKS = ("e2", "e3", "e4", "e5", "m1", "m2", "m3", "m4", "m5")
WIDTHS = (64, 128, 256, 512)
SAMPLERS = ("adaptive", "ancestral")
SPLITS = ("train", "test", "ood")
TASK_COLORS = {
    "e2": "#0072B2",
    "e3": "#56B4E9",
    "e4": "#009E73",
    "e5": "#E69F00",
    "m1": "#CC79A7",
    "m2": "#D55E00",
    "m3": "#7A5195",
    "m4": "#5F6B6D",
    "m5": "#8A9A5B",
}
SPLIT_LABELS = {"train": "Full train", "test": "ID / test", "ood": "OOD"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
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
        '<style>text{font-family:Inter,Arial,sans-serif;fill:#202124}.axis{stroke:#4B5563;stroke-width:1}.grid{stroke:#E5E7EB;stroke-width:1}</style>',
    ]


def write_svg(path: Path, elements: list[str]) -> None:
    elements.append("</svg>")
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")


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


def parameter_label(value: int) -> str:
    return f"{value / 1e3:.0f}K" if value < 1_000_000 else f"{value / 1e6:.2g}M"


def nice_ceiling(values: list[float], minimum: float = 1.0) -> float:
    maximum = max(values or [0.0])
    target = max(minimum, maximum * 1.08)
    candidates = (1, 2, 5, 10, 20, 25, 50, 75, 100)
    return next((value for value in candidates if value >= target), 100)


def load_results(run_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    runs: list[dict[str, Any]] = []
    accuracy: list[dict[str, Any]] = []
    for path in sorted((run_dir / "results").glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        config = result["config"]
        common = {
            "run_id": config["run_id"],
            "task": config["task"],
            "width": int(config["width"]),
            "parameters": int(config["parameters"]),
            "seed": int(config["seed"]),
        }
        runs.append(
            {
                **common,
                "final_train_loss": float(result["final_train_loss"]),
                "completed_training_steps": int(result["completed_training_steps"]),
                "training_seconds": float(result["training_seconds"]),
            }
        )
        for item in result["evaluations"]:
            accuracy.append(
                {
                    **common,
                    "sampler": item["sampler"],
                    "split": item["split"],
                    "accuracy_percent": 100 * float(item["strict_exact_accuracy"]),
                    "correct": int(item["correct"]),
                    "total": int(item["total"]),
                    "denoiser_calls": int(item["denoiser_calls"]),
                }
            )
    expected = len(TASKS) * len(WIDTHS)
    if len(runs) != expected:
        raise ValueError(f"expected {expected} results, found {len(runs)}")
    return runs, accuracy


def write_figure_data(path: Path, accuracy: list[dict[str, Any]]) -> None:
    fields = [
        "run_id",
        "task",
        "width",
        "parameters",
        "seed",
        "sampler",
        "split",
        "accuracy_percent",
        "correct",
        "total",
        "denoiser_calls",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(accuracy)


def accuracy_map(accuracy: list[dict[str, Any]]) -> dict[tuple[str, int, str, str], float]:
    return {
        (row["task"], row["width"], row["sampler"], row["split"]): row[
            "accuracy_percent"
        ]
        for row in accuracy
    }


def draw_accuracy_scaling(
    output: Path,
    accuracy: list[dict[str, Any]],
    parameters: dict[int, int],
) -> None:
    width_px, height_px = 1560, 660
    elements = svg_start(
        width_px,
        height_px,
        "More parameters do not unlock harder-task fit at the E1-selected LR",
        "Adaptive strict exact accuracy for E2 through M5 at four model sizes and seed 74.",
    )
    elements += [
        text(60, 42, "More parameters do not unlock harder-task fit at the E1-selected LR", font_size=24, font_weight=700),
        text(60, 68, "Adaptive sampler · depth 2 · LR 3e-3 · PAD weight 0 · seed 74 · one run per point", font_size=13, fill="#5F6368"),
    ]
    legend_x, legend_y = 60, 101
    for index, task in enumerate(TASKS):
        x = legend_x + (index % 5) * 112
        y = legend_y + (index // 5) * 25
        elements.append(line(x, y - 4, x + 22, y - 4, stroke=TASK_COLORS[task], stroke_width=3))
        elements.append(circle(x + 11, y - 4, 3.5, fill=TASK_COLORS[task]))
        elements.append(text(x + 29, y, task.upper(), font_size=12, font_weight=600))

    values = accuracy_map(accuracy)
    all_parameters = [parameters[item] for item in WIDTHS]
    log_min, log_max = math.log10(min(all_parameters)), math.log10(max(all_parameters))
    heldout = [
        row["accuracy_percent"]
        for row in accuracy
        if row["sampler"] == "adaptive" and row["split"] in {"test", "ood"}
    ]
    ceilings = {"train": 100.0, "test": nice_ceiling(heldout, 5), "ood": nice_ceiling(heldout, 5)}

    for panel_index, split in enumerate(SPLITS):
        panel_x = 70 + panel_index * 505
        panel_y = 157
        plot_x, plot_y, plot_w, plot_h = panel_x + 54, panel_y + 35, 410, 320
        ceiling = ceilings[split]
        elements.append(text(panel_x + 8, panel_y + 8, SPLIT_LABELS[split], font_size=17, font_weight=700))
        for tick_index in range(5):
            tick_value = ceiling * tick_index / 4
            y = plot_y + plot_h * (1 - tick_index / 4)
            elements.append(line(plot_x, y, plot_x + plot_w, y, class_="grid"))
            elements.append(text(plot_x - 10, y + 4, f"{tick_value:g}", text_anchor="end", font_size=11, fill="#5F6368"))
        elements.append(line(plot_x, plot_y, plot_x, plot_y + plot_h, class_="axis"))
        elements.append(line(plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h, class_="axis"))
        for model_width in WIDTHS:
            x = plot_x + plot_w * (
                (math.log10(parameters[model_width]) - log_min) / (log_max - log_min)
            )
            if model_width == 128:
                elements.append(line(x, plot_y, x, plot_y + plot_h, stroke="#9CA3AF", stroke_width=1.5, stroke_opacity=0.8))
                elements.append(text(x, plot_y - 8, "E1 selected", text_anchor="middle", font_size=10, fill="#6B7280"))
            elements.append(text(x, plot_y + plot_h + 22, str(model_width), text_anchor="middle", font_size=11, font_weight=600))
            elements.append(text(x, plot_y + plot_h + 38, parameter_label(parameters[model_width]), text_anchor="middle", font_size=10, fill="#6B7280"))
        elements.append(text(plot_x + plot_w / 2, plot_y + plot_h + 60, "Width / trainable parameters", text_anchor="middle", font_size=12))
        elements.append(text(plot_x - 42, plot_y + plot_h / 2, "Strict exact accuracy (%)", text_anchor="middle", font_size=12, transform=f"rotate(-90 {plot_x - 42} {plot_y + plot_h / 2})"))

        for task in TASKS:
            points = []
            for model_width in WIDTHS:
                x = plot_x + plot_w * (
                    (math.log10(parameters[model_width]) - log_min) / (log_max - log_min)
                )
                value = values[(task, model_width, "adaptive", split)]
                y = plot_y + plot_h * (1 - min(value, ceiling) / ceiling)
                points.append((x, y))
            for first, second in zip(points, points[1:]):
                elements.append(line(first[0], first[1], second[0], second[1], stroke=TASK_COLORS[task], stroke_width=2.2, stroke_opacity=0.92))
            for x, y in points:
                elements.append(circle(x, y, 4.0, fill=TASK_COLORS[task], stroke="#FFFFFF", stroke_width=1.2))
    elements.append(text(60, 640, "Only E2 at width 256 shows a material train-fit increase; it collapses again at width 512. All other tasks remain below 1% train accuracy.", font_size=11, fill="#4B5563"))
    write_svg(output, elements)


def draw_heatmaps(output: Path, accuracy: list[dict[str, Any]]) -> None:
    width_px, height_px = 1540, 930
    elements = svg_start(
        width_px,
        height_px,
        "Capacity fails to restore strict train fit on harder tasks",
        "Strict exact accuracy for adaptive and ancestral samplers over train, ID, and OOD splits.",
    )
    elements += [
        text(55, 42, "Capacity fails to restore strict train fit on harder tasks", font_size=24, font_weight=700),
        text(55, 68, "Cell values are strict exact accuracy (%) · seed 74 · one shared scale per split across both samplers", font_size=13, fill="#5F6368"),
    ]
    values = accuracy_map(accuracy)
    ceilings = {
        "train": 100.0,
        "test": nice_ceiling([row["accuracy_percent"] for row in accuracy if row["split"] == "test"], 5),
        "ood": nice_ceiling([row["accuracy_percent"] for row in accuracy if row["split"] == "ood"], 5),
    }
    cell_w, cell_h = 78, 35
    for sampler_index, sampler in enumerate(SAMPLERS):
        row_y = 120 + sampler_index * 395
        elements.append(text(55, row_y - 18, sampler.capitalize(), font_size=18, font_weight=700))
        for split_index, split in enumerate(SPLITS):
            panel_x = 80 + split_index * 490
            panel_y = row_y
            ceiling = ceilings[split]
            elements.append(text(panel_x + 195, panel_y, f"{SPLIT_LABELS[split]} · scale 0–{ceiling:g}%", text_anchor="middle", font_size=14, font_weight=700))
            for width_index, model_width in enumerate(WIDTHS):
                x = panel_x + 65 + width_index * cell_w
                elements.append(text(x + cell_w / 2, panel_y + 27, f"w{model_width}", text_anchor="middle", font_size=11, font_weight=600))
            for task_index, task in enumerate(TASKS):
                y = panel_y + 39 + task_index * cell_h
                elements.append(text(panel_x + 55, y + 23, task.upper(), text_anchor="end", font_size=11, font_weight=600, fill=TASK_COLORS[task]))
                for width_index, model_width in enumerate(WIDTHS):
                    x = panel_x + 65 + width_index * cell_w
                    value = values[(task, model_width, sampler, split)]
                    fill = lerp_color("#F4F7FB", "#174A7E", value / ceiling if ceiling else 0)
                    elements.append(rect(x, y, cell_w - 3, cell_h - 3, fill=fill, stroke="#FFFFFF", stroke_width=1))
                    label_color = "#FFFFFF" if luminance(fill) < 0.43 else "#202124"
                    elements.append(text(x + (cell_w - 3) / 2, y + 21, f"{value:.2f}", text_anchor="middle", font_size=10, font_weight=600, fill=label_color))
    elements.append(text(55, 905, "Train uses a fixed 0–100% scale. ID and OOD share one scale per split across both samplers; compare color only within the labelled scale.", font_size=11, fill="#6B7280"))
    write_svg(output, elements)


def draw_optimization(output: Path, runs: list[dict[str, Any]], parameters: dict[int, int]) -> None:
    width_px, height_px = 1160, 590
    elements = svg_start(
        width_px,
        height_px,
        "Larger models receive comparable updates without consistent objective gains",
        "Final training objective and completed optimizer steps against parameter count.",
    )
    elements += [
        text(55, 42, "Larger models receive comparable updates without consistent objective gains", font_size=24, font_weight=700),
        text(55, 68, "Same LR, batch, seed, and official wall-clock budget at every width", font_size=13, fill="#5F6368"),
    ]
    run_map = {(row["task"], row["width"]): row for row in runs}
    log_parameters = [math.log10(parameters[item]) for item in WIDTHS]
    x_min, x_max = min(log_parameters), max(log_parameters)
    metrics = (
        ("final_train_loss", "Final training objective", True),
        ("completed_training_steps", "Optimizer steps completed", False),
    )
    for panel_index, (metric, title_value, log_y) in enumerate(metrics):
        panel_x = 55 + panel_index * 555
        plot_x, plot_y, plot_w, plot_h = panel_x + 55, 130, 440, 330
        raw_values = [float(row[metric]) for row in runs]
        transformed = [math.log10(max(value, 1e-8)) for value in raw_values] if log_y else raw_values
        y_min, y_max = min(transformed), max(transformed)
        if y_max == y_min:
            y_max = y_min + 1
        padding = 0.08 * (y_max - y_min)
        y_min -= padding
        y_max += padding
        elements.append(text(panel_x + 5, 108, title_value, font_size=17, font_weight=700))
        for tick_index in range(5):
            transformed_tick = y_min + (y_max - y_min) * tick_index / 4
            y = plot_y + plot_h * (1 - tick_index / 4)
            tick_value = 10**transformed_tick if log_y else transformed_tick
            tick_label = f"{tick_value:.2g}" if log_y else f"{tick_value:.0f}"
            elements.append(line(plot_x, y, plot_x + plot_w, y, class_="grid"))
            elements.append(text(plot_x - 10, y + 4, tick_label, text_anchor="end", font_size=10, fill="#5F6368"))
        elements.append(line(plot_x, plot_y, plot_x, plot_y + plot_h, class_="axis"))
        elements.append(line(plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h, class_="axis"))
        for model_width in WIDTHS:
            x = plot_x + plot_w * ((math.log10(parameters[model_width]) - x_min) / (x_max - x_min))
            elements.append(text(x, plot_y + plot_h + 23, str(model_width), text_anchor="middle", font_size=11, font_weight=600))
            elements.append(text(x, plot_y + plot_h + 39, parameter_label(parameters[model_width]), text_anchor="middle", font_size=10, fill="#6B7280"))
        for task in TASKS:
            points = []
            for model_width in WIDTHS:
                x = plot_x + plot_w * ((math.log10(parameters[model_width]) - x_min) / (x_max - x_min))
                value = float(run_map[(task, model_width)][metric])
                mapped = math.log10(max(value, 1e-8)) if log_y else value
                y = plot_y + plot_h * (1 - (mapped - y_min) / (y_max - y_min))
                points.append((x, y))
            for first, second in zip(points, points[1:]):
                elements.append(line(first[0], first[1], second[0], second[1], stroke=TASK_COLORS[task], stroke_width=2))
            for x, y in points:
                elements.append(circle(x, y, 3.8, fill=TASK_COLORS[task], stroke="#FFFFFF", stroke_width=1))
        elements.append(text(plot_x + plot_w / 2, plot_y + plot_h + 62, "Width / trainable parameters", text_anchor="middle", font_size=12))
    legend_y = 535
    for index, task in enumerate(TASKS):
        x = 120 + index * 108
        elements.append(line(x, legend_y, x + 20, legend_y, stroke=TASK_COLORS[task], stroke_width=3))
        elements.append(circle(x + 10, legend_y, 3.2, fill=TASK_COLORS[task]))
        elements.append(text(x + 27, legend_y + 4, task.upper(), font_size=11, font_weight=600))
    write_svg(output, elements)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs, accuracy = load_results(args.run_dir)
    parameters = {
        model_width: next(
            row["parameters"] for row in runs if row["width"] == model_width
        )
        for model_width in WIDTHS
    }
    write_figure_data(args.output_dir / "figure-data.tsv", accuracy)
    draw_accuracy_scaling(
        args.output_dir / "accuracy-vs-parameters-adaptive.svg", accuracy, parameters
    )
    draw_heatmaps(args.output_dir / "task-size-accuracy-heatmaps.svg", accuracy)
    draw_optimization(
        args.output_dir / "optimization-vs-parameters.svg", runs, parameters
    )
    manifest = {
        "status": "complete",
        "seed_count": 1,
        "selection": "E1-selected configuration; no harder-task retuning",
        "conclusion": "Increasing width from 64 to 512 does not systematically improve strict train, ID, or OOD accuracy at fixed LR and time.",
        "figures": [
            "accuracy-vs-parameters-adaptive.svg",
            "task-size-accuracy-heatmaps.svg",
            "optimization-vs-parameters.svg",
        ],
        "figure_data": "figure-data.tsv",
    }
    (args.output_dir / "figure-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
