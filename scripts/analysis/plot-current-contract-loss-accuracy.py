#!/usr/bin/env python3
"""Render loss/accuracy scaling scatters and LR-by-architecture heatmaps."""

from __future__ import annotations

import argparse
import csv
from html import escape
import math
from pathlib import Path
from typing import Any, Callable


TASKS = ("e1", "e3")
ENDPOINTS = ("masked-p0", "uniform-p1")
LR_COLORS = {
    0: "#4477AA",
    1: "#EE7733",
    2: "#228833",
    3: "#AA3377",
    4: "#996633",
}
LR_LABELS = {
    0: "5.99e-5",
    1: "1.67e-4",
    2: "4.64e-4",
    3: "1.29e-3",
    4: "3.59e-3",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-tsv", required=True, type=Path)
    parser.add_argument("--aggregate-tsv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _attrs(values: dict[str, Any]) -> str:
    return " ".join(
        f'{(key[:-1] if key.endswith("_") else key).replace("_", "-")}="{escape(str(value))}"'
        for key, value in values.items()
    )


def _text(x: float, y: float, value: str, **attrs: Any) -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" {_attrs(attrs)}>'
        f"{escape(value)}</text>"
    )


def _line(x1: float, y1: float, x2: float, y2: float, **attrs: Any) -> str:
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" '
        f'x2="{x2:.2f}" y2="{y2:.2f}" {_attrs(attrs)}/>'
    )


def _rect(x: float, y: float, width: float, height: float, **attrs: Any) -> str:
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" '
        f'height="{height:.2f}" {_attrs(attrs)}/>'
    )


def _lerp_color(low: str, high: str, fraction: float) -> str:
    fraction = min(max(fraction, 0.0), 1.0)
    low_rgb = tuple(int(low[index : index + 2], 16) for index in (1, 3, 5))
    high_rgb = tuple(int(high[index : index + 2], 16) for index in (1, 3, 5))
    channels = tuple(
        round(start + fraction * (end - start))
        for start, end in zip(low_rgb, high_rgb, strict=True)
    )
    return "#" + "".join(f"{channel:02X}" for channel in channels)


def _luminance(color: str) -> float:
    channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _parameter_label(value: float) -> str:
    return f"{value / 1e6:.2f}M" if value < 100e6 else f"{value / 1e6:.0f}M"


def _scatter(
    *,
    runs: list[dict[str, str]],
    aggregate: list[dict[str, str]],
    output: Path,
    metric: str,
    title: str,
    subtitle: str,
    y_label: str,
    higher_is_better: bool,
    percent: bool,
) -> None:
    width, height = 1440, 970
    left, top = 105, 165
    panel_width, panel_height = 565, 300
    column_gap, row_gap = 105, 105
    x_values = [float(row["model_state_elements_mean"]) for row in aggregate]
    log_min = math.log10(min(x_values)) - 0.08
    log_max = math.log10(max(x_values)) + 0.08
    factor = 100.0 if percent else 1.0
    task_y_max: dict[str, float] = {}
    for task in TASKS:
        aggregate_values = [
            factor
            * (
                float(row[f"{metric}_mean"])
                + float(row[f"{metric}_seed_sem"] or 0)
            )
            for row in aggregate
            if row["task"] == task
        ]
        raw_values = [
            factor * float(row[metric])
            for row in runs
            if row["task"] == task
        ]
        task_y_max[task] = max((*aggregate_values, *raw_values)) * 1.10

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<style>text{font-family:Inter,Arial,sans-serif;fill:#222}.axis{stroke:#444;stroke-width:1}.grid{stroke:#DDD;stroke-width:1}.raw{fill-opacity:.20}.mean{stroke:#FFF;stroke-width:1.1}</style>',
        _text(55, 43, title, font_size=25, font_weight=700),
        _text(55, 72, subtitle, font_size=14, fill="#555"),
        _text(
            55,
            95,
            "Faint dots: individual seeds; large dots and whiskers: three-seed mean ± SEM; no smoothing or architecture-connecting lines",
            font_size=12,
            fill="#666",
        ),
    ]
    for lr_index in range(5):
        legend_x = 770 + lr_index * 115
        svg.append(
            f'<circle cx="{legend_x}" cy="118" r="5" fill="{LR_COLORS[lr_index]}"/>'
        )
        svg.append(_text(legend_x + 9, 123, LR_LABELS[lr_index], font_size=12))

    x_ticks = (1e6, 3e6, 1e7, 3e7, 1e8, 3e8)
    for row_index, endpoint in enumerate(ENDPOINTS):
        for column_index, task in enumerate(TASKS):
            panel_x = left + column_index * (panel_width + column_gap)
            panel_y = top + row_index * (panel_height + row_gap)
            y_max = task_y_max[task]

            def x_position(value: float) -> float:
                return panel_x + panel_width * (
                    (math.log10(value) - log_min) / (log_max - log_min)
                )

            def y_position(value: float) -> float:
                return panel_y + panel_height * (1 - value / y_max)

            svg.append(
                _text(
                    panel_x,
                    panel_y - 17,
                    f"{task.upper()} · {endpoint}",
                    font_size=16,
                    font_weight=700,
                )
            )
            for tick_index in range(5):
                value = y_max * tick_index / 4
                y = y_position(value)
                svg.append(
                    _line(panel_x, y, panel_x + panel_width, y, class_="grid")
                )
                tick_label = f"{value:.2f}%" if percent else f"{value:.3f}"
                svg.append(
                    _text(
                        panel_x - 10,
                        y + 4,
                        tick_label,
                        font_size=11,
                        text_anchor="end",
                    )
                )
            for tick in x_ticks:
                if not 10**log_min <= tick <= 10**log_max:
                    continue
                x = x_position(tick)
                svg.append(
                    _line(x, panel_y, x, panel_y + panel_height, class_="grid")
                )
                svg.append(
                    _text(
                        x,
                        panel_y + panel_height + 21,
                        f"{tick / 1e6:g}M",
                        font_size=11,
                        text_anchor="middle",
                    )
                )
            svg.append(
                _line(
                    panel_x,
                    panel_y + panel_height,
                    panel_x + panel_width,
                    panel_y + panel_height,
                    class_="axis",
                )
            )
            svg.append(
                _line(panel_x, panel_y, panel_x, panel_y + panel_height, class_="axis")
            )

            panel_runs = [
                row
                for row in runs
                if row["task"] == task and row["endpoint"] == endpoint
            ]
            for row in panel_runs:
                lr_index = int(row["learning_rate_index"])
                seed_offset = {17: -0.0025, 31: 0.0, 53: 0.0025}[
                    int(row["seed"])
                ]
                parameter_value = float(row["model_state_elements"])
                x = x_position(parameter_value * (10**seed_offset))
                y = y_position(factor * float(row[metric]))
                svg.append(
                    f'<circle class="raw" cx="{x:.2f}" cy="{y:.2f}" r="2.2" fill="{LR_COLORS[lr_index]}"/>'
                )

            panel_aggregate = [
                row
                for row in aggregate
                if row["task"] == task and row["endpoint"] == endpoint
            ]
            for row in panel_aggregate:
                lr_index = int(row["learning_rate_index"])
                mean = factor * float(row[f"{metric}_mean"])
                sem = factor * float(row[f"{metric}_seed_sem"] or 0)
                x = x_position(float(row["model_state_elements_mean"]))
                y = y_position(mean)
                y_low = y_position(max(mean - sem, 0))
                y_high = y_position(min(mean + sem, y_max))
                svg.append(
                    _line(
                        x,
                        y_low,
                        x,
                        y_high,
                        stroke=LR_COLORS[lr_index],
                        stroke_width=1.2,
                    )
                )
                svg.append(
                    f'<circle class="mean" cx="{x:.2f}" cy="{y:.2f}" r="4.0" fill="{LR_COLORS[lr_index]}"/>'
                )

            chooser: Callable[[dict[str, str]], float] = lambda row: float(
                row[f"{metric}_mean"]
            )
            best = (max if higher_is_better else min)(panel_aggregate, key=chooser)
            best_value = factor * float(best[f"{metric}_mean"])
            best_x = x_position(float(best["model_state_elements_mean"]))
            best_y = y_position(best_value)
            value_label = f"{best_value:.3f}%" if percent else f"{best_value:.4f}"
            label = (
                f"best {int(best['depth'])}×{int(best['width'])}, "
                f"lr {LR_LABELS[int(best['learning_rate_index'])]}: {value_label}"
            )
            svg.append(
                _text(
                    min(best_x + 8, panel_x + panel_width - 230),
                    max(panel_y + 15, best_y - 10),
                    label,
                    font_size=11,
                    font_weight=700,
                )
            )

    svg.append(
        _text(585, 928, "Model state elements (log scale)", font_size=13, font_weight=700)
    )
    svg.append(
        _text(
            18,
            520,
            y_label,
            font_size=13,
            font_weight=700,
            transform="rotate(-90 18 520)",
        )
    )
    svg.append(
        _text(
            55,
            957,
            "Source: current-contract-scaling-grid-20260806-050626-eval/results/scaling/{runs,aggregate}.tsv",
            font_size=10,
            fill="#777",
        )
    )
    svg.append("</svg>")
    output.write_text("\n".join(svg) + "\n", encoding="utf-8")


def _architecture_order(aggregate: list[dict[str, str]]) -> list[tuple[int, int, float]]:
    architectures = {
        (
            int(row["depth"]),
            int(row["width"]),
            float(row["model_state_elements_mean"]),
        )
        for row in aggregate
    }
    return sorted(architectures, key=lambda value: (value[2], value[0], value[1]))


def _heatmap(
    *,
    aggregate: list[dict[str, str]],
    output: Path,
    metric: str,
    title: str,
    subtitle: str,
    higher_is_better: bool,
    percent: bool,
) -> None:
    architectures = _architecture_order(aggregate)
    width, height = 1500, 1220
    left, top = 55, 165
    panel_width, panel_height = 660, 455
    column_gap, row_gap = 75, 105
    label_width, cell_width, cell_height = 180, 90, 23
    low_color, high_color = "#F4F1EA", "#256A5D"
    factor = 100.0 if percent else 1.0

    task_ranges: dict[str, tuple[float, float]] = {}
    for task in TASKS:
        values = [
            factor * float(row[f"{metric}_mean"])
            for row in aggregate
            if row["task"] == task
        ]
        task_ranges[task] = (min(values), max(values))

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<style>text{font-family:Inter,Arial,sans-serif;fill:#222}.cell{stroke:#FFF;stroke-width:.8}.best{fill:none;stroke:#111;stroke-width:2.2}</style>',
        _text(55, 43, title, font_size=25, font_weight=700),
        _text(55, 72, subtitle, font_size=14, fill="#555"),
        _text(
            55,
            96,
            "Rows are ordered by parameter count; every tile is a three-seed mean (n=3) and prints its exact value",
            font_size=12,
            fill="#666",
        ),
        _text(
            55,
            117,
            "Color domains are shared between p0/p1 within each task, but differ between E1 and E3",
            font_size=12,
            fill="#666",
        ),
    ]

    for row_index, endpoint in enumerate(ENDPOINTS):
        for column_index, task in enumerate(TASKS):
            panel_x = left + column_index * (panel_width + column_gap)
            panel_y = top + row_index * (panel_height + row_gap)
            values = {
                (
                    int(row["depth"]),
                    int(row["width"]),
                    int(row["learning_rate_index"]),
                ): factor * float(row[f"{metric}_mean"])
                for row in aggregate
                if row["task"] == task and row["endpoint"] == endpoint
            }
            minimum, maximum = task_ranges[task]
            span = maximum - minimum or 1.0
            chooser = max if higher_is_better else min
            best_key, best_value = chooser(
                values.items(), key=lambda item: item[1]
            )
            svg.append(
                _text(
                    panel_x,
                    panel_y - 19,
                    f"{task.upper()} · {endpoint}",
                    font_size=16,
                    font_weight=700,
                )
            )
            direction = "higher is better" if higher_is_better else "lower is better"
            range_format = (
                f"{minimum:.2f}%–{maximum:.2f}%"
                if percent
                else f"{minimum:.3f}–{maximum:.3f}"
            )
            svg.append(
                _text(
                    panel_x + panel_width,
                    panel_y - 19,
                    f"{range_format}; {direction}",
                    font_size=11,
                    fill="#666",
                    text_anchor="end",
                )
            )
            for lr_index in range(5):
                x = panel_x + label_width + lr_index * cell_width
                svg.append(
                    _text(
                        x + cell_width / 2,
                        panel_y + 15,
                        LR_LABELS[lr_index],
                        font_size=11,
                        text_anchor="middle",
                    )
                )
            svg.append(
                _text(
                    panel_x + label_width + 2.5 * cell_width,
                    panel_y - 3,
                    "learning rate",
                    font_size=10,
                    fill="#666",
                    text_anchor="middle",
                )
            )

            for architecture_index, (depth, model_width, parameters) in enumerate(
                architectures
            ):
                y = panel_y + 23 + architecture_index * cell_height
                svg.append(
                    _text(
                        panel_x + label_width - 8,
                        y + cell_height * 0.68,
                        f"{depth}×{model_width} · {_parameter_label(parameters)}",
                        font_size=10,
                        text_anchor="end",
                    )
                )
                for lr_index in range(5):
                    x = panel_x + label_width + lr_index * cell_width
                    value = values[(depth, model_width, lr_index)]
                    normalized = (value - minimum) / span
                    quality = normalized if higher_is_better else 1 - normalized
                    color = _lerp_color(low_color, high_color, quality)
                    svg.append(
                        _rect(
                            x,
                            y,
                            cell_width,
                            cell_height,
                            class_="cell",
                            fill=color,
                        )
                    )
                    value_label = f"{value:.2f}%" if percent else f"{value:.3f}"
                    text_color = "#FFFFFF" if _luminance(color) < 0.28 else "#222222"
                    svg.append(
                        _text(
                            x + cell_width / 2,
                            y + cell_height * 0.68,
                            value_label,
                            font_size=9,
                            fill=text_color,
                            text_anchor="middle",
                        )
                    )
                    if (depth, model_width, lr_index) == best_key:
                        svg.append(
                            _rect(
                                x + 1,
                                y + 1,
                                cell_width - 2,
                                cell_height - 2,
                                class_="best",
                            )
                        )
            best_label = f"{best_value:.3f}%" if percent else f"{best_value:.4f}"
            svg.append(
                _text(
                    panel_x + label_width,
                    panel_y + panel_height - 8,
                    f"outlined optimum: {best_key[0]}×{best_key[1]}, lr {LR_LABELS[best_key[2]]}, {best_label}",
                    font_size=11,
                    font_weight=700,
                )
            )

    svg.append(
        _text(
            55,
            1198,
            "Source: current-contract-scaling-grid-20260806-050626-eval/results/scaling/aggregate.tsv",
            font_size=10,
            fill="#777",
        )
    )
    svg.append("</svg>")
    output.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()
    runs = [row for row in _read(args.runs_tsv) if row["status"] == "completed"]
    aggregate = _read(args.aggregate_tsv)
    if len(runs) != 1020 or len(aggregate) != 340:
        raise ValueError(
            f"expected 1020 completed runs and 340 aggregates, got {len(runs)} and {len(aggregate)}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    _scatter(
        runs=runs,
        aggregate=aggregate,
        output=args.output_dir / "train-loss-vs-parameters-by-lr.svg",
        metric="final_train_loss",
        title="Loss improves with capacity only inside a finite-LR operating band",
        subtitle="Official 60 s; final full-canvas training loss versus model size; compare scaling within panels because p0/p1 objectives differ",
        y_label="Final training loss (lower is better)",
        higher_is_better=False,
        percent=False,
    )
    _scatter(
        runs=runs,
        aggregate=aggregate,
        output=args.output_dir / "heldout-accuracy-vs-parameters-by-lr.svg",
        metric="heldout_strict",
        title="Held-out accuracy has a medium-capacity ridge, not monotonic scaling",
        subtitle="Official 60 s; equal-weight test/OOD strict exact accuracy versus model size; E1 and E3 use separate y domains",
        y_label="Held-out strict exact accuracy",
        higher_is_better=True,
        percent=True,
    )
    _heatmap(
        aggregate=aggregate,
        output=args.output_dir / "train-loss-lr-architecture-heatmap.svg",
        metric="final_train_loss",
        title="Training-loss landscape across architecture and learning rate",
        subtitle="Final full-canvas training loss; printed values are authoritative because endpoint objectives differ",
        higher_is_better=False,
        percent=False,
    )
    _heatmap(
        aggregate=aggregate,
        output=args.output_dir / "heldout-accuracy-lr-architecture-heatmap.svg",
        metric="heldout_strict",
        title="Held-out-accuracy landscape across architecture and learning rate",
        subtitle="Equal-weight test/OOD strict exact accuracy; outlined cells are panel maxima selected from 85 configurations",
        higher_is_better=True,
        percent=True,
    )


if __name__ == "__main__":
    main()
