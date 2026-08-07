#!/usr/bin/env python3
"""Render processed examples versus model size for the scaling grid."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from html import escape
import math
from pathlib import Path
import statistics


TASKS = ("e1", "e3")
ENDPOINTS = ("masked-p0", "uniform-p1")
ENDPOINT_COLORS = {"masked-p0": "#4477AA", "uniform-p1": "#CC6677"}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-tsv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _text(x: float, y: float, value: str, **attrs: str | int) -> str:
    settings = " ".join(
        f'{key.replace("_", "-")}="{escape(str(attribute))}"'
        for key, attribute in attrs.items()
    )
    return f'<text x="{x:.2f}" y="{y:.2f}" {settings}>{escape(value)}</text>'


def main() -> None:
    args = _parse_args()
    runs = [row for row in _read(args.runs_tsv) if row["status"] == "completed"]
    if not runs:
        raise ValueError("plot requires completed runs")
    grouped: dict[tuple[str, str, int, int], list[dict[str, str]]] = defaultdict(
        list
    )
    for row in runs:
        grouped[
            (
                row["task"],
                row["endpoint"],
                int(row["depth"]),
                int(row["width"]),
            )
        ].append(row)
    points = []
    for (task, endpoint, depth, width), rows in sorted(grouped.items()):
        points.append(
            {
                "task": task,
                "endpoint": endpoint,
                "depth": depth,
                "width": width,
                "parameters": statistics.fmean(
                    float(row["model_state_elements"]) for row in rows
                ),
                "examples": statistics.fmean(
                    float(row["training_examples_processed"]) for row in rows
                ),
            }
        )

    width, height = 1120, 520
    left, top, panel_width, panel_height, gap = 90, 105, 440, 310, 95
    parameter_values = [float(point["parameters"]) for point in points]
    log_x_min = math.log10(min(parameter_values)) - 0.08
    log_x_max = math.log10(max(parameter_values)) + 0.08
    max_examples = max(float(point["examples"]) for point in points) * 1.08
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFF"/>',
        '<style>text{font-family:Inter,Arial,sans-serif;fill:#222}.grid{stroke:#DDD}.axis{stroke:#444}</style>',
        _text(50, 42, "Capacity trades away repeated exposure under the fixed 60-second budget", font_size=23, font_weight=700),
        _text(50, 70, "Means across five learning rates and three seeds; both axes preserve absolute units", font_size=14, fill="#555"),
    ]
    for endpoint, color in ENDPOINT_COLORS.items():
        legend_x = 735 if endpoint == "masked-p0" else 900
        svg.append(f'<circle cx="{legend_x}" cy="70" r="5" fill="{color}"/>')
        svg.append(_text(legend_x + 10, 75, endpoint, font_size=12))

    x_ticks = (1e6, 3e6, 1e7, 3e7, 1e8, 3e8)
    for column, task in enumerate(TASKS):
        panel_x = left + column * (panel_width + gap)

        def x_position(value: float) -> float:
            return panel_x + panel_width * (
                (math.log10(value) - log_x_min) / (log_x_max - log_x_min)
            )

        def y_position(value: float) -> float:
            return top + panel_height * (1 - value / max_examples)

        svg.append(
            _text(panel_x, top - 18, task.upper(), font_size=16, font_weight=700)
        )
        for tick_index in range(5):
            value = max_examples * tick_index / 4
            y = y_position(value)
            svg.append(
                f'<line class="grid" x1="{panel_x}" y1="{y:.2f}" x2="{panel_x + panel_width}" y2="{y:.2f}"/>'
            )
            svg.append(
                _text(
                    panel_x - 9,
                    y + 4,
                    f"{value / 1e6:.1f}M",
                    font_size=11,
                    text_anchor="end",
                )
            )
        for tick in x_ticks:
            if not 10**log_x_min <= tick <= 10**log_x_max:
                continue
            x = x_position(tick)
            svg.append(
                f'<line class="grid" x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + panel_height}"/>'
            )
            svg.append(
                _text(
                    x,
                    top + panel_height + 21,
                    f"{tick / 1e6:g}M",
                    font_size=11,
                    text_anchor="middle",
                )
            )
        svg.append(
            f'<line class="axis" x1="{panel_x}" y1="{top + panel_height}" x2="{panel_x + panel_width}" y2="{top + panel_height}"/>'
        )
        svg.append(
            f'<line class="axis" x1="{panel_x}" y1="{top}" x2="{panel_x}" y2="{top + panel_height}"/>'
        )
        for endpoint in ENDPOINTS:
            endpoint_points = sorted(
                (
                    point
                    for point in points
                    if point["task"] == task and point["endpoint"] == endpoint
                ),
                key=lambda point: float(point["parameters"]),
            )
            path = " ".join(
                (
                    "M" if index == 0 else "L"
                )
                + f" {x_position(float(point['parameters'])):.2f} {y_position(float(point['examples'])):.2f}"
                for index, point in enumerate(endpoint_points)
            )
            color = ENDPOINT_COLORS[endpoint]
            svg.append(
                f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.2" stroke-opacity=".55"/>'
            )
            for point in endpoint_points:
                x = x_position(float(point["parameters"]))
                y = y_position(float(point["examples"]))
                svg.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}" stroke="#FFF" stroke-width="1"/>'
                )

    svg.append(
        _text(490, 500, "Model state elements (log scale)", font_size=13, font_weight=700)
    )
    svg.append(
        _text(18, 310, "Training examples processed", font_size=13, font_weight=700, transform="rotate(-90 18 310)")
    )
    svg.append("</svg>")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(svg) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
