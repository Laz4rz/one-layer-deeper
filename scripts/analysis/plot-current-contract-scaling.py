#!/usr/bin/env python3
"""Render an auditable SVG of strict accuracy versus parameter count."""

from __future__ import annotations

import argparse
import csv
from html import escape
import math
from pathlib import Path
from typing import Any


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
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _line(x1: float, y1: float, x2: float, y2: float, **attrs: Any) -> str:
    settings = " ".join(
        f'{(key[:-1] if key.endswith("_") else key).replace("_", "-")}="{value}"'
        for key, value in attrs.items()
    )
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" {settings}/>'


def _text(x: float, y: float, value: str, **attrs: Any) -> str:
    settings = " ".join(
        f'{(key[:-1] if key.endswith("_") else key).replace("_", "-")}="{escape(str(value))}"'
        for key, value in attrs.items()
    )
    return f'<text x="{x:.2f}" y="{y:.2f}" {settings}>{escape(value)}</text>'


def main() -> None:
    args = _parse_args()
    runs = [row for row in _read(args.runs_tsv) if row["status"] == "completed"]
    aggregate = _read(args.aggregate_tsv)
    if not runs or not aggregate:
        raise ValueError("plot requires completed run and aggregate rows")

    width, height = 1240, 880
    left, top = 95, 105
    panel_width, panel_height = 500, 300
    column_gap, row_gap = 105, 100
    x_values = [float(row["model_state_elements_mean"]) for row in aggregate]
    log_min = math.log10(min(x_values)) - 0.08
    log_max = math.log10(max(x_values)) + 0.08
    task_y_max: dict[str, float] = {}
    for task in TASKS:
        values = [
            100
            * (
                float(row["heldout_strict_mean"])
                + float(row["heldout_strict_seed_sem"] or 0)
            )
            for row in aggregate
            if row["task"] == task
        ]
        task_y_max[task] = max(max(values) * 1.12, 0.05)

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<style>text{font-family:Inter,Arial,sans-serif;fill:#222}.axis{stroke:#444;stroke-width:1}.grid{stroke:#DDD;stroke-width:1}.raw{fill-opacity:.18}.mean{stroke:#FFF;stroke-width:1}</style>',
        _text(55, 43, "Does corrected diffusion scale with parameter count?", font_size=25, font_weight=700),
        _text(55, 72, "Official 60 s; dots are seed means ± seed SEM, faint points are individual seeds; x-axis is logarithmic", font_size=14, fill="#555"),
    ]

    for lr_index in range(5):
        legend_x = 660 + lr_index * 105
        svg.append(
            f'<circle cx="{legend_x}" cy="78" r="5" fill="{LR_COLORS[lr_index]}"/>'
        )
        svg.append(
            _text(legend_x + 9, 83, LR_LABELS[lr_index], font_size=12)
        )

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

            def y_position(value_percent: float) -> float:
                return panel_y + panel_height * (1 - value_percent / y_max)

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
                svg.append(
                    _text(
                        panel_x - 10,
                        y + 4,
                        f"{value:.2f}%",
                        font_size=11,
                        text_anchor="end",
                    )
                )
            for tick in x_ticks:
                if tick < 10**log_min or tick > 10**log_max:
                    continue
                x = x_position(tick)
                svg.append(_line(x, panel_y, x, panel_y + panel_height, class_="grid"))
                label = f"{tick / 1e6:g}M"
                svg.append(
                    _text(
                        x,
                        panel_y + panel_height + 21,
                        label,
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
                x = x_position(float(row["model_state_elements"]))
                y = y_position(100 * float(row["heldout_strict"]))
                svg.append(
                    f'<circle class="raw" cx="{x:.2f}" cy="{y:.2f}" r="2.1" fill="{LR_COLORS[lr_index]}"/>'
                )

            panel_aggregate = [
                row
                for row in aggregate
                if row["task"] == task and row["endpoint"] == endpoint
            ]
            for row in panel_aggregate:
                lr_index = int(row["learning_rate_index"])
                mean = 100 * float(row["heldout_strict_mean"])
                sem = 100 * float(row["heldout_strict_seed_sem"] or 0)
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

            best = max(panel_aggregate, key=lambda row: float(row["heldout_strict_mean"]))
            best_x = x_position(float(best["model_state_elements_mean"]))
            best_y = y_position(100 * float(best["heldout_strict_mean"]))
            label = (
                f"best {int(best['depth'])}×{int(best['width'])}, "
                f"lr {LR_LABELS[int(best['learning_rate_index'])]}: "
                f"{100 * float(best['heldout_strict_mean']):.3f}%"
            )
            label_y = max(panel_y + 14, best_y - 12)
            svg.append(
                _text(
                    min(best_x + 8, panel_x + panel_width - 220),
                    label_y,
                    label,
                    font_size=11,
                    font_weight=700,
                )
            )

    svg.append(
        _text(550, 862, "Model state elements (log scale)", font_size=13, font_weight=700)
    )
    svg.append(
        _text(18, 470, "Held-out strict exact accuracy", font_size=13, font_weight=700, transform="rotate(-90 18 470)")
    )
    svg.append("</svg>")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(svg) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
