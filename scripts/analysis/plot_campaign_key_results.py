#!/usr/bin/env python3
"""Render key replicated campaign results as dependency-free SVG + TSV."""

from __future__ import annotations

import argparse
import csv
from html import escape
import json
from pathlib import Path
import re
from typing import Any


DEFAULT_ROOT = Path("/fsx/mikolaj/runs/one-layer-deeper")


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def metric(group: dict[str, Any], name: str) -> tuple[float, float]:
    value = group[name]
    return 100 * float(value["mean"]), 100 * float(value["seed_sem"])


def reuse_means(path: Path) -> dict[tuple[float, int], float]:
    rows = list(csv.DictReader(path.open(), delimiter="\t"))
    grouped: dict[tuple[float, int], list[float]] = {}
    for row in rows:
        match = re.search(r"mixed-step-(\d+)", row["variant"])
        if match is None:
            continue
        key = (float(row["learning_rate"]), int(match.group(1)))
        clean = (
            float(row["test_nonreuse_subset_strict_exact_accuracy"])
            + float(row["ood_nonreuse_subset_strict_exact_accuracy"])
        ) / 2
        grouped.setdefault(key, []).append(clean)
    return {key: 100 * sum(values) / len(values) for key, values in grouped.items()}


def text(x: float, y: float, value: str, *, size: int = 12, anchor: str = "start", weight: str = "normal", fill: str = "#222222") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{escape(value)}</text>'


def panel(
    elements: list[str],
    *,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    xlabel: str,
    ylabel: str,
    xlabels: list[str],
    ymax: float,
    series: list[dict[str, Any]],
) -> None:
    left, top, right, bottom = x + 56, y + 42, x + width - 18, y + height - 54
    plot_w, plot_h = right - left, bottom - top
    elements.append(text(x + 8, y + 21, title, size=14, weight="bold"))
    for tick in range(5):
        value = ymax * tick / 4
        py = bottom - plot_h * tick / 4
        elements.append(f'<line x1="{left:.1f}" y1="{py:.1f}" x2="{right:.1f}" y2="{py:.1f}" stroke="#dddddd" stroke-width="1"/>')
        elements.append(text(left - 8, py + 4, f"{value:g}", size=10, anchor="end", fill="#555555"))
    elements.append(f'<line x1="{left:.1f}" y1="{top:.1f}" x2="{left:.1f}" y2="{bottom:.1f}" stroke="#555555"/>')
    elements.append(f'<line x1="{left:.1f}" y1="{bottom:.1f}" x2="{right:.1f}" y2="{bottom:.1f}" stroke="#555555"/>')
    count = len(xlabels)
    positions = [left + plot_w * i / max(count - 1, 1) for i in range(count)]
    for px, label in zip(positions, xlabels):
        elements.append(f'<line x1="{px:.1f}" y1="{bottom:.1f}" x2="{px:.1f}" y2="{bottom + 4:.1f}" stroke="#555555"/>')
        elements.append(text(px, bottom + 18, label, size=9, anchor="middle", fill="#555555"))
    elements.append(text((left + right) / 2, y + height - 8, xlabel, size=10, anchor="middle", fill="#444444"))
    elements.append(f'<text x="{x + 13:.1f}" y="{(top + bottom) / 2:.1f}" font-size="10" text-anchor="middle" fill="#444444" transform="rotate(-90 {x + 13:.1f} {(top + bottom) / 2:.1f})">{escape(ylabel)}</text>')

    legend_x = right - 135
    for index, item in enumerate(series):
        points: list[str] = []
        for px, mean, error in zip(positions, item["values"], item.get("errors", [0] * count)):
            py = bottom - plot_h * max(0, min(float(mean), ymax)) / ymax
            points.append(f"{px:.1f},{py:.1f}")
            if error:
                low = bottom - plot_h * max(0, min(float(mean) - float(error), ymax)) / ymax
                high = bottom - plot_h * max(0, min(float(mean) + float(error), ymax)) / ymax
                elements.append(f'<line x1="{px:.1f}" y1="{low:.1f}" x2="{px:.1f}" y2="{high:.1f}" stroke="{item["color"]}"/>')
                elements.append(f'<line x1="{px - 3:.1f}" y1="{low:.1f}" x2="{px + 3:.1f}" y2="{low:.1f}" stroke="{item["color"]}"/>')
                elements.append(f'<line x1="{px - 3:.1f}" y1="{high:.1f}" x2="{px + 3:.1f}" y2="{high:.1f}" stroke="{item["color"]}"/>')
            elements.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{item["color"]}"/>')
        elements.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{item["color"]}" stroke-width="2"/>')
        ly = top + 14 * index
        elements.append(f'<line x1="{legend_x:.1f}" y1="{ly:.1f}" x2="{legend_x + 15:.1f}" y2="{ly:.1f}" stroke="{item["color"]}" stroke-width="2"/>')
        elements.append(text(legend_x + 20, ly + 4, item["label"], size=9, fill="#333333"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/experiments/figures"))
    args = parser.parse_args()
    root = args.run_root
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_size_root = root / "e1-data-size-eval-balanced-20260805-0708/results"
    time_root = root / "e1-training-time-eval-20260805-0702/results"
    mixed_root = root / "e1-p1-mixed-fit-transition-eval-20260805-1138/results"
    knee_root = root / "e1-p1-mixed-lr-step-knee-eval-20260805-124702/results"
    data_size = load(data_size_root / "summary.json")
    time_data = load(time_root / "summary.json")
    mixed = load(mixed_root / "summary.json")
    knee = load(knee_root / "summary.json")
    mixed_reuse = reuse_means(mixed_root / "ood-label-reuse.tsv")
    knee_reuse = reuse_means(knee_root / "ood-label-reuse.tsv")
    colors = {"p0": "#0072B2", "p1": "#D55E00"}
    rows: list[dict[str, object]] = []
    panels: list[dict[str, Any]] = []

    sizes = [75, 150, 300, 600]
    series = []
    for endpoint, label in (("masked-p0", "p0"), ("uniform-p1", "p1")):
        values, errors = zip(*(metric(data_size["groups"][f"{endpoint}/{size}"], "heldout_strict_exact_accuracy") for size in sizes))
        series.append({"label": label, "color": colors[label], "values": values, "errors": errors})
        for xv, mean, sem in zip(sizes, values, errors):
            rows.append({"panel": "unique_support", "series": label, "x": xv, "x_unit": "unique_prompts", "mean_percent": mean, "seed_sem_pp": sem, "competition_compatible": True})
    panels.append({"title": "A. More unique E1 support improves held-out strict", "xlabel": "unique prompts (600 physical rows)", "ylabel": "held-out strict exact (%)", "xlabels": [str(v) for v in sizes], "ymax": 4.0, "series": series})

    budgets = [60, 300, 900]
    for metric_name, panel_name, panel_title, ymax in (
        ("heldout_strict_exact_accuracy", "training_time_heldout", "B. Longer E1 training does not improve held-out strict", 4.0),
        ("train_strict_exact_accuracy", "training_time_train", "C. The same extra time drives memorization", 100.0),
    ):
        series = []
        for endpoint, label in (("masked-p0", "p0"), ("uniform-p1", "p1")):
            values, errors = zip(*(metric(time_data["groups"][f"{endpoint}/{budget}s"], metric_name) for budget in budgets))
            series.append({"label": label, "color": colors[label], "values": values, "errors": errors})
            for xv, mean, sem in zip(budgets, values, errors):
                rows.append({"panel": panel_name, "series": label, "x": xv, "x_unit": "seconds", "mean_percent": mean, "seed_sem_pp": sem, "competition_compatible": xv == 60})
        panels.append({"title": panel_title, "xlabel": "training budget (seconds)", "ylabel": "strict exact (%)", "xlabels": [str(v) for v in budgets], "ymax": ymax, "series": series})

    target_lr = 4.641589e-4
    step_groups: dict[int, dict[str, Any]] = {}
    clean_by_step: dict[int, float] = {}
    for source, reuse in ((mixed, mixed_reuse), (knee, knee_reuse)):
        for name, group in source["groups"].items():
            lr = float(name.split("/")[0].removeprefix("lr-"))
            step = int(name.rsplit("-", 1)[1])
            if abs(lr - target_lr) < 1e-9:
                step_groups[step] = group
                clean_by_step[step] = reuse[(target_lr, step)]
    steps = sorted(step_groups)
    held = [metric(step_groups[step], "heldout_strict_exact_accuracy")[0] for step in steps]
    held_sem = [metric(step_groups[step], "heldout_strict_exact_accuracy")[1] for step in steps]
    clean = [clean_by_step[step] for step in steps]
    for xv, mean, sem, clean_mean in zip(steps, held, held_sem, clean):
        rows.append({"panel": "mixed_step_knee", "series": "aggregate_strict", "x": xv, "x_unit": "optimizer_steps", "mean_percent": mean, "seed_sem_pp": sem, "competition_compatible": False})
        rows.append({"panel": "mixed_step_knee", "series": "mean_nonreuse_strict", "x": xv, "x_unit": "optimizer_steps", "mean_percent": clean_mean, "seed_sem_pp": "", "competition_compatible": False})
    panels.append({"title": "D. E1+E2 p1 has an early clean knee", "xlabel": "exact optimizer steps (out of competition)", "ylabel": "strict exact (%)", "xlabels": [str(v) for v in steps], "ymax": 5.0, "series": [{"label": "aggregate strict", "color": "#009E73", "values": held, "errors": held_sem}, {"label": "mean non-reuse", "color": "#CC79A7", "values": clean}]})

    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="760" viewBox="0 0 1120 760">', '<rect width="1120" height="760" fill="white"/>', text(560, 28, "One Layer Deeper: replicated evidence, 2026-08-05", size=18, anchor="middle", weight="bold")]
    positions = ((20, 48), (570, 48), (20, 402), (570, 402))
    for spec, (px, py) in zip(panels, positions):
        panel(elements, x=px, y=py, width=530, height=330, **spec)
    elements.append('</svg>')
    svg = args.output_dir / "campaign_key_results_2026-08-05.svg"
    svg.write_text("\n".join(elements) + "\n")
    tsv = args.output_dir / "campaign_key_results_2026-08-05.tsv"
    with tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(svg)
    print(tsv)


if __name__ == "__main__":
    main()
