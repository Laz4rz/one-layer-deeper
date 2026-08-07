#!/usr/bin/env python3
"""Render the p1 length-resampling shortcut and call-saturation evidence."""

from __future__ import annotations

import argparse
import csv
from html import escape
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def txt(x: float, y: float, value: str, size: int = 11, anchor: str = "start", weight: str = "normal") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="#222">{escape(value)}</text>'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--saturation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/experiments/figures"))
    args = parser.parse_args()
    treatment = load(args.treatment)["groups"]["pooled-eight-seed"]
    saturation = load(args.saturation)["groups"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="450" viewBox="0 0 1120 450">', '<rect width="1120" height="450" fill="white"/>', txt(560, 29, "P1 answer-length tempering: aggregate gain is cyclic retrieval", 18, "middle", "bold")]

    # Panel A: paired treatment effects.
    x0, y0, w, h = 35, 55, 510, 355
    left, top, right, bottom = x0 + 64, y0 + 38, x0 + w - 18, y0 + h - 48
    ymin, ymax = -4.0, 22.0
    scale = lambda value: bottom - (value - ymin) / (ymax - ymin) * (bottom - top)
    svg.append(txt(x0 + 5, y0 + 18, "A. Mild minus natural, blocked eight-seed effect", 14, "start", "bold"))
    for tick in (-4, 0, 4, 8, 12, 16, 20):
        py = scale(tick)
        svg.append(f'<line x1="{left}" y1="{py:.1f}" x2="{right}" y2="{py:.1f}" stroke="#ddd"/>')
        svg.append(txt(left - 8, py + 4, str(tick), 10, "end"))
    svg.append(f'<line x1="{left}" y1="{scale(0):.1f}" x2="{right}" y2="{scale(0):.1f}" stroke="#555"/>')
    series = (
        ("overall", "#0072B2", "{split}_strict_exact_accuracy"),
        ("non-reuse", "#009E73", "{split}_nonreuse_strict_exact_accuracy"),
        ("cyclic reuse", "#D55E00", "{split}_reuse_strict_exact_accuracy"),
    )
    centers = {"test": left + 110, "ood": left + 310}
    for split, center in centers.items():
        svg.append(txt(center, bottom + 24, "ID test" if split == "test" else "OOD", 11, "middle", "bold"))
        for index, (label, color, template) in enumerate(series):
            key = template.format(split=split)
            mean = 100 * treatment[key]["mean"]
            sem = 100 * treatment[key]["seed_sem"]
            px = center + (index - 1) * 42
            py0, py1 = scale(0), scale(mean)
            svg.append(f'<rect x="{px - 13:.1f}" y="{min(py0, py1):.1f}" width="26" height="{abs(py1 - py0):.1f}" fill="{color}" opacity="0.85"/>')
            svg.append(f'<line x1="{px:.1f}" y1="{scale(mean-sem):.1f}" x2="{px:.1f}" y2="{scale(mean+sem):.1f}" stroke="#222"/>')
            svg.append(f'<line x1="{px-4:.1f}" y1="{scale(mean-sem):.1f}" x2="{px+4:.1f}" y2="{scale(mean-sem):.1f}" stroke="#222"/>')
            svg.append(f'<line x1="{px-4:.1f}" y1="{scale(mean+sem):.1f}" x2="{px+4:.1f}" y2="{scale(mean+sem):.1f}" stroke="#222"/>')
            rows.append({"panel": "treatment", "series": label, "x": split, "mean_percent": mean, "seed_sem_pp": sem})
    for index, (label, color, _) in enumerate(series):
        lx, ly = left + index * 125, bottom + 43
        svg.append(f'<rect x="{lx}" y="{ly-9}" width="12" height="12" fill="{color}"/>')
        svg.append(txt(lx + 17, ly + 1, label, 9))
    svg.append(f'<text x="{x0+15}" y="{(top+bottom)/2:.1f}" font-size="10" text-anchor="middle" transform="rotate(-90 {x0+15} {(top+bottom)/2:.1f})">strict exact change (pp)</text>')

    # Panel B: aggregate versus clean saturation.
    x0 = 575
    left, top, right, bottom = x0 + 58, y0 + 38, x0 + w - 18, y0 + h - 48
    svg.append(txt(x0 + 5, y0 + 18, "B. Extra calls saturate retrieval, not clean accuracy", 14, "start", "bold"))
    for tick in range(6):
        py = bottom - tick / 5 * (bottom - top)
        svg.append(f'<line x1="{left}" y1="{py:.1f}" x2="{right}" y2="{py:.1f}" stroke="#ddd"/>')
        svg.append(txt(left - 8, py + 4, str(tick), 10, "end"))
    calls = [1, 2, 4, 8, 16, 32, 64, 128]
    xpos = {call: left + i / 7 * (right - left) for i, call in enumerate(calls)}
    curves = (
        ("ID overall", "#0072B2", "test_strict_exact_accuracy", False),
        ("ID non-reuse", "#009E73", "test_nonreuse_subset_strict_exact_accuracy", True),
        ("OOD overall", "#D55E00", "ood_strict_exact_accuracy", False),
        ("OOD non-reuse", "#CC79A7", "ood_nonreuse_subset_strict_exact_accuracy", True),
    )
    for call in calls:
        px = xpos[call]
        svg.append(f'<line x1="{px:.1f}" y1="{bottom}" x2="{px:.1f}" y2="{bottom+4}" stroke="#555"/>')
        svg.append(txt(px, bottom + 18, str(call), 9, "middle"))
    for label, color, metric, dashed in curves:
        points = []
        for call in calls:
            group = saturation[f"p1-mild-length/steps-{call}"][metric]
            mean, sem = 100 * group["mean"], 100 * group["seed_sem"]
            px, py = xpos[call], bottom - min(mean, 5) / 5 * (bottom - top)
            points.append(f"{px:.1f},{py:.1f}")
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{color}"/>')
            rows.append({"panel": "saturation", "series": label, "x": call, "mean_percent": mean, "seed_sem_pp": sem})
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
    for index, (label, color, _, dashed) in enumerate(curves):
        lx, ly = left + (index % 2) * 175, top + 14 * (index // 2)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        svg.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="{color}" stroke-width="2"{dash}/>')
        svg.append(txt(lx + 23, ly + 4, label, 9))
    svg.append(txt((left + right) / 2, bottom + 39, "adaptive denoiser calls", 10, "middle"))
    svg.append(f'<text x="{x0+14}" y="{(top+bottom)/2:.1f}" font-size="10" text-anchor="middle" transform="rotate(-90 {x0+14} {(top+bottom)/2:.1f})">strict exact (%)</text>')
    svg.append('</svg>')

    output_svg = args.output_dir / "length_resampling_reuse_2026-08-05.svg"
    output_svg.write_text("\n".join(svg) + "\n")
    output_tsv = args.output_dir / "length_resampling_reuse_2026-08-05.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(output_svg)
    print(output_tsv)


if __name__ == "__main__":
    main()
