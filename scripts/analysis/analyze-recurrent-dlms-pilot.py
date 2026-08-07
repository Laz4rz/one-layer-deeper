#!/usr/bin/env python3
"""Analyze recurrent-DLM E1 pilots and render exact, one-seed SVG evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import html
import json
import math
from pathlib import Path


COLORS = {1: "#2563eb", 2: "#059669", 4: "#d97706", 8: "#dc2626"}
FAMILY_LABEL = {
    ("p0", "standard"): "p0 · recurrent DLM",
    ("p0", "loopholing"): "p0 · recurrent L-DLM",
    ("p1", "standard"): "p1 · recurrent DLM",
    ("p1", "loopholing"): "p1 · recurrent L-DLM",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def group_settings(rows: list[dict[str, str]]) -> list[dict]:
    grouped: dict[tuple[str, int, int], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        key = (row["sampler"], int(row["inner_recurrence"]), int(row["outer_steps"]))
        grouped[key][row["split"]] = row
    settings = []
    for (sampler, inner, outer), splits in grouped.items():
        if set(splits) != {"train", "test", "ood"}:
            raise ValueError(f"incomplete evaluation setting: {(sampler, inner, outer)}")
        train = float(splits["train"]["strict_accuracy"])
        test = float(splits["test"]["strict_accuracy"])
        ood = float(splits["ood"]["strict_accuracy"])
        settings.append(
            {
                "sampler": sampler,
                "inference_inner_recurrence": inner,
                "outer_steps": outer,
                "physical_block_evaluations": int(
                    splits["train"]["physical_block_evaluations"]
                ),
                "train_accuracy": train,
                "test_accuracy": test,
                "ood_accuracy": ood,
                "heldout_mean_accuracy": (test + ood) / 2,
                "train_correct": int(splits["train"]["correct"]),
                "train_total": int(splits["train"]["total"]),
                "test_correct": int(splits["test"]["correct"]),
                "test_total": int(splits["test"]["total"]),
                "ood_correct": int(splits["ood"]["correct"]),
                "ood_total": int(splits["ood"]["total"]),
            }
        )
    return settings


def fmt_setting(row: dict | None, prefix: str) -> dict:
    if row is None:
        return {
            f"{prefix}_sampler": "",
            f"{prefix}_inference_inner": "",
            f"{prefix}_outer_steps": "",
            f"{prefix}_block_evaluations": "",
            f"{prefix}_train_accuracy": "",
            f"{prefix}_test_accuracy": "",
            f"{prefix}_ood_accuracy": "",
            f"{prefix}_heldout_mean_accuracy": "",
        }
    return {
        f"{prefix}_sampler": row["sampler"],
        f"{prefix}_inference_inner": row["inference_inner_recurrence"],
        f"{prefix}_outer_steps": row["outer_steps"],
        f"{prefix}_block_evaluations": row["physical_block_evaluations"],
        f"{prefix}_train_accuracy": row["train_accuracy"],
        f"{prefix}_test_accuracy": row["test_accuracy"],
        f"{prefix}_ood_accuracy": row["ood_accuracy"],
        f"{prefix}_heldout_mean_accuracy": row["heldout_mean_accuracy"],
    }


def svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' role='img' aria-labelledby='title desc'>",
        f"<title id='title'>{html.escape(title)}</title>",
        f"<desc id='desc'>{html.escape(subtitle)}</desc>",
        "<rect width='100%' height='100%' fill='white'/>",
        f"<text x='28' y='34' font-family='sans-serif' font-size='21' font-weight='700'>{html.escape(title)}</text>",
        f"<text x='28' y='56' font-family='sans-serif' font-size='11' fill='#4b5563'>{html.escape(subtitle)}</text>",
    ]


def draw_axes(parts, x0, y0, width, height, title, y_max, y_ticks):
    left, right, top, bottom = 54, 14, 28, 38
    xl, xr, yt, yb = x0 + left, x0 + width - right, y0 + top, y0 + height - bottom
    parts.append(
        f"<text x='{xl}' y='{y0 + 17}' font-family='sans-serif' font-size='12' font-weight='700'>{html.escape(title)}</text>"
    )
    for value in y_ticks:
        y = yb - value / y_max * (yb - yt)
        parts.append(f"<line x1='{xl}' y1='{y:.2f}' x2='{xr}' y2='{y:.2f}' stroke='#e5e7eb'/>")
        parts.append(
            f"<text x='{xl - 6}' y='{y + 3:.2f}' text-anchor='end' font-family='sans-serif' font-size='9' fill='#6b7280'>{100 * value:.0f}%</text>"
        )
    for value in (2, 4, 8, 16, 32, 64):
        x = xl + (math.log2(value) - 1) / 5 * (xr - xl)
        parts.append(
            f"<text x='{x:.2f}' y='{yb + 16}' text-anchor='middle' font-family='sans-serif' font-size='9' fill='#6b7280'>{value}</text>"
        )
    parts.append(
        f"<text x='{(xl + xr) / 2:.2f}' y='{yb + 32}' text-anchor='middle' font-family='sans-serif' font-size='9'>physical block evaluations</text>"
    )
    return (
        lambda value: xl + (math.log2(value) - 1) / 5 * (xr - xl),
        lambda value: yb - min(max(value, 0), y_max) / y_max * (yb - yt),
    )


def saturation_figure(selected: list[dict], settings_by_run: dict[str, list[dict]], output: Path) -> None:
    width, height = 1220, 1020
    title = "Outer denoising remains essential; extra inner recurrence cannot replace it"
    subtitle = "Best train-fitting checkpoint per endpoint/mode; one seed. Lines vary inference inner recurrence; outer steps determine each line's progression."
    parts = svg_header(width, height, title, subtitle)
    for index, inner in enumerate((1, 2, 4, 8)):
        x = 30 + index * 128
        parts.append(f"<line x1='{x}' y1='78' x2='{x + 20}' y2='78' stroke='{COLORS[inner]}' stroke-width='2'/>")
        parts.append(f"<circle cx='{x + 10}' cy='78' r='3' fill='{COLORS[inner]}'/>")
        parts.append(f"<text x='{x + 27}' y='82' font-family='sans-serif' font-size='10'>inner R={inner}</text>")
    panel_w, panel_h = 392, 222
    column_specs = (
        ("adaptive", "train_accuracy", "adaptive · strict train", 0.9, (0, .25, .5, .75)),
        ("adaptive", "heldout_mean_accuracy", "adaptive · mean(ID, OOD)", 0.05, (0, .01, .02, .03, .04, .05)),
        ("ancestral", "heldout_mean_accuracy", "ancestral · mean(ID, OOD)", 0.05, (0, .01, .02, .03, .04, .05)),
    )
    for row_index, config in enumerate(selected):
        label = FAMILY_LABEL[(config["endpoint"], config["variant"])]
        settings = settings_by_run[config["run_id"]]
        for column_index, (sampler, metric, column_title, y_max, ticks) in enumerate(column_specs):
            x0 = 10 + column_index * 402
            y0 = 92 + row_index * 228
            panel_title = f"{label} — {column_title}" if column_index == 0 else column_title
            xp, yp = draw_axes(parts, x0, y0, panel_w, panel_h, panel_title, y_max, ticks)
            for inner in (1, 2, 4, 8):
                rows = sorted(
                    (
                        row for row in settings
                        if row["sampler"] == sampler
                        and row["inference_inner_recurrence"] == inner
                    ),
                    key=lambda row: row["physical_block_evaluations"],
                )
                points = [(xp(row["physical_block_evaluations"]), yp(row[metric])) for row in rows]
                if not points:
                    continue
                parts.append(
                    "<polyline fill='none' stroke='{}' stroke-width='1.5' points='{}'/>".format(
                        COLORS[inner], " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
                    )
                )
                for x, y in points:
                    parts.append(f"<circle cx='{x:.2f}' cy='{y:.2f}' r='2.8' fill='{COLORS[inner]}'/>")
        parts.append(
            f"<text x='1188' y='{112 + row_index * 228}' text-anchor='end' font-family='sans-serif' font-size='9' fill='#6b7280'>trained R={config['train_inner_recurrence']}, LR={config['learning_rate']:.0e}</text>"
        )
    parts.append("<text x='28' y='1004' font-family='sans-serif' font-size='10' fill='#4b5563'>ID n=150, OOD n=100, train n=512; raw one-seed outcomes, no uncertainty interval. Held-out means weight the two split rates equally.</text>")
    parts.append("</svg>")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def training_fit_figure(run_rows: list[dict], output: Path) -> None:
    width, height = 1040, 650
    title = "The 1e-3 learning rate fits; recurrent depth has a narrow optimum"
    subtitle = "Final corrupted-canvas token accuracy (solid) and best strict train completion (dashed); one seed, no uncertainty interval."
    parts = svg_header(width, height, title, subtitle)
    lr_colors = {3e-4: "#94a3b8", 1e-3: "#2563eb"}
    for idx, lr in enumerate((3e-4, 1e-3)):
        x = 30 + idx * 150
        parts.append(f"<line x1='{x}' y1='80' x2='{x + 22}' y2='80' stroke='{lr_colors[lr]}' stroke-width='2'/>")
        parts.append(f"<text x='{x + 29}' y='84' font-family='sans-serif' font-size='10'>LR={lr:.0e}</text>")
    parts.append("<line x1='340' y1='80' x2='362' y2='80' stroke='#111827' stroke-width='2'/><text x='369' y='84' font-family='sans-serif' font-size='10'>token</text>")
    parts.append("<line x1='435' y1='80' x2='457' y2='80' stroke='#111827' stroke-width='2' stroke-dasharray='5 3'/><text x='464' y='84' font-family='sans-serif' font-size='10'>strict completion</text>")
    for panel_index, key in enumerate(FAMILY_LABEL):
        row_index, column_index = divmod(panel_index, 2)
        x0, y0, panel_w, panel_h = 18 + column_index * 510, 102 + row_index * 265, 495, 248
        left, right, top, bottom = 52, 16, 30, 38
        xl, xr, yt, yb = x0 + left, x0 + panel_w - right, y0 + top, y0 + panel_h - bottom
        parts.append(f"<text x='{xl}' y='{y0 + 17}' font-family='sans-serif' font-size='13' font-weight='700'>{html.escape(FAMILY_LABEL[key])}</text>")
        for value in (0, .25, .5, .75, 1.0):
            y = yb - value * (yb - yt)
            parts.append(f"<line x1='{xl}' y1='{y:.2f}' x2='{xr}' y2='{y:.2f}' stroke='#e5e7eb'/>")
            parts.append(f"<text x='{xl - 6}' y='{y + 3:.2f}' text-anchor='end' font-family='sans-serif' font-size='9' fill='#6b7280'>{100*value:.0f}%</text>")
        def xp(recurrence): return xl + ({1: 0, 2: .5, 4: 1}[recurrence]) * (xr - xl)
        def yp(value): return yb - value * (yb - yt)
        for recurrence in (1, 2, 4):
            parts.append(f"<text x='{xp(recurrence):.2f}' y='{yb + 17}' text-anchor='middle' font-family='sans-serif' font-size='9'>{recurrence}</text>")
        parts.append(f"<text x='{(xl+xr)/2:.2f}' y='{yb+32}' text-anchor='middle' font-family='sans-serif' font-size='9'>training inner recurrence</text>")
        family_rows = [row for row in run_rows if (row["endpoint"], row["variant"]) == key]
        for lr in (3e-4, 1e-3):
            rows = sorted((row for row in family_rows if row["learning_rate"] == lr), key=lambda row: row["train_inner_recurrence"])
            for field, dash in (("final_supervised_token_accuracy", ""), ("best_train_train_accuracy", "5 3")):
                points = [(xp(row["train_inner_recurrence"]), yp(row[field])) for row in rows]
                dash_attr = f" stroke-dasharray='{dash}'" if dash else ""
                parts.append("<polyline fill='none' stroke='{}' stroke-width='2'{} points='{}'/>".format(lr_colors[lr], dash_attr, " ".join(f"{x:.2f},{y:.2f}" for x,y in points)))
                for x, y in points:
                    fill = "white" if dash else lr_colors[lr]
                    parts.append(f"<circle cx='{x:.2f}' cy='{y:.2f}' r='3.2' fill='{fill}' stroke='{lr_colors[lr]}' stroke-width='1.5'/>")
    parts.append("<text x='28' y='634' font-family='sans-serif' font-size='10' fill='#4b5563'>Best strict train completion is selected across the prespecified sampler/inner/outer evaluation grid; use the TSV for exact settings.</text>")
    parts.append("</svg>")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    training = read_tsv(args.run_dir / "training-summary.tsv")
    evaluation = read_tsv(args.run_dir / "evaluation-summary.tsv")
    eval_by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in evaluation:
        eval_by_run[row["run_id"]].append(row)

    run_rows = []
    settings_by_run = {}
    fit_settings = []
    for config in training:
        settings = group_settings(eval_by_run[config["run_id"]])
        settings_by_run[config["run_id"]] = settings
        best_train = max(settings, key=lambda row: (row["train_accuracy"], row["heldout_mean_accuracy"]))
        qualified = [row for row in settings if row["train_accuracy"] >= 0.5]
        best_fit_heldout = max(
            qualified,
            key=lambda row: (row["heldout_mean_accuracy"], row["train_accuracy"]),
            default=None,
        )
        base = {
            "run_id": config["run_id"],
            "endpoint": config["endpoint"],
            "variant": config["variant"],
            "width": int(config["width"]),
            "physical_blocks": int(config["physical_blocks"]),
            "train_inner_recurrence": int(config["train_inner_recurrence"]),
            "learning_rate": float(config["learning_rate"]),
            "parameters": int(config["parameters"]),
            "final_loss": float(config["final_loss"]),
            "final_supervised_token_accuracy": float(config["final_supervised_token_accuracy"]),
            "first_pass_all_token_accuracy": float(config["first_pass_all_token_accuracy"]),
            "training_seconds": float(config["training_seconds"]),
        }
        run_rows.append({**base, **fmt_setting(best_train, "best_train"), **fmt_setting(best_fit_heldout, "fit_heldout")})
        for setting in qualified:
            fit_settings.append({**base, **setting})

    selected = []
    for key in FAMILY_LABEL:
        candidates = [row for row in run_rows if (row["endpoint"], row["variant"]) == key]
        selected.append(max(candidates, key=lambda row: (row["best_train_train_accuracy"], row["fit_heldout_heldout_mean_accuracy"] or -1)))
    selected_ids = {row["run_id"] for row in selected}
    selected_settings = []
    for row in fit_settings:
        if row["run_id"] in selected_ids:
            selected_settings.append(row)

    write_tsv(args.output_dir / "run-summary.tsv", run_rows)
    write_tsv(args.output_dir / "fit-qualified-settings.tsv", sorted(fit_settings, key=lambda row: row["heldout_mean_accuracy"], reverse=True))
    write_tsv(args.output_dir / "selected-fit-configs.tsv", selected)
    write_tsv(args.output_dir / "selected-config-settings.tsv", selected_settings)
    training_fit_figure(run_rows, args.output_dir / "training-fit.svg")
    saturation_figure(selected, settings_by_run, args.output_dir / "inner-outer-saturation.svg")

    best_fit = max(fit_settings, key=lambda row: row["heldout_mean_accuracy"])
    summary = {
        "run_count": len(run_rows),
        "evaluation_count": len(evaluation),
        "fit_threshold": 0.5,
        "best_fit_qualified_setting": best_fit,
        "selected_fit_runs": [row["run_id"] for row in selected],
        "sha256": {},
    }
    for name in (
        "run-summary.tsv", "fit-qualified-settings.tsv", "selected-fit-configs.tsv",
        "selected-config-settings.tsv", "training-fit.svg", "inner-outer-saturation.svg",
    ):
        summary["sha256"][name] = hashlib.sha256((args.output_dir / name).read_bytes()).hexdigest()
    (args.output_dir / "analysis-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
