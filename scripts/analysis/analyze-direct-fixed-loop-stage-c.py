#!/usr/bin/env python3
"""Aggregate three-seed full-evaluation and recurrence saturation for Stage C."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import re
import statistics


TASKS = ("e1", "e2", "e3", "e4", "e5", "m1", "m2", "m3", "m4", "m5")
SEED_PATTERN = re.compile(r"_seed(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for source in csv.DictReader(handle, delimiter="\t"):
            match = SEED_PATTERN.search(source["run_id"])
            if match is None:
                raise ValueError(f"cannot recover seed from {source['run_id']}")
            test = float(source["test_accuracy"])
            ood = float(source["ood_accuracy"])
            rows.append(
                {
                    **source,
                    "seed": int(match.group(1)),
                    "checkpoint_fraction_value": float(source["checkpoint_fraction"]),
                    "inference_recurrence_value": int(source["inference_recurrence"]),
                    "train_recurrence_value": int(source["train_recurrence"]),
                    "train_accuracy_value": float(source["train_accuracy"]),
                    "test_accuracy_value": test,
                    "ood_accuracy_value": ood,
                    "heldout_mean_accuracy_value": (test + ood) / 2,
                }
            )
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            row["task_id"], row["checkpoint_label"], row["checkpoint_fraction_value"],
            row["inference_recurrence_value"], row["train_recurrence_value"],
        )
        grouped[key].append(row)
    output = []
    for key, seeds in sorted(grouped.items()):
        task, checkpoint, fraction, recurrence, train_recurrence = key
        if len(seeds) != 3 or len({row["seed"] for row in seeds}) != 3:
            raise ValueError(f"expected three unique seeds for {key}, got {len(seeds)}")
        base = {
            "task_id": task,
            "checkpoint_label": checkpoint,
            "checkpoint_fraction": fraction,
            "train_recurrence": train_recurrence,
            "inference_recurrence": recurrence,
            "seeds": ",".join(str(value) for value in sorted(row["seed"] for row in seeds)),
            "n_seeds": len(seeds),
        }
        for metric in ("train_accuracy", "test_accuracy", "ood_accuracy", "heldout_mean_accuracy"):
            values = [row[f"{metric}_value"] for row in seeds]
            base[f"{metric}_mean"] = statistics.fmean(values)
            base[f"{metric}_sample_sd"] = statistics.stdev(values)
            base[f"{metric}_min"] = min(values)
            base[f"{metric}_max"] = max(values)
        output.append(base)
    return output


def svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' role='img' aria-labelledby='title desc'>",
        f"<title id='title'>{html.escape(title)}</title>",
        f"<desc id='desc'>{html.escape(subtitle)}</desc>",
        "<rect width='100%' height='100%' fill='white'/>",
        f"<text x='28' y='34' font-family='sans-serif' font-size='21' font-weight='700'>{html.escape(title)}</text>",
        f"<text x='28' y='56' font-family='sans-serif' font-size='11' fill='#4b5563'>{html.escape(subtitle)}</text>",
    ]


def saturation_figure(rows: list[dict], aggregates: list[dict], output: Path, *, metric: str) -> None:
    is_train = metric == "train_accuracy"
    title = (
        "Full-train recurrence saturation across three seeds"
        if is_train else "Held-out recurrence saturation across three seeds"
    )
    subtitle = (
        "Final checkpoint; thin lines are seeds 17/31/53, thick line is their mean. Dashed vertical line marks training recurrence."
    )
    width, height = 1260, 610
    parts = svg_header(width, height, title, subtitle)
    final_rows = [row for row in rows if row["checkpoint_label"] == "f100"]
    final_aggregates = [row for row in aggregates if row["checkpoint_label"] == "f100"]
    y_values = [row[f"{metric}_value"] for row in final_rows]
    y_max = 1.0 if is_train else max(0.02, max(y_values, default=0.02) * 1.1)
    panel_w, panel_h = 242, 242
    for index, task in enumerate(TASKS):
        panel_row, panel_column = divmod(index, 5)
        x0, y0 = 8 + panel_column * 250, 86 + panel_row * 250
        left, right, top, bottom = 48, 12, 27, 36
        xl, xr, yt, yb = x0 + left, x0 + panel_w - right, y0 + top, y0 + panel_h - bottom
        task_rows = [row for row in final_rows if row["task_id"] == task]
        task_aggregates = [row for row in final_aggregates if row["task_id"] == task]
        train_recurrence = task_rows[0]["train_recurrence_value"]
        parts.append(f"<text x='{xl}' y='{y0 + 16}' font-family='sans-serif' font-size='12' font-weight='700'>{task.upper()}</text>")
        for tick_index in range(5):
            value = y_max * tick_index / 4
            y = yb - tick_index / 4 * (yb - yt)
            parts.append(f"<line x1='{xl}' y1='{y:.2f}' x2='{xr}' y2='{y:.2f}' stroke='#e5e7eb'/>")
            parts.append(f"<text x='{xl - 5}' y='{y + 3:.2f}' text-anchor='end' font-family='sans-serif' font-size='8' fill='#6b7280'>{100*value:.1f}%</text>")
        def xp(value: int) -> float:
            return xl + math.log2(value) / 5 * (xr - xl)
        def yp(value: float) -> float:
            return yb - value / y_max * (yb - yt)
        for recurrence in (1, 2, 4, 8, 16, 32):
            parts.append(f"<text x='{xp(recurrence):.2f}' y='{yb+15}' text-anchor='middle' font-family='sans-serif' font-size='8'>{recurrence}</text>")
        parts.append(f"<line x1='{xp(train_recurrence):.2f}' y1='{yt}' x2='{xp(train_recurrence):.2f}' y2='{yb}' stroke='#d97706' stroke-dasharray='4 3'/>")
        for seed in sorted({row["seed"] for row in task_rows}):
            seed_rows = sorted((row for row in task_rows if row["seed"] == seed), key=lambda row: row["inference_recurrence_value"])
            points = [(xp(row["inference_recurrence_value"]), yp(row[f"{metric}_value"])) for row in seed_rows]
            parts.append("<polyline fill='none' stroke='#94a3b8' stroke-width='1' points='{}'/>".format(" ".join(f"{x:.2f},{y:.2f}" for x, y in points)))
        mean_points = [(xp(row["inference_recurrence"]), yp(row[f"{metric}_mean"])) for row in sorted(task_aggregates, key=lambda row: row["inference_recurrence"])]
        parts.append("<polyline fill='none' stroke='#2563eb' stroke-width='2.4' points='{}'/>".format(" ".join(f"{x:.2f},{y:.2f}" for x, y in mean_points)))
        for x, y in mean_points:
            parts.append(f"<circle cx='{x:.2f}' cy='{y:.2f}' r='2.8' fill='#2563eb'/>")
        parts.append(f"<text x='{(xl+xr)/2:.2f}' y='{yb+29}' text-anchor='middle' font-family='sans-serif' font-size='8'>inference recurrence</text>")
    parts.append("<text x='28' y='598' font-family='sans-serif' font-size='9' fill='#4b5563'>Strict sequence accuracy on complete splits. Held-out is equal-split mean(ID, OOD); error bands are omitted because all three raw seed paths are shown.</text>")
    parts.append("</svg>")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def setting_leaders(aggregates: list[dict]) -> list[dict]:
    output = []
    for task in TASKS:
        candidates = [row for row in aggregates if row["task_id"] == task]
        maximum_train = max(row["train_accuracy_mean"] for row in candidates)
        fit_floor = max(0.01, 0.8 * maximum_train)
        fit_qualified = [row for row in candidates if row["train_accuracy_mean"] >= fit_floor]
        native = [
            row for row in candidates
            if row["inference_recurrence"] == row["train_recurrence"]
        ]
        final_native = next(row for row in native if row["checkpoint_label"] == "f100")
        roles = (
            ("final_native", final_native),
            ("best_native_checkpoint_heldout", max(native, key=lambda row: (row["heldout_mean_accuracy_mean"], row["train_accuracy_mean"]))),
            ("best_any_checkpoint_recurrence_heldout", max(candidates, key=lambda row: (row["heldout_mean_accuracy_mean"], row["train_accuracy_mean"]))),
            ("best_fit_qualified_checkpoint_recurrence_heldout", max(fit_qualified, key=lambda row: (row["heldout_mean_accuracy_mean"], row["train_accuracy_mean"]))),
            ("best_any_checkpoint_recurrence_train", max(candidates, key=lambda row: (row["train_accuracy_mean"], row["heldout_mean_accuracy_mean"]))),
        )
        for role, row in roles:
            output.append({"role": role, "fit_floor": fit_floor, **row})
    return output


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.screen)
    aggregates = aggregate(rows)
    public_rows = [{key: value for key, value in row.items() if not key.endswith("_value")} for row in rows]
    write_tsv(args.output_dir / "seed-results.tsv", public_rows)
    write_tsv(args.output_dir / "aggregate-results.tsv", aggregates)
    native = [
        row for row in aggregates
        if row["checkpoint_label"] == "f100"
        and row["inference_recurrence"] == row["train_recurrence"]
    ]
    write_tsv(args.output_dir / "final-native-recurrence.tsv", native)
    write_tsv(args.output_dir / "task-setting-leaders.tsv", setting_leaders(aggregates))
    saturation_figure(rows, aggregates, args.output_dir / "full-train-recurrence-saturation.svg", metric="train_accuracy")
    saturation_figure(rows, aggregates, args.output_dir / "heldout-recurrence-saturation.svg", metric="heldout_mean_accuracy")
    summary = {
        "screen": str(args.screen),
        "runs": len({row["run_id"] for row in rows}),
        "screen_rows": len(rows),
        "aggregate_rows": len(aggregates),
        "tasks": sorted({row["task_id"] for row in rows}),
        "seeds": sorted({row["seed"] for row in rows}),
        "sha256": {},
    }
    for name in (
        "seed-results.tsv", "aggregate-results.tsv", "final-native-recurrence.tsv",
        "task-setting-leaders.tsv",
        "full-train-recurrence-saturation.svg", "heldout-recurrence-saturation.svg",
    ):
        summary["sha256"][name] = hashlib.sha256((args.output_dir / name).read_bytes()).hexdigest()
    (args.output_dir / "analysis-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
