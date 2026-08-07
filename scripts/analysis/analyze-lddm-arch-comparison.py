#!/usr/bin/env python3
"""Build paired summaries and a held-out delta figure for the E1 LDDM grid."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    return parser.parse_args()


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def load_results(run_dir: Path) -> dict[tuple, dict[int, dict]]:
    paired: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for path in sorted((run_dir / "results").glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        config = result["config"]
        key = (config["endpoint"], config["depth"], config["width"])
        paired[key][int(config["loopholing"])] = result
    incomplete = {key: sorted(value) for key, value in paired.items() if set(value) != {0, 1}}
    if incomplete:
        raise RuntimeError(f"incomplete matched pairs: {incomplete}")
    return paired


def sampling_map(result: dict) -> dict[tuple, dict]:
    return {
        (row["sampler"], row["budget"], row["split"]): row
        for row in result["sampling"]
    }


def build_paired_rows(paired: dict) -> list[dict]:
    rows = []
    for (endpoint, depth, width), methods in sorted(paired.items()):
        baseline = sampling_map(methods[0])
        loophole = sampling_map(methods[1])
        if set(baseline) != set(loophole):
            raise RuntimeError(f"sampling keys differ for {(endpoint, depth, width)}")
        for sampler, budget, split in sorted(baseline):
            baseline_accuracy = baseline[(sampler, budget, split)]["strict_accuracy"]
            loophole_accuracy = loophole[(sampler, budget, split)]["strict_accuracy"]
            rows.append(
                {
                    "endpoint": endpoint,
                    "depth": depth,
                    "width": width,
                    "sampler": sampler,
                    "budget": budget,
                    "split": split,
                    "baseline_accuracy": baseline_accuracy,
                    "loophole_accuracy": loophole_accuracy,
                    "delta_pp": 100 * (loophole_accuracy - baseline_accuracy),
                }
            )
    return rows


def aggregate_paired_rows(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["endpoint"], row["sampler"], row["budget"], row["split"])].append(row)
    aggregate = []
    for (endpoint, sampler, budget, split), group in sorted(groups.items()):
        deltas = [row["delta_pp"] for row in group]
        tolerance = 1e-12
        aggregate.append(
            {
                "endpoint": endpoint,
                "sampler": sampler,
                "budget": budget,
                "split": split,
                "architectures": len(group),
                "baseline_mean_accuracy": statistics.fmean(row["baseline_accuracy"] for row in group),
                "loophole_mean_accuracy": statistics.fmean(row["loophole_accuracy"] for row in group),
                "mean_delta_pp": statistics.fmean(deltas),
                "median_delta_pp": statistics.median(deltas),
                "min_delta_pp": min(deltas),
                "max_delta_pp": max(deltas),
                "wins": sum(delta > tolerance for delta in deltas),
                "ties": sum(abs(delta) <= tolerance for delta in deltas),
                "losses": sum(delta < -tolerance for delta in deltas),
            }
        )
    return aggregate


def build_training_rows(paired: dict) -> list[dict]:
    rows = []
    for (endpoint, depth, width), methods in sorted(paired.items()):
        baseline, loophole = methods[0], methods[1]
        base_diag = baseline["denoising"]["first_pass"]
        loop_first = loophole["denoising"]["first_pass"]
        loop_cond = loophole["denoising"]["self_conditioned"]
        rows.append(
            {
                "endpoint": endpoint,
                "depth": depth,
                "width": width,
                "baseline_parameters": baseline["config"]["parameters"],
                "loophole_parameters": loophole["config"]["parameters"],
                "baseline_final_loss": baseline["final_loss"],
                "loophole_final_loss": loophole["final_loss"],
                "loss_delta": loophole["final_loss"] - baseline["final_loss"],
                "baseline_training_seconds": baseline["training_seconds"],
                "loophole_training_seconds": loophole["training_seconds"],
                "training_time_ratio": loophole["training_seconds"] / baseline["training_seconds"],
                "baseline_digit_accuracy": base_diag["digit"],
                "loophole_first_digit_accuracy": loop_first["digit"],
                "loophole_conditioned_digit_accuracy": loop_cond["digit"],
                "baseline_eos_accuracy": base_diag["eos"],
                "loophole_first_eos_accuracy": loop_first["eos"],
                "loophole_conditioned_eos_accuracy": loop_cond["eos"],
                "baseline_pad_accuracy": base_diag["pad"],
                "loophole_first_pad_accuracy": loop_first["pad"],
                "loophole_conditioned_pad_accuracy": loop_cond["pad"],
            }
        )
    return rows


def svg_figure(rows: list[dict], output: Path) -> None:
    heldout = [row for row in rows if row["split"] in {"test", "ood"}]
    panels = [("p0", "adaptive"), ("p0", "ancestral"), ("p1", "adaptive"), ("p1", "ancestral")]
    budgets = sorted({row["budget"] for row in heldout})
    all_deltas = [row["delta_pp"] for row in heldout]
    magnitude = max(abs(min(all_deltas)), abs(max(all_deltas)), 1.0)
    y_limit = max(2.0, (int(magnitude / 2) + 1) * 2.0)
    panel_width, panel_height = 430, 270
    left, right, top, bottom = 64, 20, 42, 48
    width, height = 2 * panel_width, 2 * panel_height + 70
    colors = {"test": "#2563eb", "ood": "#d97706"}
    dashes = {"test": "", "ood": "6 4"}

    def x_position(budget: int, column: int) -> float:
        inner = panel_width - left - right
        return column * panel_width + left + budgets.index(budget) * inner / (len(budgets) - 1)

    def y_position(value: float, row_index: int) -> float:
        inner = panel_height - top - bottom
        return row_index * panel_height + top + (y_limit - value) * inner / (2 * y_limit)

    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' role='img' aria-labelledby='title desc'>",
        "<title id='title'>Loopholing minus baseline held-out strict accuracy</title>",
        "<desc id='desc'>Matched single-seed architecture deltas by endpoint, sampler, and inference budget. Dots are architectures and lines are across-architecture means.</desc>",
        "<rect width='100%' height='100%' fill='white'/>",
        "<text x='20' y='25' font-family='sans-serif' font-size='19' font-weight='700'>Loopholing does not produce a uniform held-out gain</text>",
        "<text x='20' y='47' font-family='sans-serif' font-size='12' fill='#555'>Strict accuracy delta in percentage points; nine matched architectures, one seed. Above zero favors Loopholing.</text>",
    ]
    for panel_index, (endpoint, sampler) in enumerate(panels):
        row_index, column = divmod(panel_index, 2)
        x0, y0 = column * panel_width, row_index * panel_height + 65

        def panel_y(value: float) -> float:
            inner = panel_height - top - bottom
            return y0 + top + (y_limit - value) * inner / (2 * y_limit)

        def panel_x(budget: int) -> float:
            inner = panel_width - left - right
            return x0 + left + budgets.index(budget) * inner / (len(budgets) - 1)

        parts.append(f"<text x='{x0 + left}' y='{y0 + 22}' font-family='sans-serif' font-size='14' font-weight='700'>{endpoint.upper()} · {sampler}</text>")
        for tick in (-y_limit, -y_limit / 2, 0, y_limit / 2, y_limit):
            y = panel_y(tick)
            stroke = "#777" if tick == 0 else "#e5e7eb"
            stroke_width = "1.4" if tick == 0 else "1"
            parts.append(f"<line x1='{x0 + left}' y1='{y:.2f}' x2='{x0 + panel_width - right}' y2='{y:.2f}' stroke='{stroke}' stroke-width='{stroke_width}'/>")
            parts.append(f"<text x='{x0 + left - 8}' y='{y + 4:.2f}' text-anchor='end' font-family='sans-serif' font-size='10' fill='#555'>{tick:g}</text>")
        for budget in budgets:
            x = panel_x(budget)
            parts.append(f"<text x='{x:.2f}' y='{y0 + panel_height - 16}' text-anchor='middle' font-family='sans-serif' font-size='10' fill='#555'>{budget}</text>")
        for split in ("test", "ood"):
            subset = [row for row in heldout if row["endpoint"] == endpoint and row["sampler"] == sampler and row["split"] == split]
            means = []
            for budget in budgets:
                values = [row["delta_pp"] for row in subset if row["budget"] == budget]
                means.append((budget, statistics.fmean(values)))
                for value in values:
                    parts.append(f"<circle cx='{panel_x(budget):.2f}' cy='{panel_y(value):.2f}' r='2.1' fill='{colors[split]}' opacity='0.28'/>")
            points = " ".join(f"{panel_x(budget):.2f},{panel_y(value):.2f}" for budget, value in means)
            dash = f" stroke-dasharray='{dashes[split]}'" if dashes[split] else ""
            parts.append(f"<polyline points='{points}' fill='none' stroke='{colors[split]}' stroke-width='2.5'{dash}/>")
            for budget, value in means:
                parts.append(f"<circle cx='{panel_x(budget):.2f}' cy='{panel_y(value):.2f}' r='3.3' fill='{colors[split]}'/>")
        parts.append(f"<text x='{x0 + panel_width / 2}' y='{y0 + panel_height - 1}' text-anchor='middle' font-family='sans-serif' font-size='11'>denoiser calls</text>")
    legend_y = height - 18
    parts.extend(
        [
            f"<line x1='310' y1='{legend_y}' x2='340' y2='{legend_y}' stroke='{colors['test']}' stroke-width='3'/>",
            f"<text x='347' y='{legend_y + 4}' font-family='sans-serif' font-size='11'>ID mean</text>",
            f"<line x1='430' y1='{legend_y}' x2='460' y2='{legend_y}' stroke='{colors['ood']}' stroke-width='3' stroke-dasharray='6 4'/>",
            f"<text x='467' y='{legend_y + 4}' font-family='sans-serif' font-size='11'>OOD mean</text>",
            "</svg>",
        ]
    )
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    analysis_dir = args.run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    paired = load_results(args.run_dir)
    paired_rows = build_paired_rows(paired)
    aggregate_rows = aggregate_paired_rows(paired_rows)
    training_rows = build_training_rows(paired)
    paired_fields = list(paired_rows[0])
    aggregate_fields = list(aggregate_rows[0])
    training_fields = list(training_rows[0])
    write_tsv(analysis_dir / "paired-sampling-deltas.tsv", paired_rows, paired_fields)
    write_tsv(analysis_dir / "aggregate-sampling-deltas.tsv", aggregate_rows, aggregate_fields)
    write_tsv(analysis_dir / "paired-training-diagnostics.tsv", training_rows, training_fields)
    svg_figure(paired_rows, analysis_dir / "heldout-delta-vs-budget.svg")
    summary = {
        "status": "complete",
        "matched_architectures_per_endpoint": 9,
        "training_seed_count": 1,
        "paired_sampling_rows": len(paired_rows),
        "aggregate_sampling_rows": len(aggregate_rows),
        "training_pair_rows": len(training_rows),
        "artifacts": {
            "paired_sampling": str(analysis_dir / "paired-sampling-deltas.tsv"),
            "aggregate_sampling": str(analysis_dir / "aggregate-sampling-deltas.tsv"),
            "training": str(analysis_dir / "paired-training-diagnostics.tsv"),
            "figure": str(analysis_dir / "heldout-delta-vs-budget.svg"),
        },
    }
    (analysis_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
