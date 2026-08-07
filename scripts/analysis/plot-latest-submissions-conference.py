#!/usr/bin/env python3
"""Build the latest-submissions conference figure suite from immutable run artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

DEFAULT_FSX_ROOT = Path(
    os.environ.get("ONE_LAYER_DEEPER_RUNS", "/fsx/mikolaj/runs/one-layer-deeper")
)
DEFAULT_DATE = "20260807"
ROOT = DEFAULT_FSX_ROOT
OUT = Path(f"docs/experiments/figures/latest-submissions-{DEFAULT_DATE}")
SRC = {
    "baseline": ROOT / "vanilla-20260803-224459",
    "direct": ROOT / "direct-fixed-loop-stage-c-all-tasks-20260807-040837",
    "dlms": ROOT / "dlms-grid-expansion-e1-20260807-032456",
    "gidd": ROOT / "current-contract-scaling-grid-20260806-050626-eval/results/scaling",
    "recurrent_dlms": ROOT / "recurrent-dlms-pilot-e1-20260807-004934",
    "loopholing_scaling": ROOT / "loopholing-p1-task-scaling-e2-m5-20260807-050344",
    "official": ROOT / "official-contract-endpoint-p1-m4-20260807-075736",
}
TASKS = [f"e{i}" for i in range(1, 6)] + [f"m{i}" for i in range(1, 6)]
EXPECTED_SUBMISSIONS = {
    "baseline_adamw",
    "diffusion_gidd",
    "diffusion_gidd_uniform",
    "diffusion_gidd_uniform_official",
    "dlms",
    "loopholing_dlms",
    "recurrent_dlms",
    "recurrent_forward",
}


def configure(fsx_root, output):
    global ROOT, OUT, SRC
    ROOT = fsx_root
    OUT = output
    SRC = {k: ROOT / v.relative_to(DEFAULT_FSX_ROOT) for k, v in SRC.items()}


BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
GOLD = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
BLACK = "#202124"
GRAY = "#6B7280"
GRID = "#E5E7EB"


def tsv(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def put_tsv(name, rows, fields=None):
    p = OUT / name
    fields = fields or list(rows[0])
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return p


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(fig, stem):
    for ext, kw in [("pdf", {}), ("svg", {}), ("png", {"dpi": 400})]:
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


def panel(ax, s):
    ax.text(
        -0.12, 1.04, s, transform=ax.transAxes, weight="bold", fontsize=10, va="bottom"
    )


def setup():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9CA3AF",
            "axes.linewidth": 0.7,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def mean_sd(x):
    return statistics.mean(x), statistics.stdev(x) if len(x) > 1 else 0


def overview():
    rows = [
        (
            "baseline_adamw",
            "exact",
            "E1–E5, M1–M5",
            "74",
            "official 60/600 s",
            "orientation only",
        ),
        (
            "diffusion_gidd",
            "nearest corrected",
            "E1, E3",
            "17,31,53",
            "2026-08-06 custom replay",
            "not latest-source SHA",
        ),
        (
            "diffusion_gidd_uniform",
            "nearest corrected",
            "E1, E3",
            "17,31,53",
            "2026-08-06 custom replay",
            "not latest-source SHA",
        ),
        (
            "diffusion_gidd_uniform_official",
            "exact",
            "M4",
            "74",
            "official 600 s",
            "endpoint-only objective",
        ),
        ("dlms", "exact", "E1", "74", "custom grid, 60 s", "matched grid only"),
        (
            "loopholing_dlms",
            "exact",
            "E1; E2–M5",
            "74",
            "custom grid/scaling",
            "one training seed",
        ),
        (
            "recurrent_dlms",
            "exact",
            "E1",
            "17",
            "1,000 fixed steps",
            "internal compute diagnostic",
        ),
        (
            "recurrent_forward",
            "exact",
            "E1–E5, M1–M5",
            "17,31,53",
            "official time tiers",
            "selection-biased diagnostics",
        ),
    ]
    data = [
        {
            "submission": a,
            "evidence": b,
            "tasks": c,
            "seeds": d,
            "contract": e,
            "caveat": f,
        }
        for a, b, c, d, e, f in rows
    ]
    put_tsv("figure1_evidence_contract_data.tsv", data)
    fig, ax = plt.subplots(figsize=(7.2, 3.45))
    ax.axis("off")
    cols = [0.01, 0.36, 0.54, 0.69, 0.81]
    heads = ["submission", "source evidence", "tasks", "seeds", "contract / boundary"]
    for x, h in zip(cols, heads):
        ax.text(x, 0.97, h, weight="bold", va="top")
    for i, r in enumerate(data):
        y = 0.88 - i * 0.105
        ax.add_patch(
            plt.Rectangle(
                (0, y - 0.064),
                1,
                0.091,
                color=("#F8FAFC" if i % 2 == 0 else "white"),
                zorder=-1,
            )
        )
        ax.text(cols[0], y, r["submission"], va="top", weight="bold", fontsize=7.3)
        color = ORANGE if r["evidence"].startswith("nearest") else GREEN
        ax.scatter(cols[1] + 0.008, y - 0.012, s=20, color=color)
        ax.text(cols[1] + 0.025, y, r["evidence"], va="top", fontsize=7.1)
        ax.text(cols[2], y, r["tasks"], va="top", fontsize=7.1)
        ax.text(cols[3], y, r["seeds"], va="top", fontsize=7.1)
        ax.text(
            cols[4],
            y,
            r["contract"] + "\n" + r["caveat"],
            va="top",
            fontsize=6.6,
            color=BLACK,
        )
    ax.text(
        0.01,
        0.015,
        "Green: exact selected latest artifact. Orange: nearest corrected campaign evidence; never pooled as latest-source results.",
        fontsize=7,
        color=GRAY,
    )
    save(fig, "figure1_evidence_contract_overview")


def direct():
    raw = tsv(SRC["direct"] / "analysis/seed-results.tsv")
    rows = []
    for r in raw:
        if (
            r["checkpoint_label"] == "f100"
            and r["inference_recurrence"] == r["train_recurrence"]
        ):
            rows.append(
                {
                    "task": r["task_id"],
                    "seed": int(r["seed"]),
                    "train_correct": round(
                        float(r["train_accuracy"]) * int(r["train_total"])
                    ),
                    "train_total": int(r["train_total"]),
                    "train_accuracy": float(r["train_accuracy"]),
                    "test_correct": round(
                        float(r["test_accuracy"]) * int(r["test_total"])
                    ),
                    "test_total": int(r["test_total"]),
                    "test_accuracy": float(r["test_accuracy"]),
                    "ood_correct": round(
                        float(r["ood_accuracy"]) * int(r["ood_total"])
                    ),
                    "ood_total": int(r["ood_total"]),
                    "ood_accuracy": float(r["ood_accuracy"]),
                    "train_recurrence": int(r["train_recurrence"]),
                }
            )
    require(
        len(rows) == 30
        and {(r["task"], r["seed"]) for r in rows}
        == {(t, s) for t in TASKS for s in (17, 31, 53)},
        "direct final/native coverage",
    )
    require(
        all(
            r[f"{split}_total"] > 0
            and 0 <= r[f"{split}_correct"] <= r[f"{split}_total"]
            for r in rows
            for split in ("train", "test", "ood")
        ),
        "invalid recurrent-forward denominator",
    )
    base = {}
    for t in TASKS:
        with (SRC["baseline"] / "results" / f"{t}.json").open() as f:
            d = json.load(f)
        e = d["seeds"][0]["evaluation"]
        base[t] = {
            k: (v["correct_examples"], v["example_count"], v["exact_accuracy"])
            for k, v in e.items()
        }
    out = []
    for r in rows:
        for split in ("train", "test", "ood"):
            out.append(
                {
                    "method": "recurrent_forward",
                    "task": r["task"],
                    "seed": r["seed"],
                    "split": split,
                    "correct": r[f"{split}_correct"],
                    "total": r[f"{split}_total"],
                    "accuracy": r[f"{split}_accuracy"],
                    "recurrence": r["train_recurrence"],
                }
            )
    for t in TASKS:
        for split in ("test", "ood"):
            c, n, a = base[t][split]
            out.append(
                {
                    "method": "baseline_adamw",
                    "task": t,
                    "seed": 74,
                    "split": split,
                    "correct": c,
                    "total": n,
                    "accuracy": a,
                    "recurrence": "",
                }
            )
    put_tsv("figure2_fit_generalization_data.tsv", out)
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.2, 4.15), gridspec_kw={"width_ratios": [0.8, 1.45]}
    )
    ys = np.arange(10)[::-1]
    for y, t in zip(ys, TASKS):
        vals = [100 * r["train_accuracy"] for r in rows if r["task"] == t]
        m, sd = mean_sd(vals)
        a.scatter(vals, [y - 0.14, y, y + 0.14], s=12, color=BLUE, alpha=0.35)
        a.errorbar(m, y, xerr=sd, fmt="o", color=BLUE, capsize=2, ms=4)
    a.set(
        xlim=(-4, 104),
        yticks=ys,
        yticklabels=[x.upper() for x in TASKS],
        xlabel="Full-train strict accuracy (%)",
    )
    a.grid(axis="x")
    panel(a, "A")
    offsets = {"test": -0.12, "ood": 0.12}
    for y, t in zip(ys, TASKS):
        for split, color, mark in [("test", BLUE, "o"), ("ood", ORANGE, "s")]:
            vals = [100 * r[f"{split}_accuracy"] for r in rows if r["task"] == t]
            m, sd = mean_sd(vals)
            b.scatter(
                vals,
                [y + offsets[split] + q for q in (-0.045, 0, 0.045)],
                s=10,
                color=color,
                alpha=0.3,
            )
            b.errorbar(
                m, y + offsets[split], xerr=sd, fmt=mark, color=color, capsize=2, ms=4
            )
            ba = 100 * base[t][split][2]
            b.scatter(
                ba,
                y + offsets[split],
                marker="^",
                facecolors="none",
                edgecolors=color,
                s=28,
                lw=1,
            )
    b.set(
        yticks=ys,
        yticklabels=[x.upper() for x in TASKS],
        xlabel="Held-out strict accuracy (%)",
    )
    b.grid(axis="x")
    panel(b, "B")
    b.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                color=BLUE,
                label="ID test: recurrent mean ± descriptive SD",
            ),
            Line2D(
                [],
                [],
                marker="s",
                color=ORANGE,
                label="OOD: recurrent mean ± descriptive SD",
            ),
            Line2D(
                [],
                [],
                marker="^",
                mfc="none",
                color=GRAY,
                label="AdamW, seed 74 orientation",
            ),
        ],
        loc="lower right",
    )
    fig.subplots_adjust(wspace=0.32)
    save(fig, "figure2_direct_fit_vs_generalization")


def dlms():
    rows = tsv(SRC["dlms"] / "analysis/merged-accuracy-summary.tsv")
    div = tsv(SRC["dlms"] / "analysis/divergence-cells.tsv")
    keyfields = [
        "endpoint",
        "learning_rate",
        "width",
        "depth",
        "pad_loss_weight",
        "sampler",
        "split",
    ]
    relevant = [r for r in rows if r["implementation"] in ("dlms", "loopholing_dlms")]
    require(
        len(relevant)
        == len({(r["implementation"], *(r[x] for x in keyfields)) for r in relevant}),
        "duplicate DLMS implementation/grid/split row",
    )
    maps = defaultdict(dict)
    for r in relevant:
        maps[tuple(r[x] for x in keyfields)][r["implementation"]] = r
    matched = []
    for k, v in maps.items():
        if set(v) == {"dlms", "loopholing_dlms"}:
            a, b = v["dlms"], v["loopholing_dlms"]
            matched.append(
                dict(zip(keyfields, k))
                | {
                    "plain_run_id": a["run_id"],
                    "loopholing_run_id": b["run_id"],
                    "plain_correct": a["correct"],
                    "loopholing_correct": b["correct"],
                    "total": a["total"],
                    "plain_accuracy": a["strict_exact_accuracy"],
                    "loopholing_accuracy": b["strict_exact_accuracy"],
                    "delta_accuracy": float(b["strict_exact_accuracy"])
                    - float(a["strict_exact_accuracy"]),
                }
            )
    require(
        len(matched) == 5556, f"expected 5,556 matched split cells, got {len(matched)}"
    )
    require(
        len({tuple(r[x] for x in keyfields[:-2]) for r in matched}) == 926,
        "expected 926 complete DLMS configurations",
    )
    require(
        all(
            int(r["total"])
            == int(maps[tuple(r[x] for x in keyfields)]["loopholing_dlms"]["total"])
            for r in matched
        ),
        "DLMS matched denominators differ",
    )
    require(len(div) == 37, f"expected 37 divergences, got {len(div)}")
    put_tsv("figure3_matched_dlms_data.tsv", matched)
    put_tsv("figure3_divergences.tsv", div)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=False)
    train_limit = math.ceil(
        1.08
        * max(abs(100 * x["delta_accuracy"]) for x in matched if x["split"] == "train")
    )
    heldout_limit = math.ceil(
        1.08
        * max(
            abs(100 * x["delta_accuracy"])
            for x in matched
            if x["split"] in ("test", "ood")
        )
    )
    for ax, split, L in zip(axes, ("train", "test", "ood"), ("A", "B", "C")):
        groups = [(ep, sa) for ep in ("p0", "p1") for sa in ("adaptive", "ancestral")]
        for j, (ep, sa) in enumerate(groups):
            vals = [
                100 * x["delta_accuracy"]
                for x in matched
                if x["split"] == split and x["endpoint"] == ep and x["sampler"] == sa
            ]
            if not vals:
                continue
            jitter = np.linspace(-0.16, 0.16, len(vals))
            ax.scatter(
                np.full(len(vals), j) + jitter,
                vals,
                s=5,
                alpha=0.2,
                color=BLUE if ep == "p0" else GREEN,
                rasterized=True,
            )
            ax.scatter(
                j,
                statistics.median(vals),
                s=35,
                color=BLUE if ep == "p0" else GREEN,
                edgecolor="white",
                zorder=4,
            )
        limit = train_limit if split == "train" else heldout_limit
        ax.set_ylim(-limit, limit)
        ax.axhline(0, color=BLACK, lw=0.7)
        ax.set_xticks(
            range(4), ["p0\nadapt.", "p0\nances.", "p1\nadapt.", "p1\nances."]
        )
        ax.grid(axis="y")
        ax.set_title(split.upper())
        panel(ax, L)
    axes[0].set_ylabel("Loopholing − plain strict accuracy (percentage points)")
    fig.text(
        0.01,
        0.01,
        f"Complete matched cells only; dots are grid cells, median is large marker. {len(div)} divergent training cells are omitted, not encoded as zero.",
        fontsize=6.8,
        color=GRAY,
    )
    fig.subplots_adjust(bottom=0.23, wspace=0.14)
    save(fig, "figure3_matched_dlms_vs_loopholing")


def gidd():
    runs = tsv(SRC["gidd"] / "runs.tsv")
    best = tsv(SRC["gidd"] / "best-overall.tsv")
    chosen = []
    for z in best:
        if z["task"] not in ("e1", "e3"):
            continue
        mm = [
            r
            for r in runs
            if r["task"] == z["task"]
            and r["endpoint"] == z["endpoint"]
            and r["depth"] == z["depth"]
            and r["width"] == z["width"]
            and math.isclose(
                float(r["learning_rate"]), float(z["learning_rate"]), rel_tol=1e-8
            )
        ]
        require(len(mm) == 3, f"GIDD seed coverage {z['task']} {z['endpoint']}")
        for r in mm:
            chosen.append(
                {
                    k: r[k]
                    for k in (
                        "run_id",
                        "task",
                        "endpoint",
                        "seed",
                        "depth",
                        "width",
                        "learning_rate",
                        "train_strict",
                        "test_strict",
                        "ood_strict",
                        "heldout_strict",
                        "heldout_example_draw_count",
                    )
                }
            )
    require(len(chosen) == 12, "GIDD selected coverage")
    expected_draws = {
        ("e1", "masked-p0"): 250,
        ("e1", "uniform-p1"): 2000,
        ("e3", "masked-p0"): 1600,
        ("e3", "uniform-p1"): 12800,
    }
    require(
        all(
            int(r["heldout_example_draw_count"])
            == expected_draws[(r["task"], r["endpoint"])]
            for r in chosen
        ),
        "unexpected GIDD replay denominator",
    )
    put_tsv("figure4_corrected_gidd_data.tsv", chosen)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75))
    for ax, t, L in zip(axes, ("e1", "e3"), ("A", "B")):
        for j, (ep, c) in enumerate((("masked-p0", ORANGE), ("uniform-p1", GREEN))):
            rr = [r for r in chosen if r["task"] == t and r["endpoint"] == ep]
            for metric, off, mk in (
                ("train_strict", -0.12, "o"),
                ("heldout_strict", 0.12, "s"),
            ):
                v = [100 * float(r[metric]) for r in rr]
                m, sd = mean_sd(v)
                ax.scatter(
                    np.array([j] * 3) + off + np.array([-0.035, 0, 0.035]),
                    v,
                    s=12,
                    color=c,
                    alpha=0.35,
                )
                ax.errorbar(j + off, m, yerr=sd, fmt=mk, color=c, capsize=2, ms=4)
        ax.set_xticks([0, 1], ["masked p0", "uniform p1"])
        ax.set_ylabel("Strict accuracy (%)")
        ax.set_title(t.upper())
        ax.grid(axis="y")
        panel(ax, L)
    axes[1].legend(
        handles=[
            Line2D([], [], marker="o", color=GRAY, label="train"),
            Line2D([], [], marker="s", color=GRAY, label="equal-weight ID/OOD"),
        ]
    )
    fig.text(
        0.01,
        0.045,
        "Nearest corrected 2026-08-06 evidence; replay draws/seed: E1 p0/p1 = 250/2,000; E3 = 1,600/12,800.\nSD is descriptive across 3 seeds under unequal endpoint replay sizes; these are not current-source runs.",
        fontsize=6.8,
        color=ORANGE,
    )
    fig.subplots_adjust(bottom=0.25, wspace=0.28)
    save(fig, "figure4_corrected_gidd_reference")


def recurrent():
    rr = tsv(SRC["recurrent_dlms"] / "evaluation-summary.tsv")
    heldout = [r for r in rr if r["split"] in ("test", "ood")]
    heldout_keys = [
        (r["run_id"], r["sampler"], r["inner_recurrence"], r["outer_steps"], r["split"])
        for r in heldout
    ]
    require(
        len(heldout) == 1632 and len(set(heldout_keys)) == 1632,
        "unexpected or duplicate recurrent-DLMS held-out rows",
    )
    by = defaultdict(dict)
    for r in heldout:
        if r["split"] in ("test", "ood"):
            by[(r["run_id"], r["sampler"], r["inner_recurrence"], r["outer_steps"])][
                r["split"]
            ] = r
    data = []
    for k, v in by.items():
        if set(v) == {"test", "ood"}:
            r = v["test"]
            data.append(
                {
                    "run_id": k[0],
                    "endpoint": r["endpoint"],
                    "variant": r["variant"],
                    "sampler": r["sampler"],
                    "train_inner_recurrence": r["train_inner_recurrence"],
                    "inference_inner_recurrence": r["inner_recurrence"],
                    "outer_steps": r["outer_steps"],
                    "physical_block_evaluations": r["physical_block_evaluations"],
                    "test_correct": v["test"]["correct"],
                    "test_total": v["test"]["total"],
                    "ood_correct": v["ood"]["correct"],
                    "ood_total": v["ood"]["total"],
                    "heldout_equal_weight_accuracy": (
                        float(v["test"]["strict_accuracy"])
                        + float(v["ood"]["strict_accuracy"])
                    )
                    / 2,
                }
            )
    require(
        len(data) == 816
        and len(
            {
                (
                    r["run_id"],
                    r["sampler"],
                    r["inference_inner_recurrence"],
                    r["outer_steps"],
                )
                for r in data
            }
        )
        == 816,
        f"recurrent pairs {len(data)}",
    )
    require(
        all(int(r["test_total"]) == 150 and int(r["ood_total"]) == 100 for r in data),
        "unexpected recurrent-DLMS denominators",
    )
    put_tsv("figure5_recurrent_dlms_compute_data.tsv", data)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, ep, L in zip(axes, ("p0", "p1"), ("A", "B")):
        for variant, c, mk in (("standard", BLUE, "o"), ("loopholing", PURPLE, "s")):
            q = [
                r
                for r in data
                if r["endpoint"] == ep
                and r["variant"] == variant
                and r["sampler"] == "adaptive"
            ]
            xs = sorted({int(r["physical_block_evaluations"]) for r in q})
            ys = [
                100
                * max(
                    float(r["heldout_equal_weight_accuracy"])
                    for r in q
                    if int(r["physical_block_evaluations"]) == x
                )
                for x in xs
            ]
            ax.plot(xs, ys, marker=mk, color=c, lw=1, label=variant)
        ax.set_xscale("log", base=2)
        ax.grid()
        ax.set_xlabel("Physical block evaluations")
        ax.set_title(ep)
        panel(ax, L)
    axes[0].set_ylabel("Best held-out strict accuracy (%)")
    axes[1].legend()
    fig.text(
        0.01,
        0.01,
        "One seed; adaptive-sampler upper envelope across trained/inference settings. Fixed 1,000-step pilot; descriptive compute diagnostic only.",
        fontsize=6.8,
        color=GRAY,
    )
    fig.subplots_adjust(bottom=0.22, wspace=0.15)
    save(fig, "figure5_recurrent_dlms_compute")


def scaling():
    raw = tsv(SRC["loopholing_scaling"] / "analysis/figure-data.tsv")
    data = [r for r in raw if r["sampler"] == "adaptive"]
    tasks = [f"e{i}" for i in range(2, 6)] + [f"m{i}" for i in range(1, 6)]
    widths = sorted({r["width"] for r in data}, key=int)
    expected = {
        (t, w, split)
        for t in tasks
        for w in widths
        for split in ("train", "test", "ood")
    }
    require(
        len(widths) == 4
        and {(r["task"], r["width"], r["split"]) for r in data} == expected
        and len(data) == len(expected),
        "scaling task/width/split coverage",
    )
    require(
        all(
            int(r["total"]) > 0 and 0 <= int(r["correct"]) <= int(r["total"])
            for r in data
        ),
        "invalid scaling denominator",
    )
    put_tsv("figure6_loopholing_scaling_data.tsv", data)
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.2))
    params = sorted({int(r["parameters"]) for r in data})
    param_labels = ["0.27M", "0.68M", "2.1M", "7.3M"]
    for idx, (ax, t) in enumerate(zip(axes.flat, tasks)):
        for split, c, mk in (
            ("train", GRAY, "o"),
            ("test", BLUE, "s"),
            ("ood", ORANGE, "^"),
        ):
            q = sorted(
                [r for r in data if r["task"] == t and r["split"] == split],
                key=lambda z: int(z["width"]),
            )
            ax.scatter(
                [int(r["parameters"]) for r in q],
                [float(r["accuracy_percent"]) for r in q],
                color=c,
                marker=mk,
                s=22,
                label=split,
            )
        ax.set_xscale("log")
        ax.set_xticks(params, param_labels if idx >= 6 else [])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
        ax.set_title(t.upper(), loc="left", weight="bold")
        if idx % 3 == 0:
            ax.set_ylabel("Strict accuracy (%)")
        if idx >= 6:
            ax.set_xlabel("Parameters")
    axes.flat[-1].legend(loc="upper right")
    fig.text(
        0.01,
        0.01,
        "Independent one-seed width runs (seed 74); points are not connected. Exact correct/total values are in figure data; no training-seed uncertainty.",
        fontsize=6.8,
        color=GRAY,
    )
    fig.subplots_adjust(bottom=0.1, hspace=0.42, wspace=0.3)
    save(fig, "figure6_loopholing_harder_task_scaling")


def official():
    with (SRC["official"] / "result.json").open() as f:
        d = json.load(f)
    s = d["seeds"][0]
    trace = [x for x in d["structured_metrics"] if x["type"] == "train"]
    rows = [
        {
            "kind": "train_trace",
            "elapsed_seconds": x["elapsed_seconds"],
            "step": x["step"],
            "correct": 0,
            "total": "",
            "accuracy": x["exact_accuracy"],
            "loss_logged": x["loss"],
        }
        for x in trace
    ]
    for split, e in s["evaluation"].items():
        rows.append(
            {
                "kind": split,
                "elapsed_seconds": "",
                "step": "",
                "correct": e["correct_examples"],
                "total": e["example_count"],
                "accuracy": e["exact_accuracy"],
                "loss_logged": e["loss"],
            }
        )
    for fam, key in (("seen-N", "rungs"), ("OOD-N", "ood_n_rungs")):
        for r in s["depth_profile"][key]:
            rows.append(
                {
                    "kind": fam,
                    "elapsed_seconds": "",
                    "step": r["time_steps"],
                    "correct": r["correct_examples"],
                    "total": r["example_count"],
                    "accuracy": r["exact_accuracy"],
                    "loss_logged": "",
                }
            )
    require(
        len(trace) == 133 and trace[-1]["step"] == 13160,
        "unexpected official trace coverage",
    )
    require(
        s["seed"] == 74 and len(d["seeds"]) == 1, "unexpected official seed coverage"
    )
    require(
        all(
            int(s["evaluation"][x]["correct_examples"]) == 0
            and int(s["evaluation"][x]["example_count"]) == 9000
            for x in ("test", "ood")
        ),
        "unexpected official held-out outcome/denominator",
    )
    require(
        all(
            len(s["depth_profile"][key]) == 7
            and all(
                int(r["correct_examples"]) == 0 and int(r["example_count"]) == 768
                for r in s["depth_profile"][key]
            )
            for key in ("rungs", "ood_n_rungs")
        ),
        "unexpected official depth coverage",
    )
    put_tsv("figure7_official_endpoint_data.tsv", rows)
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    a.plot(
        [x["elapsed_seconds"] for x in trace],
        [100 * x["exact_accuracy"] for x in trace],
        color=BLUE,
    )
    a.scatter([s["training_seconds"]], [0], color=BLUE, s=18)
    a.set(
        xlabel="Training elapsed (s)",
        ylabel="Logged train exact accuracy (%)",
        ylim=(-0.02, 0.22),
    )
    a.grid()
    panel(a, "A")
    a.text(
        0.04,
        0.82,
        f"13,160 steps\nfinal objective = {s['final_train_loss']:.2e}",
        transform=a.transAxes,
        va="top",
    )
    cats = ["test", "OOD", "seen-N\nT=1…64", "OOD-N\nT=1…64"]
    ns = [9000, 9000, 768 * 7, 768 * 7]
    b.scatter(range(4), [0] * 4, color=ORANGE, s=35)
    b.set(xticks=range(4), xticklabels=cats, ylabel="Correct examples", ylim=(-10, 130))
    b.grid(axis="y")
    panel(b, "B")
    for i, n in enumerate(ns):
        b.annotate(
            f"0 / {n:,}",
            (i, 0),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )
    fig.text(
        0.01,
        0.01,
        "Exact official evaluator contract. Structured trajectory logged loss=0 throughout; only the final objective is available, so no unsupported loss curve is drawn.",
        fontsize=6.8,
        color=GRAY,
    )
    fig.subplots_adjust(bottom=0.25, wspace=0.3)
    save(fig, "figure7_official_endpoint_outcome")


def metadata():
    source_files = {
        **{
            f"baseline_{t}_result": SRC["baseline"] / "results" / f"{t}.json"
            for t in TASKS
        },
        "direct_seed_results": SRC["direct"] / "analysis/seed-results.tsv",
        "dlms_merged": SRC["dlms"] / "analysis/merged-accuracy-summary.tsv",
        "dlms_divergence": SRC["dlms"] / "analysis/divergence-cells.tsv",
        "gidd_runs": SRC["gidd"] / "runs.tsv",
        "gidd_best": SRC["gidd"] / "best-overall.tsv",
        "recurrent_evaluation": SRC["recurrent_dlms"] / "evaluation-summary.tsv",
        "loopholing_scaling": SRC["loopholing_scaling"] / "analysis/figure-data.tsv",
        "official_result": SRC["official"] / "result.json",
    }
    submission_paths = list(Path("submissions").glob("*/submission.py"))
    require(
        {p.parent.name for p in submission_paths} == EXPECTED_SUBMISSIONS
        and len(submission_paths) == 8,
        "expected exactly the eight submission sources",
    )
    submissions = {
        p.parent.name: {"path": str(p.resolve()), "sha256": sha(p)}
        for p in submission_paths
    }
    snapshots = sorted((SRC["direct"] / "checkpoints").glob("*/submission.py"))
    require(
        len(snapshots) == 30,
        f"expected 30 selected recurrent-forward snapshots, got {len(snapshots)}",
    )
    snapshot_sources = {
        p.parent.name: {"path": str(p), "sha256": sha(p)} for p in snapshots
    }
    prov = {
        "generated_by": str(Path(__file__).resolve()),
        "fsx_root": str(ROOT),
        "output_directory": str(OUT),
        "sources": {
            k: {"path": str(v), "sha256": sha(v)} for k, v in source_files.items()
        },
        "submission_sources": submissions,
        "selected_recurrent_forward_snapshots": snapshot_sources,
        "snapshot_note": "Checkpoint submission.py snapshots are hashed because they embed per-run experiment knobs and therefore can legitimately differ from the normalized current local recurrent_forward/submission.py hash.",
        "gidd_replay_draws_per_seed": {
            "e1_masked-p0": 250,
            "e1_uniform-p1": 2000,
            "e3_masked-p0": 1600,
            "e3_uniform-p1": 12800,
        },
        "contracts": {
            "diffusion_gidd": "nearest corrected 2026-08-06 evidence; not a current local-source run",
            "diffusion_gidd_uniform": "nearest corrected 2026-08-06 evidence; not a current local-source run",
            "baseline_adamw": "exact selected artifact; seed-74 orientation only",
            "recurrent_forward": "exact selected artifacts and 30 hashed configured snapshots; three seeds; public-split selection bias",
            "dlms_vs_loopholing": "exact selected artifacts; matched E1 grid; one seed; divergences omitted not zero",
            "recurrent_dlms": "exact selected artifact; fixed-step one-seed internal diagnostic",
            "loopholing_scaling": "exact selected artifact; one seed and fixed E1-selected LR",
            "official_endpoint": "exact selected artifact and official evaluator; endpoint-only objective",
        },
    }
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    readme = f"""# Latest submissions figure suite ({OUT.name.removeprefix("latest-submissions-")})

Reproducible conference-style figures covering all eight submission types without pooling incompatible contracts. Figures 1–4 form the concise main suite; Figures 5–7 are diagnostics.

- **Figure 1:** evidence/contract overview. Green means an exact selected latest artifact, not byte identity with normalized local source; Orange GIDD rows are nearest corrected 2026-08-06 evidence.
- **Figure 2:** exact recurrent-forward Stage-C full-train versus ID/OOD results, three raw seeds and descriptive SD; exact AdamW seed-74 orientation.
- **Figure 3:** exact matched E1 plain-DLMS versus Loopholing grid deltas. Train and held-out panels use separate symmetric scales; divergences are separate and never zero-filled.
- **Figure 4:** selected corrected p0/p1 E1/E3 campaign reference. Replay draws per seed are E1 p0/p1 250/2,000 and E3 1,600/12,800; SDs are descriptive across three seeds under these unequal endpoint replay sizes.
- **Figure 5:** exact recurrent-DLMS adaptive compute envelopes (one seed, fixed steps).
- **Figure 6:** exact Loopholing harder-task width scaling (one seed; unconnected points; accuracy axes anchored at zero).
- **Figure 7:** exact official endpoint-only M4 trajectory/outcome and depth certification.

Every figure has PDF, editable SVG, and 400-dpi PNG. Exact plotted data are adjacent TSV files. `provenance.json` records immutable artifact hashes, all eight local submission hashes, all 30 selected recurrent-forward configured snapshot hashes, and contract caveats. Snapshot files embed experiment knobs and need not hash identically to the normalized local submission. Public ID/OOD data informed selection in several campaigns; these are diagnostics, not independent hidden-test estimates.

## Data dependency and regeneration

The immutable run tree defaults to `/fsx/mikolaj/runs/one-layer-deeper`, so that mount must be available. Override it with `--fsx-root` or `ONE_LAYER_DEEPER_RUNS`. The output defaults to `docs/experiments/figures/latest-submissions-20260807`; use `--output-date YYYYMMDD` or the full `--output-dir` path.

```bash
uv run python scripts/analysis/plot-latest-submissions-conference.py --force
uv run python scripts/analysis/plot-latest-submissions-conference.py --fsx-root /path/to/runs --output-date 20260807 --force
```

The script validates expected names, seed/grid coverage, pair counts, and denominators. Without `--force` it refuses an existing output. With `--force`, it first verifies the target directory name starts with `latest-submissions-`, then removes and recreates that suite directory so stale files cannot survive. Verify outputs from the suite directory with `sha256sum -c SHA256SUMS`.
"""
    (OUT / "README.md").write_text(readme)
    files = sorted(p for p in OUT.iterdir() if p.name != "SHA256SUMS")
    (OUT / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))


def clean_output(force):
    if not OUT.exists():
        return
    if not force:
        raise SystemExit(f"refusing to overwrite {OUT}; use --force")
    require(not OUT.is_symlink(), f"refusing to replace symlink output: {OUT}")
    resolved = OUT.resolve()
    require(
        resolved.name.startswith("latest-submissions-")
        and resolved.name != "latest-submissions-",
        f"unsafe --force target: {resolved}",
    )
    require(
        resolved.is_dir(),
        f"unsafe output type: {resolved}",
    )
    shutil.rmtree(resolved)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fsx-root", type=Path, default=DEFAULT_FSX_ROOT)
    ap.add_argument(
        "--output-date",
        default=DEFAULT_DATE,
        help="YYYYMMDD suffix for the default output directory",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        help="full output path; basename must start latest-submissions-",
    )
    args = ap.parse_args()
    require(
        args.output_date.isdigit() and len(args.output_date) == 8,
        "--output-date must be YYYYMMDD",
    )
    output = args.output_dir or Path(
        f"docs/experiments/figures/latest-submissions-{args.output_date}"
    )
    require(
        output.name.startswith("latest-submissions-")
        and output.name != "latest-submissions-",
        "output basename must start latest-submissions-",
    )
    configure(args.fsx_root, output)
    clean_output(args.force)
    OUT.mkdir(parents=True)
    setup()
    overview()
    direct()
    dlms()
    gidd()
    recurrent()
    scaling()
    official()
    metadata()
    print(OUT)


if __name__ == "__main__":
    main()
