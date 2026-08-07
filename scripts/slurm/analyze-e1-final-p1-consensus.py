#!/usr/bin/env python3
"""Evaluate answer-free plurality voting over the final p1 eight-draw replay."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


METRICS = (
    "single_draw_exact_accuracy",
    "plurality_uniform_tie_expected_exact_accuracy",
    "plurality_minus_single_draw_exact_accuracy",
    "unique_plurality_winner_fraction",
    "mean_top_vote_fraction",
    "any_eight_draw_oracle_accuracy",
)


def mean_sem(values: list[float]) -> dict[str, Any]:
    std = statistics.stdev(values)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "seed_std": std,
        "seed_sem": std / math.sqrt(len(values)),
        "values": values,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", action="append", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if len(args.wave) != 2:
        raise ValueError("exactly two evaluation waves are required")

    rows: list[dict[str, Any]] = []
    for wave in args.wave:
        for path in sorted((wave / "results").glob("*.json")):
            result = json.loads(path.read_text())
            if result.get("run_config", {}).get("DIFFUSION_ENDPOINT") != "uniform-p1":
                continue
            seed = int(result["run_config"]["TRAINING_SEED"])
            for split in ("test", "ood"):
                draws = result["splits"][split]["sampling_validation"]["draws"]
                if len(draws) != 8:
                    raise ValueError(f"expected eight draws for {path}, {split}")
                by_draw = [
                    {int(record["index"]): record for record in draw["records"]}
                    for draw in draws
                ]
                indices = sorted(by_draw[0])
                single_correct = 0
                plurality_expected_correct = 0.0
                unique_winners = 0
                top_vote_fraction = 0.0
                any_correct = 0
                for index in indices:
                    records = [draw[index] for draw in by_draw]
                    canvases = [tuple(record["sampled_canvas"]) for record in records]
                    counts = Counter(canvases)
                    top_count = max(counts.values())
                    top_canvases = {canvas for canvas, count in counts.items() if count == top_count}
                    strict_by_canvas = {
                        canvas: bool(record["strict_exact"])
                        for canvas, record in zip(canvases, records, strict=True)
                    }
                    single_correct += sum(bool(record["strict_exact"]) for record in records)
                    plurality_expected_correct += statistics.fmean(
                        int(strict_by_canvas[canvas]) for canvas in top_canvases
                    )
                    unique_winners += int(len(top_canvases) == 1)
                    top_vote_fraction += top_count / len(records)
                    any_correct += int(any(record["strict_exact"] for record in records))
                total_examples = len(indices)
                single_accuracy = single_correct / (total_examples * len(draws))
                plurality_accuracy = plurality_expected_correct / total_examples
                rows.append(
                    {
                        "seed": seed,
                        "split": split,
                        "examples": total_examples,
                        "single_draw_exact_accuracy": single_accuracy,
                        "plurality_uniform_tie_expected_exact_accuracy": plurality_accuracy,
                        "plurality_minus_single_draw_exact_accuracy": plurality_accuracy - single_accuracy,
                        "unique_plurality_winner_fraction": unique_winners / total_examples,
                        "mean_top_vote_fraction": top_vote_fraction / total_examples,
                        "any_eight_draw_oracle_accuracy": any_correct / total_examples,
                    }
                )

    seeds = sorted({row["seed"] for row in rows})
    if len(seeds) != 8 or len(rows) != 16:
        raise ValueError(f"expected 8 seeds/16 rows; found {len(seeds)}/{len(rows)}")
    groups = {
        split: {
            metric: mean_sem([float(row[metric]) for row in rows if row["split"] == split])
            for metric in METRICS
        }
        for split in ("test", "ood")
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_tsv = args.output_dir / "p1-consensus-eight-seed.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "status": "completed",
        "training_seeds": seeds,
        "draws": 8,
        "calls_per_draw": 4,
        "total_calls": 32,
        "tie_rule": "uniform random among raw-canvas plurality modes; reported as exact expectation",
        "answer_free_plurality": True,
        "any_draw_oracle_requires_answer_and_is_not_deployable": True,
        "groups": groups,
        "rows_tsv": str(output_tsv),
    }
    output_json = args.output_dir / "p1-consensus-eight-seed.json"
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
