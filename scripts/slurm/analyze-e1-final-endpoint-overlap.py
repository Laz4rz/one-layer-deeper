#!/usr/bin/env python3
"""Measure p0/p1 exact-answer overlap in the final eight-seed E1 replay."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any


METRICS = (
    "p0_exact_accuracy",
    "p1_exact_accuracy",
    "both_exact_accuracy",
    "p0_only_accuracy",
    "p1_only_accuracy",
    "either_exact_oracle_accuracy",
    "p1_any_eight_draw_oracle_accuracy",
    "p0_or_p1_any_eight_draw_oracle_accuracy",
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


def load_results(waves: list[Path]) -> dict[tuple[str, int], dict[str, Any]]:
    results: dict[tuple[str, int], dict[str, Any]] = {}
    for wave in waves:
        for path in sorted((wave / "results").glob("*.json")):
            payload = json.loads(path.read_text())
            if "run_config" not in payload:
                continue
            endpoint = payload["run_config"]["DIFFUSION_ENDPOINT"]
            seed = int(payload["run_config"]["TRAINING_SEED"])
            key = (endpoint, seed)
            if key in results:
                raise ValueError(f"duplicate result for {key}")
            results[key] = payload
    return results


def strict_by_index(records: list[dict[str, Any]]) -> dict[int, bool]:
    return {int(record["index"]): bool(record["strict_exact"]) for record in records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", action="append", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if len(args.wave) != 2:
        raise ValueError("exactly two evaluation waves are required")

    results = load_results(args.wave)
    seeds = sorted({seed for _, seed in results})
    if len(seeds) != 8:
        raise ValueError(f"expected eight seeds, found {len(seeds)}")

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        p0 = results[("masked-p0", seed)]
        p1 = results[("uniform-p1", seed)]
        for split in ("test", "ood"):
            p0_correct = strict_by_index(p0["splits"][split]["sample"]["records"])
            p1_draws = [
                strict_by_index(draw["records"])
                for draw in p1["splits"][split]["sampling_validation"]["draws"]
            ]
            if len(p1_draws) != 8:
                raise ValueError(f"expected eight p1 draws for seed={seed}, split={split}")
            indices = sorted(p0_correct)
            if any(sorted(draw) != indices for draw in p1_draws):
                raise ValueError(f"record-index mismatch for seed={seed}, split={split}")

            draw_rows: list[dict[str, float]] = []
            for draw in p1_draws:
                total = len(indices)
                both = sum(p0_correct[index] and draw[index] for index in indices)
                p0_only = sum(p0_correct[index] and not draw[index] for index in indices)
                p1_only = sum(draw[index] and not p0_correct[index] for index in indices)
                draw_rows.append(
                    {
                        "p0_exact_accuracy": sum(p0_correct.values()) / total,
                        "p1_exact_accuracy": sum(draw.values()) / total,
                        "both_exact_accuracy": both / total,
                        "p0_only_accuracy": p0_only / total,
                        "p1_only_accuracy": p1_only / total,
                        "either_exact_oracle_accuracy": (both + p0_only + p1_only) / total,
                    }
                )

            p1_any = {
                index: any(draw[index] for draw in p1_draws)
                for index in indices
            }
            row: dict[str, Any] = {"seed": seed, "split": split, "examples": len(indices)}
            for metric in METRICS[:6]:
                row[metric] = statistics.fmean(draw[metric] for draw in draw_rows)
            row["p1_any_eight_draw_oracle_accuracy"] = sum(p1_any.values()) / len(indices)
            row["p0_or_p1_any_eight_draw_oracle_accuracy"] = sum(
                p0_correct[index] or p1_any[index] for index in indices
            ) / len(indices)
            rows.append(row)

    groups = {
        split: {
            metric: mean_sem([float(row[metric]) for row in rows if row["split"] == split])
            for metric in METRICS
        }
        for split in ("test", "ood")
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_tsv = args.output_dir / "endpoint-overlap-eight-seed.tsv"
    with output_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "status": "completed",
        "training_seeds": seeds,
        "p1_sampling_draws_per_seed": 8,
        "training_seed_is_inference_unit": True,
        "draw_averaged_pair_oracle_requires_answer_and_is_not_deployable": True,
        "any_eight_draw_oracle_requires_answer_and_is_not_deployable": True,
        "groups": groups,
        "rows_tsv": str(output_tsv),
    }
    output_json = args.output_dir / "endpoint-overlap-eight-seed.json"
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
