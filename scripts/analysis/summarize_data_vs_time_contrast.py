#!/usr/bin/env python3
"""Extract paired E1 unique-support and training-time contrasts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path("/fsx/mikolaj/runs/one-layer-deeper")
METRICS = (
    "heldout_strict_exact_accuracy",
    "train_strict_exact_accuracy",
    "heldout_normalized_edit_accuracy",
    "heldout_length_exact_accuracy",
    "heldout_gidd_loss",
    "final_training_loss",
)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def rows_for(
    endpoint: str,
    intervention: str,
    multiplier: float,
    delta: dict[str, Any],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        record = delta[metric]
        scale = 100.0 if "accuracy" in metric else 1.0
        values = [scale * float(value) for value in record["values"]]
        rows.append(
            {
                "endpoint": endpoint,
                "intervention": intervention,
                "resource_multiplier": multiplier,
                "metric": metric,
                "mean": scale * float(record["mean"]),
                "seed_sem": scale * float(record["seed_sem"]),
                "unit": "percentage_points" if scale == 100 else "loss",
                "positive_seed_count": sum(value > 0 for value in values),
                "seed_count": len(values),
                "mean_per_resource_doubling": scale
                * float(record["mean"])
                / math.log2(multiplier),
                "seed_sem_per_resource_doubling": scale
                * float(record["seed_sem"])
                / math.log2(multiplier),
                "seed_values": values,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    data = load(
        args.run_root
        / "e1-data-size-eval-balanced-20260805-0708/results/summary.json"
    )
    time = load(
        args.run_root / "e1-training-time-eval-20260805-0702/results/summary.json"
    )
    rows: list[dict[str, object]] = []
    for source_endpoint, endpoint in (("masked-p0", "p0"), ("uniform-p1", "p1")):
        rows.extend(
            rows_for(
                endpoint,
                "unique_support_75_to_600",
                8,
                data["paired_data_size_deltas"][source_endpoint][
                    "train600_minus_train75"
                ],
            )
        )
        for seconds, multiplier in ((300, 5), (900, 15)):
            rows.extend(
                rows_for(
                    endpoint,
                    f"training_time_60_to_{seconds}s",
                    multiplier,
                    time["paired_budget_deltas"][source_endpoint][
                        f"{seconds}s_minus_60s"
                    ],
                )
            )

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output_prefix.with_suffix(".json")
    tsv_path = args.output_prefix.with_suffix(".tsv")
    json_path.write_text(
        json.dumps(
            {
                "contract": {
                    "unique_support": "75 to 600 unique E1 prompts at 600 physical rows and 60 seconds",
                    "training_time": "60 to 300/900 seconds on the same 600 unique E1 prompts",
                    "inference_unit": "four paired training seeds per endpoint and contrast",
                },
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    with tsv_path.open("w", newline="") as handle:
        fieldnames = [name for name in rows[0] if name != "seed_values"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(
            {key: value for key, value in row.items() if key != "seed_values"}
            for row in rows
        )
    print(json.dumps({"json": str(json_path), "tsv": str(tsv_path)}, indent=2))


if __name__ == "__main__":
    main()
