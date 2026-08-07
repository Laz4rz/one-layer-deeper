#!/usr/bin/env python3
"""Generate the confirmed one-seed E1 architecture/recurrence Stage B grid."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SELECTED_LEARNING_RATES = {
    "feedforward": 1e-3,
    "fixed_loop": 3e-4,
    "ut_act": 1e-4,
    "deq": 1e-3,
    "deep_thinking_recall": 3e-4,
    "huginn": 1e-4,
    "dlm_p0": 3e-5,
    "lddm_p0": 3e-5,
    "dlm_p1": 1e-4,
    "lddm_p1": 3e-5,
}

LR_LABELS = {3e-5: "3em5", 1e-4: "1em4", 3e-4: "3em4", 1e-3: "1em3"}
HEADS = {128: 4, 256: 8, 512: 8}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--selection-output", required=True, type=Path)
    parser.add_argument("--direct-stage-a", required=True)
    parser.add_argument("--comparator-stage-a", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for width in (128, 256, 512):
        lr = SELECTED_LEARNING_RATES["feedforward"]
        for depth in (1, 2, 4, 8, 16):
            rows.append(
                {
                    "run_id": f"b_ff_w{width}_d{depth}_lr{LR_LABELS[lr]}",
                    "model_kind": "direct",
                    "family": "feedforward",
                    "variant": "untied_depth",
                    "width": width,
                    "blocks": depth,
                    "recurrence": 1,
                    "heads": HEADS[width],
                    "learning_rate": lr,
                }
            )

    recurrent = (
        ("fixed_loop", "fixed", "shared_fixed"),
        ("ut_act", "act", "act"),
        ("deq", "deq", "implicit"),
        ("deep_thinking_recall", "dt", "ipt"),
        ("huginn", "huginn", "truncated_random_depth"),
    )
    for family, short_name, variant in recurrent:
        lr = SELECTED_LEARNING_RATES[family]
        for width in (128, 256, 512):
            for blocks in (1, 2):
                for recurrence in (2, 4, 8):
                    rows.append(
                        {
                            "run_id": (
                                f"b_{short_name}_w{width}_b{blocks}_r{recurrence}_"
                                f"lr{LR_LABELS[lr]}"
                            ),
                            "model_kind": "direct",
                            "family": family,
                            "variant": variant,
                            "width": width,
                            "blocks": blocks,
                            "recurrence": recurrence,
                            "heads": HEADS[width],
                            "learning_rate": lr,
                        }
                    )

    for endpoint in ("p0", "p1"):
        for variant, prefix in (("standard", "dlm"), ("loopholing", "lddm")):
            key = f"{prefix}_{endpoint}"
            lr = SELECTED_LEARNING_RATES[key]
            for width in (128, 256, 512):
                for depth in (2, 4, 8):
                    rows.append(
                        {
                            "run_id": (
                                f"b_{key}_w{width}_d{depth}_lr{LR_LABELS[lr]}"
                            ),
                            "model_kind": "dlm",
                            "family": endpoint,
                            "variant": variant,
                            "width": width,
                            "blocks": depth,
                            "recurrence": 0,
                            "heads": HEADS[width],
                            "learning_rate": lr,
                        }
                    )

    if len(rows) != 141:
        raise AssertionError(f"expected 141 Stage B rows, got {len(rows)}")
    fields = [
        "run_id", "model_kind", "family", "variant", "width", "blocks",
        "recurrence", "heads", "learning_rate",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    selection = {
        "selection_rule": (
            "Maximize mean local ID-test/OOD strict accuracy at native training "
            "compute; break ties with strict train accuracy. DLM/LDDM variants "
            "whose adaptive four-step results tied at zero use their best measured "
            "sampler-budget mean. One Stage B seed (17)."
        ),
        "selected_learning_rates": SELECTED_LEARNING_RATES,
        "direct_stage_a": args.direct_stage_a,
        "comparator_stage_a": args.comparator_stage_a,
        "widths": [128, 256, 512],
        "recurrent_physical_blocks": [1, 2],
        "train_recurrences": [2, 4, 8],
        "feedforward_depths": [1, 2, 4, 8, 16],
        "seed": 17,
        "steps": 1000,
        "row_count": len(rows),
    }
    args.selection_output.write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
