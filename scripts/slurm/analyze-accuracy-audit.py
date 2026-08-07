#!/usr/bin/env python3
"""Analyze exact-match overlap and prediction diversity in an accuracy audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


HELDOUT_SPLITS = ("test", "ood")


def _decode_digits(tokens: tuple[int, ...]) -> str:
    return "".join(str(token - 7) for token in tokens)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return payload


def _heldout_gidd_loss(result: dict[str, Any]) -> float:
    proper = _load_json(Path(result["proper_eval_result"]))
    values = [
        proper["splits"][split]["diffusion_validation"]["metrics"]["gidd_loss"][
            "mean"
        ]
        for split in HELDOUT_SPLITS
    ]
    return sum(values) / len(values)


def _heldout_records(result: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    return {
        (split, int(record["index"])): record
        for split in HELDOUT_SPLITS
        for record in result["splits"][split]["records"]
    }


def _exact_mcnemar_p(a_only: int, b_only: int) -> float:
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index) for index in range(min(a_only, b_only) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def _pairwise(
    a_id: str,
    a: dict[str, Any],
    b_id: str,
    b: dict[str, Any],
) -> dict[str, Any]:
    a_records = _heldout_records(a)
    b_records = _heldout_records(b)
    if a_records.keys() != b_records.keys():
        raise ValueError(f"held-out record keys differ for {a_id} and {b_id}")
    a_correct: set[tuple[str, int]] = set()
    b_correct: set[tuple[str, int]] = set()
    for key in a_records:
        a_record = a_records[key]
        b_record = b_records[key]
        for field in ("prompt_tokens", "target_tokens", "time_steps"):
            if a_record[field] != b_record[field]:
                raise ValueError(f"{field} differs for {a_id}, {b_id}, {key}")
        if a_record["strict_exact"]:
            a_correct.add(key)
        if b_record["strict_exact"]:
            b_correct.add(key)
    intersection = a_correct & b_correct
    union = a_correct | b_correct
    a_only = len(a_correct - b_correct)
    b_only = len(b_correct - a_correct)
    return {
        "a": a_id,
        "b": b_id,
        "a_correct": len(a_correct),
        "b_correct": len(b_correct),
        "both_correct": len(intersection),
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "union_correct": len(union),
        "union_accuracy": len(union) / len(a_records),
        "correct_set_jaccard": (
            len(intersection) / len(union) if union else None
        ),
        "mcnemar_exact_p": _exact_mcnemar_p(a_only, b_only),
    }


def _prediction_profile(result: dict[str, Any]) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    for split in HELDOUT_SPLITS:
        records = result["splits"][split]["records"]
        outputs = Counter(tuple(record["prediction_tokens"]) for record in records)
        exact_outputs = Counter(
            tuple(record["prediction_tokens"])
            for record in records
            if record["strict_exact"]
        )
        profile[split] = {
            "unique_predictions": len(outputs),
            "top_predictions": [
                {
                    "tokens": list(tokens),
                    "decoded": _decode_digits(tokens),
                    "count": count,
                }
                for tokens, count in outputs.most_common(10)
            ],
            "exact_match_predictions": [
                {
                    "tokens": list(tokens),
                    "decoded": _decode_digits(tokens),
                    "count": count,
                }
                for tokens, count in exact_outputs.most_common()
            ],
        }
    return profile


def main() -> None:
    args = _parse_args()
    result_paths = sorted((args.run_dir / "results").glob("p0-*.json"))
    results = {_load_json(path)["run_id"]: _load_json(path) for path in result_paths}
    if not results:
        raise ValueError(f"no checkpoint results found under {args.run_dir / 'results'}")

    ranked = sorted(
        results,
        key=lambda run_id: (
            results[run_id]["score"]["strict_exact_accuracy"],
            run_id,
        ),
        reverse=True,
    )
    losses = {run_id: _heldout_gidd_loss(result) for run_id, result in results.items()}
    best_loss = min(losses, key=losses.get)
    selected = list(dict.fromkeys([*ranked[:3], best_loss]))

    pairwise_rows = [
        _pairwise(a_id, results[a_id], b_id, results[b_id])
        for a_index, a_id in enumerate(selected)
        for b_id in selected[a_index + 1 :]
    ]
    fieldnames = list(pairwise_rows[0])
    overlap_path = args.run_dir / "results/checkpoint-overlap.tsv"
    with overlap_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(pairwise_rows)

    heldout_size = sum(
        len(results[ranked[0]]["splits"][split]["records"])
        for split in HELDOUT_SPLITS
    )
    oracle_rows = []
    for top_k in (1, 2, 3, 5, 10, 20):
        correct: set[tuple[str, int]] = set()
        for run_id in ranked[:top_k]:
            correct.update(
                key
                for key, record in _heldout_records(results[run_id]).items()
                if record["strict_exact"]
            )
        oracle_rows.append(
            {
                "top_k": top_k,
                "correct": len(correct),
                "accuracy": len(correct) / heldout_size,
            }
        )

    payload = {
        "status": "completed",
        "run_count": len(results),
        "heldout_example_count": heldout_size,
        "selection_warning": (
            "Top-k and oracle results are diagnostic and selected on these held-out "
            "examples; they are not unbiased performance estimates."
        ),
        "ranked_top_10": [
            {
                "run_id": run_id,
                "strict_mean_exact_accuracy": results[run_id]["score"][
                    "strict_exact_accuracy"
                ],
                "heldout_gidd_loss": losses[run_id],
            }
            for run_id in ranked[:10]
        ],
        "best_heldout_gidd_loss": {
            "run_id": best_loss,
            "heldout_gidd_loss": losses[best_loss],
            "strict_mean_exact_accuracy": results[best_loss]["score"][
                "strict_exact_accuracy"
            ],
        },
        "selected_checkpoint_profiles": {
            run_id: _prediction_profile(results[run_id]) for run_id in selected
        },
        "pairwise": pairwise_rows,
        "top_k_strict_oracle": oracle_rows,
        "checkpoint_overlap_tsv": str(overlap_path),
    }
    output_path = args.run_dir / "results/accuracy-diagnostics.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({"output": str(output_path), **payload}, sort_keys=True))


if __name__ == "__main__":
    main()
