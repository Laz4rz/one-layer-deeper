#!/usr/bin/env python3
"""Audit zero- versus random-output initialization from retained sample records."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
from typing import Any, Callable


TASKS = ("e1", "e3")
ENDPOINTS = ("p0", "p1")
SEEDS = (17, 31)
SPLITS = ("train", "test", "ood")
SCOPES = {"train": ("train",), "heldout": ("test", "ood"), "all": SPLITS}
DIGIT_IDS = frozenset(range(7, 17))
INTERNAL_EOS = 17
INTERNAL_PAD = 18
INTERNAL_MASK = 19
TOKEN_NAMES = {
    0: "<PUBLIC_PAD>",
    1: "<BOS>",
    2: "<N>",
    3: "<X>",
    4: "<T>",
    5: "<ANS>",
    6: "<PUBLIC_EOS>",
    INTERNAL_EOS: "<EOS>",
    INTERNAL_PAD: "<PAD>",
    INTERNAL_MASK: "<MASK>",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--candidate-root", required=True, type=Path)
    parser.add_argument("--reference-label", required=True)
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--reference-name", default="reference")
    parser.add_argument("--candidate-name", default="candidate")
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def _stem(task: str, endpoint: str, seed: int, label: str) -> str:
    return f"{endpoint}-{task}-{label}-seed{seed}"


def _decode(tokens: list[int]) -> str:
    if not tokens:
        return "<EMPTY>"
    return "".join(
        str(token - 7) if token in DIGIT_IDS else TOKEN_NAMES.get(token, f"<{token}>")
        for token in tokens
    )


def _before_eos(canvas: list[int]) -> list[int]:
    return canvas[: canvas.index(INTERNAL_EOS)] if INTERNAL_EOS in canvas else canvas


def _result_map(args: argparse.Namespace) -> dict[tuple[str, str, int, str], dict]:
    results: dict[tuple[str, str, int, str], dict] = {}
    for task in TASKS:
        for endpoint in ENDPOINTS:
            for seed in SEEDS:
                for variant, root, label in (
                    ("zero", args.reference_root, args.reference_label),
                    ("random", args.candidate_root, args.candidate_label),
                ):
                    stem = _stem(task, endpoint, seed, label)
                    results[(task, endpoint, seed, variant)] = _load(
                        root / "results" / f"{stem}.json"
                    )
    return results


def _observations(
    results: dict[tuple[str, str, int, str], dict],
    task: str,
    endpoint: str,
    variant: str,
    splits: tuple[str, ...],
    seeds: tuple[int, ...] = SEEDS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    observations: list[dict[str, Any]] = []
    draw_summaries: list[dict[str, Any]] = []
    for seed in seeds:
        result = results[(task, endpoint, seed, variant)]
        for split in splits:
            draws = result["splits"][split]["sampling_validation"]["draws"]
            for draw in draws:
                frequencies = draw["raw_output_frequencies"]
                draw_summaries.append(
                    {
                        "unique_ratio": draw["unique_raw_outputs"] / draw["example_count"],
                        "top_mode_share": frequencies[0]["count"] / draw["example_count"],
                    }
                )
                for record in draw["records"]:
                    observations.append(
                        {
                            "seed": seed,
                            "split": split,
                            "draw": int(draw["draw"]),
                            **record,
                        }
                    )
    return observations, draw_summaries


def _health_row(
    results: dict[tuple[str, str, int, str], dict],
    task: str,
    endpoint: str,
    variant: str,
    scope: str,
    variant_name: str,
    seed: int | None = None,
) -> dict[str, Any]:
    seeds = SEEDS if seed is None else (seed,)
    records, draw_summaries = _observations(
        results, task, endpoint, variant, SCOPES[scope], seeds
    )
    public_control_counts: Counter[int] = Counter()
    syntactically_valid = 0
    public_control_examples = 0
    pad_before_eos = 0
    no_eos = 0
    residual_mask = 0
    empty = 0
    strict = 0
    length_exact = 0
    edit_sum = 0.0
    prediction_token_count = 0
    target_token_count = 0
    for record in records:
        prediction = [int(token) for token in record["prediction_tokens"]]
        canvas = [int(token) for token in record["sampled_canvas"]]
        prefix = _before_eos(canvas)
        public_controls = [token for token in prediction if 0 <= token <= 6]
        public_control_counts.update(public_controls)
        syntactically_valid += int(bool(prediction) and all(token in DIGIT_IDS for token in prediction))
        public_control_examples += int(bool(public_controls))
        pad_before_eos += int(INTERNAL_PAD in prefix)
        no_eos += int(INTERNAL_EOS not in canvas)
        residual_mask += int(INTERNAL_MASK in canvas)
        empty += int(not prediction)
        strict += int(record["strict_exact"])
        length_exact += int(record["length_exact"])
        edit_sum += float(record["normalized_edit_accuracy"])
        prediction_token_count += len(prediction)
        target_token_count += len(record["target_tokens"])
    count = len(records)
    return {
        "task": task,
        "endpoint": endpoint,
        "variant": variant_name,
        "scope": scope,
        "seed": "pooled" if seed is None else seed,
        "example_draw_count": count,
        "seed_count": len(seeds),
        "syntactically_valid_rate": syntactically_valid / count,
        "public_control_example_rate": public_control_examples / count,
        "internal_pad_before_eos_rate": pad_before_eos / count,
        "missing_internal_eos_rate": no_eos / count,
        "residual_mask_rate": residual_mask / count,
        "empty_decoded_rate": empty / count,
        "strict_exact_accuracy": strict / count,
        "length_exact_accuracy": length_exact / count,
        "normalized_edit_accuracy": edit_sum / count,
        "mean_prediction_length": prediction_token_count / count,
        "mean_target_length": target_token_count / count,
        "mean_unique_output_ratio_per_draw": statistics.fmean(
            summary["unique_ratio"] for summary in draw_summaries
        ),
        "mean_top_mode_share_per_draw": statistics.fmean(
            summary["top_mode_share"] for summary in draw_summaries
        ),
        "public_control_token_counts": {
            TOKEN_NAMES[token]: public_control_counts[token]
            for token in sorted(public_control_counts)
        },
    }


def _paired_rows(
    results: dict[tuple[str, str, int, str], dict],
    reference_name: str,
    candidate_name: str,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for task in TASKS:
        for endpoint in ENDPOINTS:
            for scope, splits in SCOPES.items():
                if scope == "all":
                    continue
                counts: Counter[str] = Counter()
                for seed in SEEDS:
                    zero = results[(task, endpoint, seed, "zero")]
                    random = results[(task, endpoint, seed, "random")]
                    for split in splits:
                        zero_draws = zero["splits"][split]["sampling_validation"]["draws"]
                        random_draws = random["splits"][split]["sampling_validation"]["draws"]
                        if len(zero_draws) != len(random_draws):
                            raise ValueError("sampling draw count changed across variants")
                        for zero_draw, random_draw in zip(zero_draws, random_draws, strict=True):
                            for zero_record, random_record in zip(
                                zero_draw["records"], random_draw["records"], strict=True
                            ):
                                if (
                                    zero_record["index"] != random_record["index"]
                                    or zero_record["target_tokens"] != random_record["target_tokens"]
                                ):
                                    raise ValueError("paired sample records are not aligned")
                                zero_prediction = zero_record["prediction_tokens"]
                                random_prediction = random_record["prediction_tokens"]
                                zero_valid = bool(zero_prediction) and all(
                                    token in DIGIT_IDS for token in zero_prediction
                                )
                                random_valid = bool(random_prediction) and all(
                                    token in DIGIT_IDS for token in random_prediction
                                )
                                counts["n"] += 1
                                counts["same_prediction"] += int(
                                    zero_prediction == random_prediction
                                )
                                counts["zero_only_valid"] += int(zero_valid and not random_valid)
                                counts["random_only_valid"] += int(random_valid and not zero_valid)
                                counts["zero_strict_win"] += int(
                                    zero_record["strict_exact"]
                                    and not random_record["strict_exact"]
                                )
                                counts["random_strict_win"] += int(
                                    random_record["strict_exact"]
                                    and not zero_record["strict_exact"]
                                )
                output.append(
                    {
                        "task": task,
                        "endpoint": endpoint,
                        "scope": scope,
                        "reference_variant": reference_name,
                        "candidate_variant": candidate_name,
                        "example_draw_count": counts["n"],
                        "same_prediction_rate": counts["same_prediction"] / counts["n"],
                        "zero_only_syntactically_valid_rate": counts["zero_only_valid"] / counts["n"],
                        "random_only_syntactically_valid_rate": counts["random_only_valid"] / counts["n"],
                        "zero_strict_win_rate": counts["zero_strict_win"] / counts["n"],
                        "random_strict_win_rate": counts["random_strict_win"] / counts["n"],
                    }
                )
    return output


def _find_example(
    results: dict[tuple[str, str, int, str], dict],
    task: str,
    endpoint: str,
    category: str,
    predicate: Callable[[dict, dict], bool],
    reference_name: str,
    candidate_name: str,
) -> dict[str, Any] | None:
    for split in ("test", "ood", "train"):
        for seed in SEEDS:
            zero = results[(task, endpoint, seed, "zero")]
            random = results[(task, endpoint, seed, "random")]
            zero_draws = zero["splits"][split]["sampling_validation"]["draws"]
            random_draws = random["splits"][split]["sampling_validation"]["draws"]
            for zero_draw, random_draw in zip(zero_draws, random_draws, strict=True):
                for zero_record, random_record in zip(
                    zero_draw["records"], random_draw["records"], strict=True
                ):
                    if predicate(zero_record, random_record):
                        return {
                            "task": task,
                            "endpoint": endpoint,
                            "category": category,
                            "reference_variant": reference_name,
                            "candidate_variant": candidate_name,
                            "seed": seed,
                            "split": split,
                            "draw": int(zero_draw["draw"]),
                            "index": int(zero_record["index"]),
                            "target": _decode(zero_record["target_tokens"]),
                            "reference_prediction": _decode(zero_record["prediction_tokens"]),
                            "candidate_prediction": _decode(random_record["prediction_tokens"]),
                            "reference_canvas": _decode(zero_record["sampled_canvas"]),
                            "candidate_canvas": _decode(random_record["sampled_canvas"]),
                        }
    return None


def _example_rows(
    results: dict[tuple[str, str, int, str], dict],
    reference_name: str,
    candidate_name: str,
) -> list[dict[str, Any]]:
    rows = [
        _find_example(
            results,
            "e1",
            "p0",
            "candidate_strict_win",
            lambda zero, random: random["strict_exact"] and not zero["strict_exact"],
            reference_name,
            candidate_name,
        ),
        _find_example(
            results,
            "e1",
            "p1",
            "reference_strict_win",
            lambda zero, random: zero["strict_exact"] and not random["strict_exact"],
            reference_name,
            candidate_name,
        ),
        _find_example(
            results,
            "e1",
            "p1",
            "candidate_strict_win",
            lambda zero, random: random["strict_exact"] and not zero["strict_exact"],
            reference_name,
            candidate_name,
        ),
        _find_example(
            results,
            "e3",
            "p0",
            "candidate_strict_win",
            lambda zero, random: random["strict_exact"] and not zero["strict_exact"],
            reference_name,
            candidate_name,
        ),
        _find_example(
            results,
            "e3",
            "p1",
            "reference_strict_win",
            lambda zero, random: zero["strict_exact"] and not random["strict_exact"],
            reference_name,
            candidate_name,
        ),
        _find_example(
            results,
            "e3",
            "p1",
            "reference_public_control_removed",
            lambda zero, random: any(
                0 <= token <= 6 for token in zero["prediction_tokens"]
            )
            and not any(0 <= token <= 6 for token in random["prediction_tokens"]),
            reference_name,
            candidate_name,
        ),
        _find_example(
            results,
            "e3",
            "p1",
            "candidate_internal_pad_before_eos",
            lambda _zero, random: INTERNAL_PAD
            in _before_eos(random["sampled_canvas"]),
            reference_name,
            candidate_name,
        ),
        _find_example(
            results,
            "e3",
            "p1",
            "reference_missing_eos",
            lambda zero, _random: INTERNAL_EOS not in zero["sampled_canvas"],
            reference_name,
            candidate_name,
        ),
    ]
    return [row for row in rows if row is not None]


def _write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    columns = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True)
                    if isinstance(value, dict)
                    else value
                    for key, value in row.items()
                }
            )


def main() -> None:
    args = _parse_args()
    results = _result_map(args)
    names = {"zero": args.reference_name, "random": args.candidate_name}
    health = [
        _health_row(results, task, endpoint, variant, scope, names[variant])
        for task in TASKS
        for endpoint in ENDPOINTS
        for variant in ("zero", "random")
        for scope in SCOPES
    ]
    seed_health = [
        _health_row(
            results, task, endpoint, variant, "heldout", names[variant], seed
        )
        for task in TASKS
        for endpoint in ENDPOINTS
        for variant in ("zero", "random")
        for seed in SEEDS
    ]
    paired = _paired_rows(results, args.reference_name, args.candidate_name)
    examples = _example_rows(results, args.reference_name, args.candidate_name)
    payload = {
        "status": "completed",
        "evidence_contract": {
            "tasks": list(TASKS),
            "endpoints": list(ENDPOINTS),
            "seeds": list(SEEDS),
            "digit_token_ids": sorted(DIGIT_IDS),
            "public_control_token_ids": list(range(7)),
            "internal_eos_id": INTERNAL_EOS,
            "internal_pad_id": INTERNAL_PAD,
            "internal_mask_id": INTERNAL_MASK,
            "reference": {
                "name": args.reference_name,
                "label": args.reference_label,
                "root": str(args.reference_root.resolve()),
            },
            "candidate": {
                "name": args.candidate_name,
                "label": args.candidate_label,
                "root": str(args.candidate_root.resolve()),
            },
        },
        "health": health,
        "heldout_health_by_seed": seed_health,
        "paired": paired,
        "representative_examples": examples,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "output-health-summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    _write_tsv(args.output_dir / "output-health.tsv", health)
    _write_tsv(args.output_dir / "output-health-by-seed.tsv", seed_health)
    _write_tsv(args.output_dir / "output-health-paired.tsv", paired)
    _write_tsv(args.output_dir / "output-health-examples.tsv", examples)


if __name__ == "__main__":
    main()
