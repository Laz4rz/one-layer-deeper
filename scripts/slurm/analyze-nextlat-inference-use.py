#!/usr/bin/env python3
"""Fail-closed development analysis for the NextLat inference-use campaign."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

METHODS = (
    "baseline",
    "midpoint",
    "alternating",
    "blend-025",
    "blend-050",
    "carry-2",
)
EXPECTED_CALLS = {
    "baseline": (18, 0),
    "midpoint": (17, 1),
    "alternating": (9, 9),
    "blend-025": (18, 17),
    "blend-050": (18, 17),
    "carry-2": (6, 12),
}
SPEED_THRESHOLDS = {
    "midpoint": 1.03,
    "alternating": 1.50,
    "blend-025": 0.90,
    "blend-050": 0.90,
    "carry-2": 2.00,
}


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile of empty values")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def latency_summary(values: list[float]) -> dict[str, float | int]:
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise AssertionError("latency values must be finite and positive")
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def pooled_shadow(
    results: list[dict[str, Any]], family: str | None = None
) -> dict[str, Any]:
    totals: dict[str, dict[str, float | int]] = {}
    selected = [
        result for result in results if family is None or result["family"] == family
    ]
    if not selected:
        raise AssertionError(f"empty shadow panel family={family}")
    for result in selected:
        for name, values in result["shadow"].items():
            target = totals.setdefault(
                name,
                {
                    "count": 0,
                    "tv_sum": 0.0,
                    "kl_sum": 0.0,
                    "top1_sum": 0,
                    "latent_error_sum": 0.0,
                },
            )
            for key in target:
                target[key] = target[key] + values[key]
    summary = {}
    for name, values in totals.items():
        count = int(values["count"])
        if count <= 0:
            raise AssertionError(f"empty pooled shadow group {name}")
        summary[name] = {
            **values,
            "decoder_tv": float(values["tv_sum"]) / count,
            "decoder_kl": float(values["kl_sum"]) / count,
            "top1_agreement": int(values["top1_sum"]) / count,
            "normalized_latent_error": float(values["latent_error_sum"]) / count,
        }
    return summary


def validate_result(
    result: dict[str, Any], item: dict[str, Any], config: dict[str, Any]
) -> None:
    if result.get("status") != "completed":
        raise AssertionError(f"{item['id']} did not complete")
    exact = {
        "checkpoint_id": item["id"],
        "family": item["family"],
        "seed": item["seed"],
        "source_sha256": item["source_sha256"],
        "checkpoint_sha256": item["checkpoint_sha256"],
        "development_sha256": config["development_sha256"],
        "draw_count": 16,
        "draw_seeds": config["development_draw_seeds"],
        "methods": list(METHODS),
        "model_state_elements": config["expected_model_state_elements"],
        "state_mutation_check": "passed",
        "baseline_replay_parity": "passed_all_draws",
        "crn_boundary_attestation": "passed_all_methods_all_draws_19_boundaries_plus_final",
    }
    for key, expected in exact.items():
        if result.get(key) != expected:
            raise AssertionError(
                f"{item['id']} {key}={result.get(key)!r} != {expected!r}"
            )
    if (
        result["model_state_fingerprint_before"]
        != result["model_state_fingerprint_after"]
    ):
        raise AssertionError(f"{item['id']} model fingerprint changed")
    if len(result["draws"]) != 16:
        raise AssertionError(f"{item['id']} draw coverage changed")
    for draw_index, draw in enumerate(result["draws"]):
        if (
            draw["draw"] != draw_index
            or draw["seed"] != config["development_draw_seeds"][draw_index]
        ):
            raise AssertionError(f"{item['id']} draw identity mismatch")
        if draw.get("baseline_replay_parity") is not True:
            raise AssertionError(f"{item['id']} baseline replay failed")
        if set(draw["methods"]) != set(METHODS):
            raise AssertionError(f"{item['id']} method coverage changed")
        baseline = draw["methods"]["baseline"]
        if len(baseline["rng_boundaries"]) != 19:
            raise AssertionError(f"{item['id']} baseline boundary count changed")
        for method in METHODS:
            record = draw["methods"][method]
            if record["rng_initial"] != baseline["rng_initial"]:
                raise AssertionError(f"{item['id']} {method} initial RNG mismatch")
            if record["rng_boundaries"] != baseline["rng_boundaries"]:
                raise AssertionError(f"{item['id']} {method} boundary RNG mismatch")
            if record["rng_final"] != baseline["rng_final"]:
                raise AssertionError(f"{item['id']} {method} final RNG mismatch")
            metrics = record["metrics"]
            if metrics["example_count"] != 100:
                raise AssertionError(f"{item['id']} {method} example coverage changed")
            if metrics["support_invalid"] != 0:
                raise AssertionError(
                    f"{item['id']} {method} emitted unsupported tokens"
                )
            if any(
                not math.isfinite(float(value))
                for key, value in metrics.items()
                if isinstance(value, float)
            ):
                raise FloatingPointError(f"{item['id']} {method} has non-finite metric")
            timing = record["timing"]
            expected_full, expected_transition = EXPECTED_CALLS[method]
            for calls in (record["quality_calls"], timing):
                if (
                    calls["full_calls"] != expected_full
                    or calls["transition_calls"] != expected_transition
                ):
                    raise AssertionError(f"{item['id']} {method} call schedule changed")
            if timing["sampler_cuda_ms"] <= 0 or timing["sampler_wall_ms"] <= 0:
                raise AssertionError(f"{item['id']} {method} latency is invalid")
            if len(timing["full_call_cuda_ms"]) != expected_full:
                raise AssertionError(
                    f"{item['id']} {method} full-call timing coverage changed"
                )
            if len(timing["transition_call_cuda_ms"]) != expected_transition:
                raise AssertionError(
                    f"{item['id']} {method} transition timing coverage changed"
                )


def metric_totals(
    results: list[dict[str, Any]], method: str, family: str | None = None
) -> dict[str, int]:
    keys = (
        "example_count",
        "public_correct",
        "strict_correct",
        "syntax_invalid",
        "length_mismatch",
        "eos_missing",
        "empty_answer",
        "support_invalid",
        "noncanonical_post_eos_tail",
    )
    totals = {key: 0 for key in keys}
    for result in results:
        if family is not None and result["family"] != family:
            continue
        for draw in result["draws"]:
            metrics = draw["methods"][method]["metrics"]
            for key in keys:
                totals[key] += int(metrics[key])
    if not totals["example_count"]:
        raise AssertionError(f"empty metric totals method={method} family={family}")
    return totals


def rates(totals: dict[str, int]) -> dict[str, float]:
    count = totals["example_count"]
    return {
        "public_exact_accuracy": totals["public_correct"] / count,
        "strict_exact_accuracy": totals["strict_correct"] / count,
        "syntax_valid_rate": 1 - totals["syntax_invalid"] / count,
        "length_match_rate": 1 - totals["length_mismatch"] / count,
        "eos_missing_rate": totals["eos_missing"] / count,
        "empty_answer_rate": totals["empty_answer"] / count,
    }


def checkpoint_deltas(
    results: list[dict[str, Any]], method: str
) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        baseline = sum(
            draw["methods"]["baseline"]["metrics"]["strict_correct"]
            for draw in result["draws"]
        ) / (16 * 100)
        candidate = sum(
            draw["methods"][method]["metrics"]["strict_correct"]
            for draw in result["draws"]
        ) / (16 * 100)
        rows.append(
            {
                "checkpoint_id": result["checkpoint_id"],
                "family": result["family"],
                "seed": result["seed"],
                "baseline_strict_accuracy": baseline,
                "candidate_strict_accuracy": candidate,
                "delta": candidate - baseline,
            }
        )
    return rows


def method_latency(
    results: list[dict[str, Any]], method: str, family: str | None = None
) -> dict[str, Any]:
    selected = [
        result for result in results if family is None or result["family"] == family
    ]
    cuda_values = [
        float(draw["methods"][method]["timing"]["sampler_cuda_ms"])
        for result in selected
        for draw in result["draws"]
    ]
    wall_values = [
        float(draw["methods"][method]["timing"]["sampler_wall_ms"])
        for result in selected
        for draw in result["draws"]
    ]
    official_values = [
        float(draw["methods"][method]["timing"]["official_shaped_wall_ms"])
        for result in selected
        for draw in result["draws"]
    ]
    full_values = [
        float(value)
        for result in selected
        for draw in result["draws"]
        for value in draw["methods"][method]["timing"]["full_call_cuda_ms"]
    ]
    transition_values = [
        float(value)
        for result in selected
        for draw in result["draws"]
        for value in draw["methods"][method]["timing"]["transition_call_cuda_ms"]
    ]
    summary: dict[str, Any] = {
        "sampler_cuda_ms": latency_summary(cuda_values),
        "sampler_wall_ms": latency_summary(wall_values),
        "official_shaped_wall_ms": latency_summary(official_values),
        "examples_per_second_cuda_p50": 100_000 / percentile(cuda_values, 0.50),
        "full_call_cuda_ms": latency_summary(full_values) if full_values else None,
        "transition_call_cuda_ms": latency_summary(transition_values)
        if transition_values
        else None,
    }
    if transition_values:
        if not full_values:
            raise AssertionError("transition timing exists without full-call timing")
        ratio = statistics.fmean(transition_values) / statistics.fmean(full_values)
        summary["transition_to_full_latency_ratio"] = ratio
        summary["effective_denoiser_equivalent_calls"] = (
            EXPECTED_CALLS[method][0] + EXPECTED_CALLS[method][1] * ratio
        )
    else:
        summary["transition_to_full_latency_ratio"] = None
        summary["effective_denoiser_equivalent_calls"] = EXPECTED_CALLS[method][0]
    return summary


def mechanism_gate(
    results: list[dict[str, Any]], families: list[str]
) -> dict[str, Any]:
    all_shadow = pooled_shadow(results)
    family_rows = {}
    for family in families:
        shadow = pooled_shadow(results, family)
        family_rows[family] = {
            "shadow": shadow,
            "learned_beats_identity_tv": shadow["learned_one_step"]["decoder_tv"]
            < shadow["identity_one_step"]["decoder_tv"],
            "learned_beats_shuffled_tv": shadow["learned_one_step"]["decoder_tv"]
            < shadow["shuffled_one_step"]["decoder_tv"],
        }
    checkpoint_rows = []
    for result in results:
        shadow = result["shadow"]
        passed = (
            shadow["learned_one_step"]["decoder_tv"]
            < shadow["identity_one_step"]["decoder_tv"]
            and shadow["learned_one_step"]["decoder_tv"]
            < shadow["shuffled_one_step"]["decoder_tv"]
        )
        checkpoint_rows.append(
            {
                "checkpoint_id": result["checkpoint_id"],
                "passed": passed,
                "learned_tv": shadow["learned_one_step"]["decoder_tv"],
                "identity_tv": shadow["identity_one_step"]["decoder_tv"],
                "shuffled_tv": shadow["shuffled_one_step"]["decoder_tv"],
            }
        )
    gates = {
        "both_families_learned_beats_identity_and_shuffled": all(
            row["learned_beats_identity_tv"] and row["learned_beats_shuffled_tv"]
            for row in family_rows.values()
        ),
        "at_least_6_of_8_checkpoints": sum(row["passed"] for row in checkpoint_rows)
        >= 6,
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "aggregate_shadow": all_shadow,
        "families": family_rows,
        "checkpoints": checkpoint_rows,
    }


def analyze(root: Path) -> dict[str, Any]:
    config = load_json(root / "configs" / "prespecification.json")
    if config.get("campaign") != "nextlat-inference-use-development":
        raise AssertionError("wrong campaign")
    checkpoints = config["checkpoints"]
    if len(checkpoints) != 8 or len({item["id"] for item in checkpoints}) != 8:
        raise AssertionError("development requires exact 8/8 checkpoint coverage")
    results = []
    for item in checkpoints:
        status_path = root / "status" / "workers" / f"{item['id']}.exit-code"
        if not status_path.is_file() or status_path.read_text().strip() != "0":
            raise AssertionError(f"worker status is not zero for {item['id']}")
        path = root / "results" / "workers" / f"{item['id']}.json"
        result = load_json(path)
        validate_result(result, item, config)
        results.append(result)
    families = sorted({result["family"] for result in results})
    if len(families) != 2 or any(
        sum(result["family"] == family for result in results) != 4
        for family in families
    ):
        raise AssertionError("development requires two exact four-checkpoint families")

    mechanism = mechanism_gate(results, families)
    baseline_totals = metric_totals(results, "baseline")
    baseline_rates = rates(baseline_totals)
    latency = {
        family: {method: method_latency(results, method, family) for method in METHODS}
        for family in families
    }
    method_reports: dict[str, Any] = {}
    eligible_pairs: list[dict[str, Any]] = []

    for method in METHODS[1:]:
        totals = metric_totals(results, method)
        candidate_rates = rates(totals)
        deltas = checkpoint_deltas(results, method)
        family_quality = {}
        family_nonworse = True
        for family in families:
            base_family = metric_totals(results, "baseline", family)
            candidate_family = metric_totals(results, method, family)
            delta_correct = (
                candidate_family["strict_correct"] - base_family["strict_correct"]
            )
            family_quality[family] = {
                "baseline": {"totals": base_family, "rates": rates(base_family)},
                "candidate": {
                    "totals": candidate_family,
                    "rates": rates(candidate_family),
                },
                "strict_correct_delta": delta_correct,
            }
            family_nonworse &= delta_correct >= 0
        health = {
            "syntax_valid_rate_delta": candidate_rates["syntax_valid_rate"]
            - baseline_rates["syntax_valid_rate"],
            "length_match_rate_delta": candidate_rates["length_match_rate"]
            - baseline_rates["length_match_rate"],
            "eos_missing_health_delta": baseline_rates["eos_missing_rate"]
            - candidate_rates["eos_missing_rate"],
            "support_invalid_count": totals["support_invalid"],
        }
        quality_gates = {
            "mechanism_gate": mechanism["passed"],
            "aggregate_strict_nonworse": totals["strict_correct"]
            >= baseline_totals["strict_correct"],
            "both_family_aggregates_nonworse": family_nonworse,
            "at_least_6_of_8_checkpoint_mean_deltas_nonnegative": sum(
                row["delta"] >= 0 for row in deltas
            )
            >= 6,
            "no_checkpoint_loses_more_than_1pp": min(row["delta"] for row in deltas)
            >= -0.01 - 1e-12,
            "syntax_delta_at_least_minus_2pp": health["syntax_valid_rate_delta"]
            >= -0.02,
            "length_delta_at_least_minus_2pp": health["length_match_rate_delta"]
            >= -0.02,
            "eos_missing_health_delta_at_least_minus_2pp": health[
                "eos_missing_health_delta"
            ]
            >= -0.02,
            "zero_support_invalid": totals["support_invalid"] == 0,
            "blend_strictly_more_aggregate_exact": (
                totals["strict_correct"] > baseline_totals["strict_correct"]
                if method.startswith("blend-")
                else True
            ),
        }
        if method == "carry-2":
            shadow = mechanism["aggregate_shadow"]
            quality_gates["two_step_tv_at_most_1p5x_one_step"] = (
                shadow["learned_two_step"]["decoder_tv"]
                <= 1.5 * shadow["learned_one_step"]["decoder_tv"]
            )
            quality_gates["two_step_top1_at_least_90pct"] = (
                shadow["learned_two_step"]["top1_agreement"] >= 0.90
            )
        quality_passed = all(quality_gates.values())
        family_speed = {}
        for family in families:
            baseline_cuda_p50 = latency[family]["baseline"]["sampler_cuda_ms"]["p50"]
            candidate_cuda_p50 = latency[family][method]["sampler_cuda_ms"]["p50"]
            speedup = baseline_cuda_p50 / candidate_cuda_p50
            speed_passed = speedup >= SPEED_THRESHOLDS[method]
            family_speed[family] = {
                "cuda_p50_speedup": speedup,
                "threshold": SPEED_THRESHOLDS[method],
                "passed": speed_passed,
            }
            if quality_passed and speed_passed:
                family_deltas = [row for row in deltas if row["family"] == family]
                eligible_pairs.append(
                    {
                        "family": family,
                        "sampler": method,
                        "aggregate_strict_correct_delta": family_quality[family][
                            "strict_correct_delta"
                        ],
                        "positive_checkpoint_count": sum(
                            row["delta"] > 0 for row in family_deltas
                        ),
                        "nonnegative_checkpoint_count": sum(
                            row["delta"] >= 0 for row in family_deltas
                        ),
                        "full_calls": EXPECTED_CALLS[method][0],
                        "transition_calls": EXPECTED_CALLS[method][1],
                        "cuda_p50_speedup": speedup,
                    }
                )
        method_reports[method] = {
            "baseline": {"totals": baseline_totals, "rates": baseline_rates},
            "candidate": {"totals": totals, "rates": candidate_rates},
            "strict_correct_delta": totals["strict_correct"]
            - baseline_totals["strict_correct"],
            "health": health,
            "checkpoint_deltas": deltas,
            "families": family_quality,
            "quality_gates": quality_gates,
            "quality_passed": quality_passed,
            "family_speed_gates": family_speed,
        }

    # Fixed fail-closed ranking: exact delta, positive checkpoints, fewer full
    # calls, measured speed, then prespecified method/family order.
    method_order = {method: index for index, method in enumerate(METHODS)}
    family_order = {family: index for index, family in enumerate(families)}
    eligible_pairs.sort(
        key=lambda row: (
            -row["aggregate_strict_correct_delta"],
            -row["positive_checkpoint_count"],
            row["full_calls"],
            -row["cuda_p50_speedup"],
            method_order[row["sampler"]],
            family_order[row["family"]],
        )
    )
    selected = eligible_pairs[0] if eligible_pairs else None
    selection = {
        "status": "selected" if selected is not None else "no_candidate",
        "campaign": config["campaign"],
        "development_only": True,
        "confirmation_opened": False,
        "ood_opened": False,
        "official_source_materialized": False,
        "coverage": {
            "checkpoints": 8,
            "families": {family: 4 for family in families},
            "draws_each": 16,
        },
        "mechanism": mechanism,
        "baseline": {"totals": baseline_totals, "rates": baseline_rates},
        "methods": method_reports,
        "latency": latency,
        "eligible_pairs_ranked": eligible_pairs,
        "selected": selected,
        "next_action": (
            "locked candidate requires a separately authorized frozen confirmation evaluation; do not materialize official source"
            if selected is not None
            else "stop: no sampler/family passed every strict development gate"
        ),
    }
    return selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_root.resolve()
    selection_path = root / "results" / "development-selection.json"
    try:
        selection = analyze(root)
        atomic_json(selection_path, selection)
        print(
            "NEXTLAT_INFERENCE_USE_SELECTION="
            + json.dumps(
                {"status": selection["status"], "selected": selection["selected"]},
                sort_keys=True,
            )
        )
    except Exception as error:
        failure = {
            "status": "fail_closed",
            "error_type": type(error).__name__,
            "error": str(error),
            "development_only": True,
            "confirmation_opened": False,
            "ood_opened": False,
            "official_source_materialized": False,
        }
        atomic_json(selection_path, failure)
        print(
            f"fail-closed analysis error: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        raise


if __name__ == "__main__":
    main()
