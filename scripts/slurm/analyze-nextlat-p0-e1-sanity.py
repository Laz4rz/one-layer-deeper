#!/usr/bin/env python3
"""Analyze official and instrumented p0 NextLat E1 sanity controls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

VARIANTS = ("plain-p0", "nextlat-zero", "nextlat-full", "loopholing-p0")
ERROR_PATTERN = re.compile(
    r"Traceback|SyntaxError|FloatingPointError|non-finite|TimeoutError|CUDA out of memory",
    re.IGNORECASE,
)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def all_finite(value) -> bool:
    if isinstance(value, dict):
        return all(all_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(all_finite(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def load_tasks(path: Path) -> list[dict[str, str]]:
    fields = ("slot", "run_id", "mode", "variant", "source")
    rows = []
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        values = line.split("\t")
        if len(values) != len(fields):
            raise ValueError(f"bad task line: {line!r}")
        rows.append(dict(zip(fields, values, strict=True)))
    return rows


def monitor_summary(path: Path) -> dict:
    maxima = {
        key: None
        for key in (
            "process_memory_mib",
            "gpu_memory_used_mib",
            "gpu_util_percent",
            "power_watts",
        )
    }
    samples = 0
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            samples += 1
            for key, current_maximum in maxima.items():
                try:
                    value = float(row[key])
                except (KeyError, TypeError, ValueError):
                    continue
                maxima[key] = (
                    value if current_maximum is None else max(current_maximum, value)
                )
    return {**maxima, "samples": samples}


def train_trace(result: dict) -> list[dict]:
    return [
        item
        for item in result.get("structured_metrics", [])
        if item.get("type") == "train"
    ]


def read_components(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args()
    root = Path(args.run_root)
    tasks = load_tasks(root / "configs" / "tasks.tsv")
    by_key = {(task["mode"], task["variant"]): task for task in tasks}
    failures: list[str] = []
    records = []

    source_endpoints = {}
    for variant in VARIANTS:
        official_task = by_key[("official", variant)]
        telemetry_task = by_key[("telemetry", variant)]
        source = root / official_task["source"]
        source_endpoints[variant] = 'ENDPOINT = "p0"' in source.read_text()
        official_id = official_task["run_id"]
        telemetry_id = telemetry_task["run_id"]
        official_status = int(
            (root / "status" / "runs" / f"{official_id}.exit-code").read_text()
        )
        telemetry_status = int(
            (root / "status" / "runs" / f"{telemetry_id}.exit-code").read_text()
        )
        if official_status or telemetry_status:
            failures.append(
                f"{variant}: official={official_status} telemetry={telemetry_status}"
            )
            continue

        official = json.loads(
            (root / "results" / "runs" / f"{official_id}.official.json").read_text()
        )
        companion = json.loads(
            (root / "results" / "runs" / f"{telemetry_id}.official.json").read_text()
        )
        telemetry = json.loads(
            (root / "telemetry" / "runs" / f"{telemetry_id}.json").read_text()
        )
        components = read_components(
            root / "telemetry" / "components" / f"{telemetry_id}.jsonl"
        )
        logs = "\n".join(
            (root / "logs" / "runs" / f"{run_id}.log").read_text(errors="replace")
            for run_id in (official_id, telemetry_id)
        )
        errors = sorted(set(ERROR_PATTERN.findall(logs)))
        if errors:
            failures.append(f"{variant}: error signatures {errors}")
        if telemetry.get("official_result") != companion:
            failures.append(f"{variant}: telemetry/emitted official mismatch")
        if telemetry.get("source_sha256") != sha256(source):
            failures.append(f"{variant}: source hash mismatch")
        if not all_finite([official, companion, telemetry, components]):
            failures.append(f"{variant}: non-finite result")
        official_seed = official["seeds"][0]
        companion_seed = companion["seeds"][0]
        official_steps = int(official_seed["completed_training_steps"])
        official_seconds = float(official_seed["training_seconds"])
        official_batch = int(official_seed["training_batch_size"])
        official_trace = train_trace(official)
        companion_trace = train_trace(companion)
        first_train_match = bool(
            official_trace
            and companion_trace
            and official_trace[0].get("step") == companion_trace[0].get("step") == 1
            and official_trace[0].get("loss") == companion_trace[0].get("loss")
        )
        if not first_train_match:
            failures.append(f"{variant}: official/telemetry first train loss mismatch")
        records.append(
            {
                "variant": variant,
                "source_sha256": sha256(source),
                "official": {
                    "mean_exact_accuracy": official["score"]["mean_exact_accuracy"],
                    "mean_loss": official["score"]["mean_loss"],
                    "test": official_seed["evaluation"]["test"],
                    "ood": official_seed["evaluation"]["ood"],
                    "completed_steps": official_steps,
                    "training_seconds": official_seconds,
                    "examples_per_second": official_steps
                    * official_batch
                    / official_seconds,
                    "final_train_objective": official_seed["final_train_loss"],
                    "model_state_elements": official_seed["model_state_elements"],
                    "gpu_monitor": monitor_summary(
                        root / "telemetry" / "gpu" / f"{official_id}.csv"
                    ),
                },
                "instrumented_companion": {
                    "completed_steps": companion_seed["completed_training_steps"],
                    "training_seconds": companion_seed["training_seconds"],
                    "first_train_loss_matches_official": first_train_match,
                    "strict_train_test_ood": telemetry[
                        "posthoc_strict_and_output_health"
                    ],
                    "component_trace": str(
                        root / "telemetry" / "components" / f"{telemetry_id}.jsonl"
                    ),
                    "component_points": len(components),
                    "component_first": components[0] if components else None,
                    "component_endpoint": components[-1] if components else None,
                    "checkpoint": telemetry["checkpoint"],
                    "checkpoint_sha256": telemetry["checkpoint_sha256"],
                    "torch_peak_memory_allocated_bytes": telemetry[
                        "torch_peak_memory_allocated_bytes"
                    ],
                    "torch_peak_memory_reserved_bytes": telemetry[
                        "torch_peak_memory_reserved_bytes"
                    ],
                    "gpu_monitor": monitor_summary(
                        root / "telemetry" / "gpu" / f"{telemetry_id}.csv"
                    ),
                },
                "health": {
                    "official_exit_code": official_status,
                    "telemetry_exit_code": telemetry_status,
                    "finite": all_finite([official, companion, telemetry, components]),
                    "error_signatures": errors,
                },
            }
        )

    if not all(source_endpoints.values()):
        failures.append(f"non-p0 source endpoint: {source_endpoints}")
    traces = {
        variant: read_components(
            root / "telemetry" / "components" / f"telemetry-{variant}.jsonl"
        )
        for variant in VARIANTS
        if (root / "telemetry" / "components" / f"telemetry-{variant}.jsonl").exists()
    }
    step1_keys = (
        "diffusion_loss",
        "latent_loss",
        "decoder_kl_loss",
        "target_reset_count",
        "source_reset_count",
        "reset_union_count",
    )
    step1_match = {}
    if "nextlat-full" in traces and "nextlat-zero" in traces:
        full_first, zero_first = traces["nextlat-full"][0], traces["nextlat-zero"][0]
        step1_match = {
            key: full_first.get(key) == zero_first.get(key) for key in step1_keys
        }
        if not all(step1_match.values()):
            failures.append(f"full/zero step-1 mismatch: {step1_match}")
    full_sum_error = max(
        (
            abs(
                item["total_loss"]
                - item["diffusion_loss"]
                - item["latent_loss"]
                - item["decoder_kl_loss"]
            )
            for item in traces.get("nextlat-full", [])
            if all(
                key in item
                for key in (
                    "total_loss",
                    "diffusion_loss",
                    "latent_loss",
                    "decoder_kl_loss",
                )
            )
        ),
        default=None,
    )
    zero_error = max(
        (
            abs(item["total_loss"] - item["diffusion_loss"])
            for item in traces.get("nextlat-zero", [])
            if "total_loss" in item and "diffusion_loss" in item
        ),
        default=None,
    )
    if full_sum_error is None or full_sum_error > 2e-7:
        failures.append(f"full component sum error {full_sum_error}")
    if zero_error is None or zero_error != 0.0:
        failures.append(f"zero total/diffusion error {zero_error}")

    support_invalid = sum(
        split["support_invalid_count"]
        for record in records
        for split in record["instrumented_companion"]["strict_train_test_ood"].values()
    )
    if support_invalid:
        failures.append(f"support-invalid outputs: {support_invalid}")
    result_json_counts = {
        task["run_id"]: (root / "logs" / "runs" / f"{task['run_id']}.log")
        .read_text(errors="replace")
        .count("RESULT_JSON=")
        for task in tasks
    }
    if any(count != 1 for count in result_json_counts.values()):
        failures.append(f"RESULT_JSON counts: {result_json_counts}")

    summary = {
        "campaign": root.name,
        "endpoint": "p0",
        "status": "passed" if len(records) == 4 and not failures else "failed",
        "failures": failures,
        "design": "Four seed-74 official runs plus four instrumented companions: plain p0 DLMS, parameter-matched NextLat 0/0 and 1/1, and p0 Loopholing.",
        "records": records,
        "verification": {
            "all_materialized_sources_p0": all(source_endpoints.values()),
            "full_zero_step1_diagnostics_identical": step1_match,
            "full_component_sum_max_abs_error": full_sum_error,
            "zero_total_equals_diffusion_max_abs_error": zero_error,
            "posthoc_support_invalid_total": support_invalid,
            "result_json_log_counts": result_json_counts,
            "hosted_submitted": False,
        },
        "provenance": {
            "official_commit": (root / "evaluator" / ".official-contract-commit")
            .read_text()
            .strip(),
            "official_runner_sha256": sha256(
                root / "evaluator" / "benchmark" / "runner.py"
            ),
            "manifest_sha256": sha256(root / "manifests" / "h100_easy_e1-seed74.json"),
            "tasks_sha256": sha256(root / "configs" / "tasks.tsv"),
            "source_sha256": {
                variant: sha256(root / by_key[("official", variant)]["source"])
                for variant in VARIANTS
            },
            "seed": 74,
            "data_seed": 45,
            "training_budget_seconds": 60,
        },
    }
    (root / "results" / "sanity-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    verification = {
        "sanity_status": summary["status"],
        "all_worker_exit_codes_zero": all(
            int((root / "status" / "runs" / f"{task['run_id']}.exit-code").read_text())
            == 0
            for task in tasks
        ),
        **summary["verification"],
    }
    (root / "status" / "post-run-verification.json").write_text(
        json.dumps(verification, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps({"status": summary["status"], "failures": failures}, sort_keys=True)
    )
    raise SystemExit(0 if summary["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
