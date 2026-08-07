#!/usr/bin/env python3
"""Audit completeness and consistency of a direct fixed-loop sweep stage."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def read_grid(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def audit_result(run_dir: Path, row: dict[str, str], result: dict) -> list[str]:
    run_id = row["run_id"]
    errors = []
    config = result.get("config", {})
    if config.get("run_id") != run_id:
        errors.append(f"config run_id is {config.get('run_id')!r}")
    if config.get("family") != "fixed_loop":
        errors.append(f"family is {config.get('family')!r}")
    expected_config = {
        "task_id": row["task_id"],
        "width": int(row["width"]),
        "physical_blocks": int(row["physical_blocks"]),
        "train_recurrence": int(row["recurrence"]),
        "heads": int(row["heads"]),
        "batch_size": int(row["batch_size"]),
        "learning_rate": float(row["learning_rate"]),
        "schedule": row["schedule"],
        "warmup_fraction": float(row["warmup_fraction"]),
        "lr_min_factor": float(row["lr_min_factor"]),
        "time_budget_seconds": float(row["time_seconds"]),
    }
    if row.get("seed"):
        expected_config["seed"] = int(row["seed"])
    if row.get("train_sampling"):
        expected_config["train_sampling"] = row["train_sampling"]
    for key, expected in expected_config.items():
        observed = config.get(key)
        if isinstance(expected, float):
            try:
                matches = math.isclose(float(observed), expected, rel_tol=1e-12, abs_tol=1e-12)
            except (TypeError, ValueError):
                matches = False
        else:
            matches = observed == expected
        if not matches:
            errors.append(f"config {key} is {observed!r}, expected {expected!r}")
    budget = float(config.get("time_budget_seconds", 0))
    elapsed = float(result.get("actual_elapsed_seconds", 0))
    if budget <= 0 or elapsed < 0.99 * budget:
        errors.append(f"training elapsed {elapsed} is below 99% of budget {budget}")
    if int(result.get("actual_steps", 0)) <= 0:
        errors.append("actual_steps is not positive")

    fractions = [float(value) for value in config.get("checkpoint_fractions", [])]
    expected_labels = {f"f{int(round(100 * value)):03d}" for value in fractions}
    checkpoints = result.get("checkpoints", [])
    labels = {checkpoint.get("label") for checkpoint in checkpoints}
    if labels != expected_labels or len(checkpoints) != len(expected_labels):
        errors.append(f"checkpoint labels {sorted(labels)} != {sorted(expected_labels)}")
    for checkpoint in checkpoints:
        path = Path(checkpoint.get("path", ""))
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing/empty checkpoint {path}")

    snapshot = Path(config.get("submission_snapshot", ""))
    if not snapshot.is_file() or snapshot.stat().st_size == 0:
        errors.append(f"missing/empty submission snapshot {snapshot}")

    budgets = [int(value) for value in config.get("eval_budgets", [])]
    evaluations = result.get("evaluations", [])
    expected_keys = {
        (label, recurrence, split)
        for label in expected_labels
        for recurrence in budgets
        for split in ("train", "test", "ood")
    }
    observed_keys = {
        (entry.get("checkpoint_label"), entry.get("inference_recurrence"), entry.get("split"))
        for entry in evaluations
    }
    if observed_keys != expected_keys or len(evaluations) != len(expected_keys):
        errors.append(
            f"evaluation grid has {len(evaluations)} rows/{len(observed_keys)} keys; expected {len(expected_keys)}"
        )
    for entry in evaluations:
        for field in ("loss", "strict_accuracy", "seconds", "milliseconds_per_example"):
            value = float(entry.get(field, float("nan")))
            if not math.isfinite(value):
                errors.append(f"non-finite evaluation {field} for {entry.get('checkpoint_label')} {entry.get('split')}")
        accuracy = float(entry.get("strict_accuracy", -1))
        total = int(entry.get("total", 0))
        correct = int(entry.get("correct", -1))
        if not 0 <= accuracy <= 1 or total <= 0 or not 0 <= correct <= total:
            errors.append(f"invalid strict counts for {entry.get('checkpoint_label')} {entry.get('split')}")

    trace = result.get("training_trace", [])
    if not trace:
        errors.append("training trace is empty")
    for entry in trace:
        for field in ("loss", "token_accuracy", "strict_batch_accuracy", "grad_norm", "learning_rate"):
            if not math.isfinite(float(entry.get(field, float("nan")))):
                errors.append(f"non-finite training {field} at step {entry.get('step')}")
                break
    return errors


def main() -> None:
    args = parse_args()
    grid = read_grid(args.grid)
    run_ids = [row["run_id"] for row in grid]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("grid contains duplicate run IDs")

    errors: dict[str, list[str]] = {}
    for row in grid:
        run_id = row["run_id"]
        result_path = args.run_dir / "results" / f"{run_id}.json"
        status_path = args.run_dir / "status" / "runs" / f"{run_id}.exit-code"
        run_errors = []
        if not status_path.is_file():
            run_errors.append(f"missing status {status_path}")
        elif status_path.read_text(encoding="utf-8").strip() != "0":
            run_errors.append(f"nonzero status {status_path.read_text(encoding='utf-8').strip()!r}")
        if not result_path.is_file():
            run_errors.append(f"missing result {result_path}")
        else:
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as error:
                run_errors.append(f"unreadable result: {error}")
            else:
                run_errors.extend(audit_result(args.run_dir, row, result))
        if run_errors:
            errors[run_id] = run_errors

    extra_results = sorted(
        path.stem for path in (args.run_dir / "results").glob("*.json") if path.stem not in set(run_ids)
    )
    report = {
        "run_dir": str(args.run_dir),
        "grid": str(args.grid),
        "expected_runs": len(grid),
        "valid_runs": len(grid) - len(errors),
        "invalid_runs": len(errors),
        "extra_results": extra_results,
        "errors": errors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "errors"}, sort_keys=True))
    if errors or extra_results:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
