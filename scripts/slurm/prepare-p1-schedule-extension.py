#!/usr/bin/env python3
"""Materialize a weights-only p1 extension and proper-eval campaign."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil


SELECTED_RUN = {
    (task, seed): f"p1-{task}-d12-w512-lr02-s{seed}"
    for task in ("e1", "e3")
    for seed in (17, 31, 53)
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--eval-dir", required=True, type=Path)
    parser.add_argument("--source-training-root", required=True, type=Path)
    parser.add_argument("--source-eval-root", required=True, type=Path)
    parser.add_argument("--extension-seconds", default=420, type=int)
    parser.add_argument("--schedule-min-factor", default=0.1, type=float)
    parser.add_argument("--wsd-warmup-fraction", default=0.05, type=float)
    parser.add_argument("--wsd-stable-fraction", default=0.75, type=float)
    parser.add_argument("--runs-per-node", default=8, type=int)
    return parser.parse_args()


def read_source_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["run_id"]: row for row in csv.DictReader(handle, delimiter="\t")}


def write_env(path: Path, values: list[tuple[str, object]]) -> None:
    path.write_text(
        "".join(f"{key}={value}\n" for key, value in values),
        encoding="utf-8",
    )


def write_shards(items: list[str], directory: Path, size: int) -> int:
    for index, start in enumerate(range(0, len(items), size)):
        (directory / f"array-{index:03d}.txt").write_text(
            "".join(f"{item}\n" for item in items[start : start + size]),
            encoding="utf-8",
        )
    return (len(items) + size - 1) // size


def scheduled_submission(
    source: str,
    *,
    schedule: str,
    horizon_steps: int,
    min_factor: float,
    warmup_fraction: float,
    stable_fraction: float,
) -> str:
    constants = (
        f'EXTENSION_SCHEDULE = "{schedule}"\n'
        f"SCHEDULE_HORIZON_STEPS = {horizon_steps}\n"
        f"SCHEDULE_MIN_FACTOR = {min_factor}\n"
        f"WSD_WARMUP_FRACTION = {warmup_fraction}\n"
        f"WSD_STABLE_FRACTION = {stable_fraction}\n"
    )
    anchor = "GRADIENT_ACCUMULATION_STEPS = 1\n"
    if source.count(anchor) != 1:
        raise ValueError("could not place extension schedule constants")
    source = source.replace(anchor, anchor + constants)
    schedule_function = '''def _lr_factor(step: int) -> float:
    progress = min(max(step / SCHEDULE_HORIZON_STEPS, 0.0), 1.0)
    if EXTENSION_SCHEDULE == "constant":
        return 1.0
    if EXTENSION_SCHEDULE == "cosine":
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return SCHEDULE_MIN_FACTOR + (1 - SCHEDULE_MIN_FACTOR) * cosine
    if EXTENSION_SCHEDULE == "wsd":
        if progress < WSD_WARMUP_FRACTION:
            return SCHEDULE_MIN_FACTOR + (1 - SCHEDULE_MIN_FACTOR) * (
                progress / WSD_WARMUP_FRACTION
            )
        stable_end = WSD_WARMUP_FRACTION + WSD_STABLE_FRACTION
        if progress < stable_end:
            return 1.0
        decay_progress = (progress - stable_end) / (1 - stable_end)
        cosine = 0.5 * (1 + math.cos(math.pi * decay_progress))
        return SCHEDULE_MIN_FACTOR + (1 - SCHEDULE_MIN_FACTOR) * cosine
    raise ValueError(f"unknown extension schedule: {EXTENSION_SCHEDULE}")
'''
    pattern = re.compile(
        r"def _lr_factor\(step: int\) -> float:\n.*?\n\n(?=def build_optimizer)",
        re.DOTALL,
    )
    source, replacements = pattern.subn(schedule_function + "\n", source)
    if replacements != 1:
        raise ValueError(f"expected one LR function, replaced {replacements}")
    return source


def copy_scripts(repo_dir: Path, run_dir: Path, eval_dir: Path) -> None:
    script_dir = repo_dir / "scripts" / "slurm"
    for name in (
        "p1-schedule-extension.sbatch",
        "run-p1-schedule-extension-worker.sh",
        "log-result-to-wandb.py",
    ):
        shutil.copy2(script_dir / name, run_dir / name)
    for name in (
        "p1-schedule-extension-eval.sbatch",
        "run-p1-schedule-extension-eval-worker.sh",
        "proper-eval-checkpoint.py",
        "log-proper-eval-to-wandb.py",
    ):
        shutil.copy2(script_dir / name, eval_dir / name)


def snapshot_hashes(root: Path, paths: list[Path]) -> None:
    records = []
    for path in sorted(paths):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(f"{digest}  {path.relative_to(root)}\n")
    (root / "SHA256SUMS").write_text("".join(records), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.run_dir.exists() or args.eval_dir.exists():
        raise FileExistsError("training or evaluation root already exists")

    for root in (args.run_dir, args.eval_dir):
        root.mkdir(parents=True)
    for relative in (
        "benchmark/manifests",
        "checkpoints",
        "configs/runs",
        "configs/shards",
        "inputs",
        "logs/runs",
        "results",
        "status/runs",
        "submissions",
        "wandb",
    ):
        (args.run_dir / relative).mkdir(parents=True, exist_ok=True)
    for relative in (
        "configs/runs",
        "configs/shards",
        "inputs",
        "logs/runs",
        "results",
        "status/runs",
        "wandb",
    ):
        (args.eval_dir / relative).mkdir(parents=True, exist_ok=True)

    copy_scripts(args.repo_dir, args.run_dir, args.eval_dir)
    shutil.copytree(args.repo_dir / "benchmark", args.run_dir / "inputs" / "benchmark")
    shutil.copy2(
        args.repo_dir / "docs" / "experiments" / "experiment_journal.md",
        args.run_dir / "inputs" / "experiment_journal.md",
    )
    (args.eval_dir / "source-training-root.txt").write_text(
        f"{args.run_dir}\n", encoding="utf-8"
    )

    source_rows = read_source_rows(
        args.source_eval_root / "results" / "scaling" / "runs.tsv"
    )
    schedules = ("constant", "cosine", "wsd")
    training_runs: list[str] = []
    eval_runs: list[str] = []
    provenance: list[dict[str, object]] = []

    for task in ("e1", "e3"):
        for seed in (17, 31, 53):
            source_run = SELECTED_RUN[(task, seed)]
            row = source_rows[source_run]
            if row["status"] != "completed":
                raise ValueError(f"source run is not complete: {source_run}")
            source_steps = int(row["optimizer_steps"])
            source_examples = int(row["training_examples_processed"])
            horizon_steps = source_steps * args.extension_seconds // 60
            source_checkpoint = (
                args.source_training_root
                / "checkpoints"
                / source_run
                / f"seed-{seed}.pt"
            )
            source_submission = (
                args.source_training_root
                / "submissions"
                / source_run
                / "submission.py"
            )
            source_manifest = (
                args.source_training_root
                / "benchmark"
                / "manifests"
                / f"{task}-seed{seed}.json"
            )
            for required in (source_checkpoint, source_submission, source_manifest):
                if not required.is_file():
                    raise FileNotFoundError(required)

            for schedule in schedules:
                run_id = f"p1ext-{task}-{schedule}-s{seed}"
                training_runs.append(run_id)
                submission_rel = Path("submissions") / run_id / "submission.py"
                manifest_rel = Path("benchmark/manifests") / f"{run_id}.json"
                (args.run_dir / submission_rel).parent.mkdir(parents=True)
                submission_text = scheduled_submission(
                    source_submission.read_text(encoding="utf-8"),
                    schedule=schedule,
                    horizon_steps=horizon_steps,
                    min_factor=args.schedule_min_factor,
                    warmup_fraction=args.wsd_warmup_fraction,
                    stable_fraction=args.wsd_stable_fraction,
                )
                (args.run_dir / submission_rel).write_text(
                    submission_text, encoding="utf-8"
                )
                manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
                manifest["name"] = f'{manifest["name"]}-p1-{schedule}-extension'
                manifest["runtime"]["total_training_time_seconds"] = (
                    args.extension_seconds
                )
                (args.run_dir / manifest_rel).write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )

                config_values = [
                    ("MANIFEST", manifest_rel),
                    ("SUBMISSION", submission_rel),
                    ("SWEEP_NAME", "p1-schedule-extension"),
                    ("RUN_ID", run_id),
                    ("TASK_ID", task),
                    ("DIFFUSION_ENDPOINT", "uniform-p1"),
                    ("TRAINING_SEED", seed),
                    ("MODEL_SIZE", "d12-w512"),
                    ("NUM_BLOCKS", 12),
                    ("D_MODEL", 512),
                    ("NUM_HEADS", 8),
                    ("LEARNING_RATE", row["learning_rate"]),
                    ("PHYSICAL_BATCH_SIZE", row["batch_size"]),
                    ("EFFECTIVE_BATCH_SIZE", row["batch_size"]),
                    ("GRADIENT_ACCUMULATION_STEPS", 1),
                    ("LR_SCHEDULE", schedule),
                    ("SCHEDULE_HORIZON_STEPS", horizon_steps),
                    ("SCHEDULE_MIN_FACTOR", args.schedule_min_factor),
                    ("WSD_WARMUP_FRACTION", args.wsd_warmup_fraction),
                    ("WSD_STABLE_FRACTION", args.wsd_stable_fraction),
                    ("EXTENSION_SECONDS", args.extension_seconds),
                    ("CHECKPOINT_SECONDS", "60,180,420"),
                    ("SOURCE_RUN_ID", source_run),
                    ("SOURCE_CHECKPOINT", source_checkpoint),
                    ("SOURCE_OPTIMIZER_STEPS", source_steps),
                    ("SOURCE_EXAMPLES_PROCESSED", source_examples),
                    ("SOURCE_FINAL_TRAIN_LOSS", row["final_train_loss"]),
                    ("SOURCE_TRAIN_STRICT", row["train_strict"]),
                    ("SOURCE_TEST_STRICT", row["test_strict"]),
                    ("SOURCE_OOD_STRICT", row["ood_strict"]),
                    ("SOURCE_HELDOUT_STRICT", row["heldout_strict"]),
                    ("WARM_START", "weights-only"),
                    ("OPTIMIZER_STATE_RESTORED", "false"),
                    ("SCHEDULER_STATE_RESTORED", "false"),
                    ("RNG_STATE_RESTORED", "false"),
                    ("DATA_CURSOR_RESTORED", "false"),
                ]
                write_env(args.run_dir / "configs/runs" / f"{run_id}.env", config_values)

                for elapsed in (60, 180, 420):
                    eval_id = f"{run_id}-t{elapsed}"
                    eval_runs.append(eval_id)
                    checkpoint_rel = (
                        Path("checkpoints")
                        / run_id
                        / (
                            f"seed-{seed}.pt"
                            if elapsed == 420
                            else f"seed-{seed}-time-{elapsed}.pt"
                        )
                    )
                    write_env(
                        args.eval_dir / "configs/runs" / f"{eval_id}.env",
                        config_values
                        + [
                            ("EVAL_RUN_ID", eval_id),
                            ("SOURCE_TRAINING_RUN_ID", run_id),
                            ("EXTENSION_TIMEPOINT_SECONDS", elapsed),
                            ("NOMINAL_TOTAL_TRAINING_SECONDS", 60 + elapsed),
                            ("CHECKPOINT", checkpoint_rel),
                        ],
                    )

                provenance.append(
                    {
                        "run_id": run_id,
                        "task": task,
                        "seed": seed,
                        "schedule": schedule,
                        "source_run_id": source_run,
                        "source_checkpoint": str(source_checkpoint),
                        "source_optimizer_steps": source_steps,
                        "source_examples_processed": source_examples,
                        "schedule_horizon_steps": horizon_steps,
                        "extension_seconds": args.extension_seconds,
                        "warm_start": "weights-only",
                    }
                )

    (args.run_dir / "configs/run-list.txt").write_text(
        "".join(f"{run_id}\n" for run_id in training_runs), encoding="utf-8"
    )
    (args.eval_dir / "configs/run-list.txt").write_text(
        "".join(f"{run_id}\n" for run_id in eval_runs), encoding="utf-8"
    )
    train_shards = write_shards(
        training_runs, args.run_dir / "configs/shards", args.runs_per_node
    )
    eval_shards = write_shards(
        eval_runs, args.eval_dir / "configs/shards", args.runs_per_node
    )
    (args.run_dir / "configs/provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    campaign = {
        "training_runs": len(training_runs),
        "training_array_tasks": train_shards,
        "evaluation_runs": len(eval_runs),
        "evaluation_array_tasks": eval_shards,
        "extension_seconds": args.extension_seconds,
        "checkpoints_seconds": [60, 180, 420],
        "schedules": list(schedules),
        "source_training_root": str(args.source_training_root),
        "source_eval_root": str(args.source_eval_root),
    }
    for root in (args.run_dir, args.eval_dir):
        (root / "campaign.json").write_text(
            json.dumps(campaign, indent=2) + "\n", encoding="utf-8"
        )

    for path in (*args.run_dir.iterdir(), *args.eval_dir.iterdir()):
        if path.is_file() and path.suffix in {".sh", ".sbatch", ".py"}:
            path.chmod(0o755)
    snapshot_hashes(
        args.run_dir,
        [path for path in args.run_dir.rglob("*") if path.is_file()],
    )
    snapshot_hashes(
        args.eval_dir,
        [path for path in args.eval_dir.rglob("*") if path.is_file()],
    )
    print(json.dumps(campaign, sort_keys=True))


if __name__ == "__main__":
    main()
