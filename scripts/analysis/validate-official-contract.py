#!/usr/bin/env python3
"""Validate local submissions against a pinned upstream evaluator contract.

The public entry point creates a git archive of OFFICIAL_COMMIT, then starts a
clean subprocess *from that archive* for each requested submission.  This is
intentional: importing the local checkout's ``benchmark`` package can hide
contract incompatibilities.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

OFFICIAL_COMMIT = "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f"
EXPECTED_SUBMISSIONS = (
    "baseline_adamw",
    "diffusion_gidd",
    "diffusion_gidd_uniform",
    "diffusion_gidd_uniform_official",
    "dlms",
    "loopholing_dlms",
    "nextlat_dlms",
    "nextlat_dlms_p0",
    "recurrent_dlms",
    "recurrent_forward",
)
DEFERRED_OBJECTIVES = frozenset(EXPECTED_SUBMISSIONS[1:9])
CUSTOM_OBJECTIVES = frozenset(EXPECTED_SUBMISSIONS[1:])


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def prepare_archive(repo: Path, destination: Path) -> Path:
    """Materialize exactly OFFICIAL_COMMIT, reusing only a verified cache."""
    marker = destination / ".official-contract-commit"
    if marker.is_file() and marker.read_text(encoding="ascii").strip() == OFFICIAL_COMMIT:
        required = destination / "benchmark" / "api.py"
        if required.is_file():
            return destination
    subprocess.run(
        ["git", "cat-file", "-e", f"{OFFICIAL_COMMIT}^{{commit}}"],
        cwd=repo,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=destination.name + "-", dir=destination.parent))
    try:
        archive = subprocess.Popen(
            ["git", "archive", "--format=tar", OFFICIAL_COMMIT],
            cwd=repo,
            stdout=subprocess.PIPE,
        )
        assert archive.stdout is not None
        with tarfile.open(fileobj=archive.stdout, mode="r|") as tar:
            tar.extractall(staging, filter="data")
        if archive.wait() != 0:
            raise subprocess.CalledProcessError(archive.returncode, archive.args)
        (staging / ".official-contract-commit").write_text(
            OFFICIAL_COMMIT + "\n", encoding="ascii"
        )
        if destination.exists():
            shutil.rmtree(destination)
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def selected_names(values: list[str] | None) -> list[str]:
    if not values:
        return list(EXPECTED_SUBMISSIONS)
    names: list[str] = []
    for value in values:
        names.extend(part for part in value.split(",") if part)
    unknown = sorted(set(names) - set(EXPECTED_SUBMISSIONS))
    if unknown:
        raise ValueError(f"unknown submission(s): {', '.join(unknown)}")
    return [name for name in EXPECTED_SUBMISSIONS if name in set(names)]


def discover_submissions(repo: Path) -> tuple[str, ...]:
    return tuple(sorted(path.parent.name for path in (repo / "submissions").glob("*/submission.py")))


def run_worker(name: str, source: Path, archive: Path) -> dict:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        name,
        "--source",
        str(source.resolve()),
        "--archive",
        str(archive.resolve()),
    ]
    completed = subprocess.run(
        command,
        cwd=archive,
        env=env,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        return {"name": name, "ok": False, "error": detail}
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return {"name": name, "ok": False, "error": f"invalid worker JSON: {exc}"}


def _worker(name: str, source: Path, archive: Path) -> dict:
    # The launching environment (notably ``uv run``) may inject the local
    # project root into sys.path even after cwd changes.  Make the pinned
    # archive authoritative before importing any evaluator module.
    archive = archive.resolve()
    local_root = repository_root().resolve()
    sys.path[:] = [
        entry
        for entry in sys.path
        if not entry or Path(entry).resolve() != local_root
    ]
    sys.path.insert(0, str(archive))
    # Imports deliberately occur only after the parent has changed cwd to the
    # archive and the path has been sanitized.
    import torch
    import torch.nn.functional as F
    import benchmark
    from benchmark import ModelSpec, OptimizerSpec, TokenLossBatch
    from benchmark.api import model_state_tensors
    from benchmark.runner import _load_submission_file
    from benchmark.validation import (
        capture_state_versions,
        assert_state_versions_unchanged,
        validate_optimizer,
        validate_submission,
    )

    benchmark_path = Path(benchmark.__file__).resolve()
    if archive.resolve() not in benchmark_path.parents:
        raise RuntimeError(f"benchmark shadowed by {benchmark_path}")

    torch.set_num_threads(1)
    torch.manual_seed(1234)
    started = time.monotonic()
    submission = _load_submission_file(source)
    validate_submission(submission)
    has_custom = submission.token_training_loss is not None
    if has_custom != (name in CUSTOM_OBJECTIVES):
        raise AssertionError(f"unexpected token_training_loss presence: {has_custom}")

    spec = ModelSpec(vocab_size=24, max_seq_len=12, maximum_model_state_elements=500_000_000)
    model = submission.build_model(spec).to(torch.device("cpu"))
    model.train()
    optimizer_spec = OptimizerSpec(training_time_seconds=1.0, device_type="cpu")
    bundle = submission.build_optimizer(model, optimizer_spec)
    optimizer_state_elements = validate_optimizer(bundle, model, torch.device("cpu"))

    input_ids = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    labels = torch.tensor([[7, 8, 9, 10], [10, 9, 8, 7]], dtype=torch.long)
    valid_mask = torch.ones_like(labels, dtype=torch.bool)
    target_positions = torch.arange(4).expand(2, -1)

    versions = capture_state_versions(model)
    logits, auxiliary = model(input_ids, attention_mask=attention_mask)
    assert_state_versions_unchanged(model, versions)
    if tuple(logits.shape) != (2, 4, 24):
        raise AssertionError(f"unexpected logits shape {tuple(logits.shape)}")
    if name in DEFERRED_OBJECTIVES:
        if logits.requires_grad or any(parameter.grad is not None for parameter in model.parameters()):
            raise AssertionError("deferred objective performed differentiable work in outer forward")
        if not isinstance(auxiliary, tuple):
            raise AssertionError("deferred objective auxiliary must be immutable tuple-like data")

    if submission.token_training_loss is not None:
        loss = submission.token_training_loss(
            TokenLossBatch(logits, labels, valid_mask, target_positions, auxiliary)
        )
    elif submission.training_loss is not None:
        loss = submission.training_loss(logits[valid_mask], labels[valid_mask], auxiliary)
    else:
        loss = F.cross_entropy(logits[valid_mask], labels[valid_mask])
    if loss.ndim != 0 or not loss.requires_grad or not torch.isfinite(loss):
        raise AssertionError("training objective must be a finite differentiable scalar")
    assert_state_versions_unchanged(model, versions)
    loss.backward()
    assert_state_versions_unchanged(model, versions)

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    gradients = [parameter.grad for parameter in trainable]
    missing = sum(gradient is None for gradient in gradients)
    nonfinite = sum(
        gradient is not None and not bool(torch.isfinite(gradient).all())
        for gradient in gradients
    )
    nonzero = sum(
        gradient is not None and bool(torch.count_nonzero(gradient)) for gradient in gradients
    )
    if missing or nonfinite or not nonzero:
        raise AssertionError(
            f"invalid gradients: missing={missing}, nonfinite={nonfinite}, nonzero={nonzero}"
        )
    # Coverage is checked again after gradients exist, catching optimizers that
    # mutate their parameter groups lazily.
    validate_optimizer(bundle, model, torch.device("cpu"))
    state_elements = sum(value.numel() for _, value in model_state_tensors(model))
    return {
        "name": name,
        "ok": True,
        "source_bytes": source.stat().st_size,
        "benchmark_path": str(benchmark_path),
        "model_state_elements": state_elements,
        "optimizer_state_elements_before_step": optimizer_state_elements,
        "loss": float(loss.detach()),
        "trainable_tensors": len(trainable),
        "gradient_tensors": len(trainable) - missing,
        "finite_gradient_tensors": len(trainable) - missing - nonfinite,
        "finite_nonzero_gradient_tensors": nonzero,
        "deferred_objective": name in DEFERRED_OBJECTIVES,
        "state_versions_unchanged": True,
        "seconds": round(time.monotonic() - started, 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", action="append", help="name or comma-separated names (default: all ten)")
    parser.add_argument("--json", action="store_true", help="emit only the machine-readable summary")
    parser.add_argument("--archive", type=Path, help="verified archive cache path")
    parser.add_argument("--worker", choices=EXPECTED_SUBMISSIONS, help=argparse.SUPPRESS)
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.worker:
        if args.source is None or args.archive is None:
            raise SystemExit("worker requires --source and --archive")
        print(json.dumps(_worker(args.worker, args.source, args.archive), sort_keys=True))
        return 0

    repo = repository_root()
    try:
        names = selected_names(args.submission)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    discovered = discover_submissions(repo)
    if discovered != tuple(sorted(EXPECTED_SUBMISSIONS)):
        raise SystemExit(
            f"submission names differ: expected={sorted(EXPECTED_SUBMISSIONS)!r}, discovered={list(discovered)!r}"
        )
    archive = prepare_archive(
        repo,
        args.archive or Path(tempfile.gettempdir()) / f"one-layer-deeper-official-{OFFICIAL_COMMIT}",
    )
    results = [run_worker(name, repo / "submissions" / name / "submission.py", archive) for name in names]
    summary = {
        "ok": all(result.get("ok") is True for result in results),
        "official_commit": OFFICIAL_COMMIT,
        "archive": str(archive.resolve()),
        "expected_names": list(EXPECTED_SUBMISSIONS),
        "selected_names": names,
        "results": results,
    }
    print(json.dumps(summary, sort_keys=True, indent=None if args.json else 2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
