#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_dir="${DATA_DIR:-/fsx/mikolaj/data/one-layer-deeper/data/generated}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
run_name="${1:-nextlat-wide-p1-e1-stage0-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"
dry_run="${DRY_RUN:-0}"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python: $venv_dir/bin/python" >&2; exit 1; }
[[ -f "$data_dir/.one-layer-public-v1.complete" ]] || { echo "missing dataset marker" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" ]] || { echo "missing pinned official evaluator" >&2; exit 1; }
[[ "$(cat "$official_dir/.official-contract-commit")" == "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f" ]] || {
  echo "wrong official evaluator commit" >&2
  exit 1
}
[[ ! -e "$run_root" ]] || { echo "run already exists: $run_root" >&2; exit 1; }
[[ "$(sha256sum "$repo_dir/submissions/nextlat_dlms/submission.py" | cut -d' ' -f1)" == \
  "feef559a7d661a0cf32a91a9bf378ce45534c3a8391c8b2c25b36f4b3606e066" ]] || {
  echo "base p1 source SHA-256 mismatch" >&2
  exit 1
}

mkdir -p "$run_root"/{checkpoints,configs,env/runs,inputs,logs/runs,manifests,results/runs,scripts,status/runs,submissions,telemetry/components,telemetry/gpu,telemetry/optimizer,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache"
rm -f "$run_root/evaluator/data/generated"
ln -s "$data_dir" "$run_root/evaluator/data/generated"
cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$repo_dir/submissions/nextlat_dlms/submission.py" "$run_root/inputs/nextlat-base.py"
cp "$repo_dir/submissions/dlms/submission.py" "$run_root/submissions/control-dlms.py"
cp "$repo_dir/submissions/loopholing_dlms/submission.py" "$run_root/submissions/control-loopholing.py"
cp "$script_dir/configs/nextlat-wide-p1-e1.json" "$run_root/configs/prespecification.json"
cp "$script_dir/generate-nextlat-wide-p1-e1.py" "$run_root/scripts/"
cp "$script_dir/nextlat-wide-p1-telemetry.py" "$run_root/scripts/"
cp "$script_dir/analyze-nextlat-wide-p1-stage0.py" "$run_root/scripts/"
cp "$script_dir/analyze-nextlat-wide-p1-stage.py" "$run_root/scripts/"
cp "$script_dir/run-nextlat-wide-p1-worker.sh" "$run_root/scripts/"
cp "$script_dir/nextlat-wide-p1-stage0.sbatch" "$run_root/scripts/"
cp "$script_dir/nextlat-wide-p1-stage.sbatch" "$run_root/scripts/"
cp "$script_dir/submit-nextlat-wide-p1-stage.sh" "$run_root/scripts/"
chmod +x "$run_root/scripts/"*.py "$run_root/scripts/"*.sh "$run_root/scripts/"*.sbatch

"$venv_dir/bin/python" "$run_root/scripts/generate-nextlat-wide-p1-e1.py" initialize \
  --run-root "$run_root" \
  --spec "$run_root/configs/prespecification.json" \
  --base-source "$run_root/inputs/nextlat-base.py" \
  --base-manifest "$run_root/inputs/h100_easy_e1.pinned-official.json" \
  | tee "$run_root/status/task-graph-validation.json"

# Parse, policy-lint, and attest every Stage 0 standalone source before freezing.
RUN_ROOT="$run_root" PYTHONPATH="$run_root/evaluator" "$venv_dir/bin/python" - <<'PY'
from __future__ import annotations

import ast
import csv
import json
import os
from pathlib import Path

from benchmark.validation import lint_submission_source

root = Path(os.environ["RUN_ROOT"])
with (root / "configs" / "stage0-tasks.tsv").open(newline="") as handle:
    tasks = list(csv.DictReader(handle, delimiter="\t"))
assert len(tasks) == 16
assert len({task["run_id"] for task in tasks}) == 16
sources = sorted({root / task["source"] for task in tasks})
for source in sources:
    text = source.read_text()
    ast.parse(text, filename=str(source))
    lint_submission_source(source)
graph = json.loads((root / "configs" / "task-graph.json").read_text())
assert graph["validation"]["status"] == "passed"
assert graph["validation"]["stage_run_maxima"] == {
    "stage0": 16, "stage1": 144, "stage2": 96, "stage3": 8, "total": 264
}
print(json.dumps({
    "status": "passed",
    "stage0_tasks": len(tasks),
    "standalone_sources": len(sources),
    "source_policy_linted": len(sources),
    "maximum_graph_runs": 264,
}, sort_keys=True))
PY

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "repo=$repo_dir"
  echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "official_dir=$official_dir"
  echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"
  echo "data=$data_dir"
  echo "data_link=$(readlink "$run_root/evaluator/data/generated")"
  echo "venv=$venv_dir"
  echo "host=$(hostname)"
  echo "requested_stage=0"
  echo "automatic_successor_stages=false"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"
git -C "$repo_dir" diff > "$run_root/env/local-worktree.diff"
find "$run_root/evaluator" "$run_root/configs" "$run_root/inputs" "$run_root/manifests" "$run_root/scripts" "$run_root/submissions" \
  -type f -print0 | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/pre-submit-immutable-verify.txt"

if [[ "$dry_run" == 1 ]]; then
  printf 'dry-run: no Slurm job submitted\n' | tee "$run_root/status/dry-run.txt"
  echo "Run root: $run_root"
  exit 0
fi
[[ "$dry_run" == 0 ]] || { echo "DRY_RUN must be 0 or 1" >&2; exit 1; }

submit_command=(sbatch --parsable
  --output="$run_root/logs/slurm-%j.out"
  --error="$run_root/logs/slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir"
  "$run_root/scripts/nextlat-wide-p1-stage0.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/submit-command.txt"
printf '\n' >> "$run_root/status/submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/slurm-job-id.submit.txt"
echo "Submitted wide-p1 Stage 0 Slurm job $job_id"
echo "Run root: $run_root"
