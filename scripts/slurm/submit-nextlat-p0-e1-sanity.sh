#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_dir="${DATA_DIR:-/fsx/mikolaj/data/one-layer-deeper/data/generated}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
run_name="${1:-nextlat-p0-e1-sanity-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python: $venv_dir/bin/python" >&2; exit 1; }
[[ -f "$data_dir/.one-layer-public-v1.complete" ]] || { echo "missing dataset marker" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" ]] || { echo "missing official evaluator" >&2; exit 1; }
[[ "$(cat "$official_dir/.official-contract-commit")" == 8a3c78d6eae4047b07cd8c617c1b311f544a0e9f ]] || { echo "wrong official commit" >&2; exit 1; }
[[ ! -e "$run_root" ]] || { echo "run already exists: $run_root" >&2; exit 1; }

mkdir -p "$run_root"/{checkpoints,configs,env/runs,inputs,logs/runs,manifests,results/runs,scripts,status/runs,submissions,telemetry/components,telemetry/gpu,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache"
rm -f "$run_root/evaluator/data/generated"
ln -s "$data_dir" "$run_root/evaluator/data/generated"
cp "$repo_dir/submissions/nextlat_dlms_p0/submission.py" "$run_root/inputs/nextlat-p0-base.py"
cp "$repo_dir/submissions/dlms/submission.py" "$run_root/inputs/plain-base.py"
cp "$repo_dir/submissions/loopholing_dlms/submission.py" "$run_root/inputs/loopholing-base.py"
cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$script_dir/configs/nextlat-p0-e1-sanity.tsv" "$run_root/configs/tasks.tsv"
cp "$script_dir/nextlat-size-lr-telemetry.py" "$run_root/scripts/"
cp "$script_dir/analyze-nextlat-p0-e1-sanity.py" "$run_root/scripts/"
cp "$script_dir/run-nextlat-p0-e1-sanity-worker.sh" "$run_root/scripts/"
cp "$script_dir/nextlat-p0-e1-sanity.sbatch" "$run_root/scripts/"
chmod +x "$run_root/scripts/"*

RUN_ROOT="$run_root" "$venv_dir/bin/python" - <<'PY'
from __future__ import annotations
import ast
import json
import os
from pathlib import Path

root = Path(os.environ["RUN_ROOT"])
manifest = json.loads((root / "inputs" / "h100_easy_e1.pinned-official.json").read_text())
assert manifest["runtime"]["total_training_time_seconds"] == 60
assert manifest["data"]["seed"] == 45
manifest["runtime"]["seeds"] = [74]
(root / "manifests" / "h100_easy_e1-seed74.json").write_text(json.dumps(manifest, indent=2) + "\n")

def exactly(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"expected one {old!r}, found {source.count(old)}")
    return source.replace(old, new)

plain = (root / "inputs" / "plain-base.py").read_text()
plain = exactly(plain, 'ENDPOINT = "p1"', 'ENDPOINT = "p0"')
plain = exactly(plain, 'IMPLEMENTATION = "dlms"', 'IMPLEMENTATION = "dlms_p0_control"')
(root / "submissions" / "plain-p0.py").write_text(plain)
loopholing = (root / "inputs" / "loopholing-base.py").read_text()
loopholing = exactly(loopholing, 'ENDPOINT = "p1"', 'ENDPOINT = "p0"')
loopholing = exactly(loopholing, 'IMPLEMENTATION = "loopholing_dlms"', 'IMPLEMENTATION = "loopholing_dlms_p0_control"')
(root / "submissions" / "loopholing-p0.py").write_text(loopholing)
full = (root / "inputs" / "nextlat-p0-base.py").read_text()
assert full.count('ENDPOINT = "p0"') == 1
(root / "submissions" / "nextlat-full.py").write_text(full)
zero = exactly(full, "LATENT_LOSS_WEIGHT = 1.0", "LATENT_LOSS_WEIGHT = 0.0")
zero = exactly(zero, "DECODER_KL_WEIGHT = 1.0", "DECODER_KL_WEIGHT = 0.0")
(root / "submissions" / "nextlat-zero.py").write_text(zero)
for path in sorted((root / "submissions").glob("*.py")):
    source = path.read_text()
    assert source.count('ENDPOINT = "p0"') == 1, path
    ast.parse(source, filename=str(path))
full_lines = full.splitlines()
zero_lines = zero.splitlines()
assert [(a, b) for a, b in zip(zero_lines, full_lines, strict=True) if a != b] == [
    ("LATENT_LOSS_WEIGHT = 0.0", "LATENT_LOSS_WEIGHT = 1.0"),
    ("DECODER_KL_WEIGHT = 0.0", "DECODER_KL_WEIGHT = 1.0"),
]
prespec = {
    "endpoint": "p0",
    "purpose": "Operationally gate the p0 NextLat size/LR campaign with official and instrumented 60-second H100 controls.",
    "variants": ["plain-p0", "nextlat-zero", "nextlat-full", "loopholing-p0"],
    "seed": 74,
    "data_seed": 45,
    "training_budget_seconds": 60,
    "gate": "All eight runs exit zero with finite results, one emitted RESULT_JSON each, p0 endpoints, legal output support, full/zero identical first-step stochastic diagnostics, and exact objective component accounting.",
    "hosted_submission": False,
}
(root / "configs" / "prespecification.json").write_text(json.dumps(prespec, indent=2, sort_keys=True) + "\n")
print(json.dumps({"sources": 4, "tasks": 8, "manifest_seed": 74, "endpoint": "p0"}))
PY

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "repo=$repo_dir"
  echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "official_dir=$official_dir"
  echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"
  echo "data=$data_dir"
  echo "venv=$venv_dir"
  echo "host=$(hostname)"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"
git -C "$repo_dir" diff > "$run_root/env/local-worktree.diff"
find "$run_root/evaluator" "$run_root/configs" "$run_root/inputs" "$run_root/manifests" "$run_root/scripts" "$run_root/submissions" \
  -type f -print0 | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/pre-submit-immutable-verify.txt"

submit_command=(sbatch --parsable
  --output="$run_root/logs/slurm-%j.out"
  --error="$run_root/logs/slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir"
  "$run_root/scripts/nextlat-p0-e1-sanity.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/submit-command.txt"; printf '\n' >> "$run_root/status/submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/slurm-job-id.submit.txt"
echo "Submitted Slurm job $job_id"
echo "Run root: $run_root"
