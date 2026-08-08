#!/usr/bin/env bash
# Prepare by default. Submission requires both SUBMIT_STAGE1=1 and the exact
# confirmation token below; no successor or hosted command exists in this launcher.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
source_data_root="${SOURCE_DATA_ROOT:-/fsx/mikolaj/data/one-layer-deeper/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
base_source="${BASE_SOURCE:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-wide-p1-e1-stage0-20260808T063741Z/submissions/stage3/s3-final-l-wk10-s9-r2-nextlat-full-seed541.py}"
stage0_root="${STAGE0_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-minimal-optimizer-p1-e1-stage0-20260808T111004Z-retry1}"
stage0_summary="$stage0_root/analysis/stage0-operational-summary.json"
run_name="${1:-nextlat-minimal-optimizer-p1-e1-stage1-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"
submit_stage1="${SUBMIT_STAGE1:-0}"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python: $venv_dir/bin/python" >&2; exit 1; }
[[ -f "$source_data_root/train.jsonl" && -f "$source_data_root/test.jsonl" ]] || { echo "missing source ID dataset" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" ]] || { echo "missing pinned official evaluator" >&2; exit 1; }
[[ "$(cat "$official_dir/.official-contract-commit")" == "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f" ]] || { echo "wrong official evaluator commit" >&2; exit 1; }
[[ "$(sha256sum "$base_source" | cut -d' ' -f1)" == "884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f" ]] || { echo "fixed p1 base source hash differs" >&2; exit 1; }
[[ "$(sha256sum "$stage0_summary" | cut -d' ' -f1)" == "0d742eb6c0fb63fd04d2898bb2e1e5b377edaeab627b3bb27b2e5456c7eff5e8" ]] || { echo "Stage-0 operational summary hash differs" >&2; exit 1; }
[[ "$(cat "$stage0_root/status/stage0.execution-state.txt")" == "completed:passed" ]] || { echo "Stage 0 did not complete successfully" >&2; exit 1; }
sha256sum -c "$stage0_root/env/stage0-output-sha256.txt" >/dev/null
[[ "$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')" == "2.12.1+cu130" ]] || { echo "wrong Torch build" >&2; exit 1; }
[[ "$submit_stage1" == 0 || "$submit_stage1" == 1 ]] || { echo "SUBMIT_STAGE1 must be 0 or 1" >&2; exit 1; }
[[ ! -e "$run_root" ]] || { echo "run root already exists: $run_root" >&2; exit 1; }

mkdir -p "$run_root"/{analysis,checkpoints,configs,data/development-id,env/runs,inputs,logs/cuda-preflight,logs/runs,manifests,partitions,results/runs,scripts,status/cuda-preflight,status/runs,submissions/stage1,telemetry/components,telemetry/gpu,telemetry/optimizer,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache"
rm -f "$run_root/evaluator/data/generated"
cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$base_source" "$run_root/inputs/nextlat-fixed-base.py"
cp "$script_dir/nextlat-optimizer-p1-implementations.pyfrag" "$run_root/inputs/optimizer-implementations.pyfrag"
cp "$script_dir/configs/nextlat-optimizer-p1-e1.json" "$run_root/configs/prespecification.json"
for file in \
  generate-nextlat-optimizer-p1-stage1.py \
  validate-nextlat-optimizer-p1-contracts.py \
  nextlat-optimizer-p1-stage1-telemetry.py \
  nextlat_paired_telemetry.py \
  analyze-nextlat-optimizer-p1-stage1.py \
  run-nextlat-optimizer-p1-stage1-worker.sh \
  run-nextlat-paired-worker.sh \
  nextlat-optimizer-p1-stage1.sbatch; do
  cp "$script_dir/$file" "$run_root/scripts/$file"
done
chmod +x "$run_root/scripts/"*.py "$run_root/scripts/"*.sh "$run_root/scripts/"*.sbatch

"$venv_dir/bin/python" "$run_root/scripts/generate-nextlat-optimizer-p1-stage1.py" \
  --run-root "$run_root" \
  --spec "$run_root/configs/prespecification.json" \
  --base-source "$run_root/inputs/nextlat-fixed-base.py" \
  --implementations "$run_root/inputs/optimizer-implementations.pyfrag" \
  --base-manifest "$run_root/inputs/h100_easy_e1.pinned-official.json" \
  --stage0-summary "$stage0_summary" \
  --source-data-root "$source_data_root" \
  | tee "$run_root/status/stage1-generation.json"

# Every full and zero source is imported and stepped in a fresh CPU process.
PYTHONPATH="$run_root/evaluator" env -u LD_LIBRARY_PATH \
  "$venv_dir/bin/python" "$run_root/scripts/validate-nextlat-optimizer-p1-contracts.py" \
  check-run-root --run-root "$run_root" --device cpu \
  --output "$run_root/status/cpu-optimizer-contracts.json" \
  | tee "$run_root/logs/cpu-optimizer-contracts.log"

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "repo=$repo_dir"
  echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"
  echo "torch=$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')"
  echo "source_data_root=$source_data_root"
  echo "runtime_data_root=$run_root/data/development-id"
  echo "development_examples=100"
  echo "confirmation_examples=50"
  echo "confirmation_evaluated=false"
  echo "ood_access=false"
  echo "base_source=$base_source"
  echo "stage0_root=$stage0_root"
  echo "stage0_summary_sha256=$(sha256sum "$stage0_summary" | cut -d' ' -f1)"
  echo "requested_tasks=16"
  echo "requested_gpus=8"
  echo "requested_seeds=613,617"
  echo "automatic_stage2=false"
  echo "hosted_submission=false"
  echo "submit_stage1=$submit_stage1"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"

{
  find "$run_root/evaluator" "$run_root/configs" "$run_root/data/development-id" \
    "$run_root/inputs" "$run_root/manifests" "$run_root/partitions" \
    "$run_root/scripts" "$run_root/submissions/stage1" -type f -print0
  printf '%s\0' "$run_root/status/cpu-optimizer-contracts.json"
} | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/stage1.pre-submit-immutable-verify.txt"

if [[ "$submit_stage1" == 0 ]]; then
  printf 'prepared:not-submitted\n' > "$run_root/status/stage1.execution-state.txt"
  printf 'not-submitted\n' > "$run_root/status/stage1.slurm-job-id.submit.txt"
  printf 'not-materialized:not-launched\n' > "$run_root/status/stage2.execution-state.txt"
  printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
  echo "Prepared and CPU-validated paired Stage 1; no Slurm job submitted"
  echo "Run root: $run_root"
  exit 0
fi
[[ "${CONFIRM_STAGE1:-}" == "submit-16-paired-runs-on-8-h100s" ]] || {
  echo "set CONFIRM_STAGE1=submit-16-paired-runs-on-8-h100s to submit" >&2
  exit 1
}

submit_command=(sbatch --parsable --no-requeue
  --output="$run_root/logs/stage1-slurm-%j.out"
  --error="$run_root/logs/stage1-slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir"
  "$run_root/scripts/nextlat-optimizer-p1-stage1.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/stage1.submit-command.txt"
printf '\n' >> "$run_root/status/stage1.submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/stage1.slurm-job-id.submit.txt"
printf 'submitted:%s\n' "$job_id" > "$run_root/status/stage1.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/stage2.execution-state.txt"
printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
echo "Submitted paired optimizer Stage 1 job $job_id"
echo "Run root: $run_root"
