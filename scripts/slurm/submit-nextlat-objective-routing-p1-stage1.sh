#!/usr/bin/env bash
# Materialize and CPU-validate by default; exact token required for the 28-run launch.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
base_source="${BASE_SOURCE:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-wide-p1-e1-stage0-20260808T063741Z/submissions/stage3/s3-final-l-wk10-s9-r2-nextlat-full-seed541.py}"
frozen_partition_root="${FROZEN_PARTITION_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-minimal-optimizer-p1-e1-stage1-20260808T113220Z}"
frozen_development_root="$frozen_partition_root/data/development-id"
frozen_partition_attestation="$frozen_partition_root/configs/id-partition-attestation.json"
run_name="${1:-nextlat-a1-objective-routing-p1-stage1-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"
submit_stage="${SUBMIT_OBJECTIVE_ROUTING:-0}"
[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" ]] || { echo "missing official evaluator" >&2; exit 1; }
[[ "$(cat "$official_dir/.official-contract-commit")" == "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f" ]] || { echo "official evaluator commit changed" >&2; exit 1; }
[[ "$(sha256sum "$base_source" | cut -d' ' -f1)" == "884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f" ]] || { echo "base source changed" >&2; exit 1; }
[[ "$(sha256sum "$frozen_partition_attestation" | cut -d' ' -f1)" == "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7" ]] || { echo "frozen partition changed" >&2; exit 1; }
[[ "$(cat "$frozen_partition_root/status/stage1.execution-state.txt")" == "completed:passed" ]] || { echo "frozen development predecessor incomplete" >&2; exit 1; }
sha256sum -c "$frozen_partition_root/env/stage1-output-sha256.txt" >/dev/null
[[ "$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')" == "2.12.1+cu130" ]] || { echo "wrong Torch build" >&2; exit 1; }
[[ "$submit_stage" == 0 || "$submit_stage" == 1 ]] || { echo "SUBMIT_OBJECTIVE_ROUTING must be 0 or 1" >&2; exit 1; }
[[ ! -e "$run_root" ]] || { echo "run root exists: $run_root" >&2; exit 1; }
mkdir -p "$run_root"/{analysis,checkpoints,configs,data/development-id,env/runs,inputs,logs/cuda-preflight,logs/runs,manifests,results/runs,scripts,status/cuda-preflight,status/runs,submissions/objective-routing,telemetry/components,telemetry/gpu,telemetry/optimizer,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache"
rm -f "$run_root/evaluator/data/generated"
cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$base_source" "$run_root/inputs/nextlat-fixed-base.py"
cp "$script_dir/configs/nextlat-objective-routing-p1-stage1.json" "$run_root/configs/prespecification.json"
for file in \
  generate-nextlat-objective-routing-p1-stage1.py \
  validate-nextlat-objective-routing-p1-contracts.py \
  nextlat-objective-routing-p1-stage1-telemetry.py \
  analyze-nextlat-objective-routing-p1-stage1.py \
  run-nextlat-objective-routing-p1-stage1-worker.sh \
  nextlat-objective-routing-p1-stage1.sbatch; do
  cp "$script_dir/$file" "$run_root/scripts/$file"
done
chmod +x "$run_root/scripts/"*.py "$run_root/scripts/"*.sh "$run_root/scripts/"*.sbatch
"$venv_dir/bin/python" "$run_root/scripts/generate-nextlat-objective-routing-p1-stage1.py" \
  --run-root "$run_root" --spec "$run_root/configs/prespecification.json" \
  --base-source "$run_root/inputs/nextlat-fixed-base.py" \
  --base-manifest "$run_root/inputs/h100_easy_e1.pinned-official.json" \
  --frozen-development-root "$frozen_development_root" \
  --frozen-partition-attestation "$frozen_partition_attestation" \
  | tee "$run_root/status/objective-routing-generation.json"
PYTHONPATH="$run_root/evaluator" env -u LD_LIBRARY_PATH "$venv_dir/bin/python" \
  "$run_root/scripts/validate-nextlat-objective-routing-p1-contracts.py" check-run-root \
  --run-root "$run_root" --device cpu --output "$run_root/status/cpu-objective-contracts.json" \
  | tee "$run_root/logs/cpu-objective-contracts.log"
{
  echo "utc=$(date -u +%FT%TZ)"; echo "repo=$repo_dir"; echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"
  echo "torch=$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')"
  echo "optimizer=A1_fused_adamw"; echo "learning_rate=0.0006"; echo "betas=0.9,0.98"; echo "weight_decay=0.03"
  echo "runtime_data_root=$run_root/data/development-id"; echo "runtime_data_files=dataset_config.json,test.jsonl,train.jsonl"
  echo "development_examples=100"; echo "confirmation_files_materialized=0"; echo "ood_files_materialized=0"
  echo "requested_tasks=28"; echo "requested_pairs=14"; echo "requested_methods=7"; echo "requested_gpus=8"
  echo "requested_seeds=809,811"; echo "kl_weight=0.1"; echo "ramp=linear_1_250"; echo "maximum_advanced_methods=2"
  echo "head_only_negative_control_eligible=false"; echo "automatic_confirmation=false"; echo "automatic_ood=false"; echo "hosted_submission=false"
  echo "submit_objective_routing=$submit_stage"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"
{
  find "$run_root/evaluator" "$run_root/configs" "$run_root/data/development-id" "$run_root/inputs" \
    "$run_root/manifests" "$run_root/scripts" "$run_root/submissions/objective-routing" -type f -print0
  printf '%s\0' "$run_root/status/cpu-objective-contracts.json"
} | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/objective-routing.pre-submit-immutable-verify.txt"
if [[ "$submit_stage" == 0 ]]; then
  printf 'prepared:not-submitted\n' > "$run_root/status/objective-routing.execution-state.txt"
  printf 'not-submitted\n' > "$run_root/status/objective-routing.slurm-job-id.submit.txt"
  printf 'not-materialized:not-launched\n' > "$run_root/status/confirmation.execution-state.txt"
  printf 'not-materialized:not-launched\n' > "$run_root/status/ood.execution-state.txt"
  printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
  echo "Prepared and CPU-validated the 28-run objective-routing screen; no job submitted"
  echo "Run root: $run_root"; exit 0
fi
[[ "${CONFIRM_OBJECTIVE_ROUTING:-}" == "submit-28-paired-runs-on-8-h100s" ]] || { echo "exact confirmation token required" >&2; exit 1; }
submit_command=(sbatch --parsable --no-requeue \
  --output="$run_root/logs/objective-routing-slurm-%j.out" \
  --error="$run_root/logs/objective-routing-slurm-%j.err" \
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir" \
  "$run_root/scripts/nextlat-objective-routing-p1-stage1.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/objective-routing.submit-command.txt"; printf '\n' >> "$run_root/status/objective-routing.submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/objective-routing.slurm-job-id.submit.txt"
printf 'submitted:%s\n' "$job_id" > "$run_root/status/objective-routing.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/confirmation.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/ood.execution-state.txt"
printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
echo "Submitted objective-routing job $job_id"; echo "Run root: $run_root"
