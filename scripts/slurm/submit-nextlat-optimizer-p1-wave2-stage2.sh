#!/usr/bin/env bash
# Materialize by default. Submission additionally requires the exact 16-run token.
# This launcher contains no conflict-method, OOD, hosted, or successor command.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
stage1_root="${STAGE1_WAVE2_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-optimizer-p1-wave2-stage1-soap-excluded-20260808T131000Z}"
frozen_partition_root="${FROZEN_PARTITION_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-minimal-optimizer-p1-e1-stage1-20260808T113220Z}"
source_data_root="${SOURCE_DATA_ROOT:-/fsx/mikolaj/data/one-layer-deeper/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123}"
run_name="${1:-nextlat-optimizer-p1-wave2-stage2-confirmation-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"
submit_stage="${SUBMIT_STAGE2_WAVE2:-0}"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python: $venv_dir/bin/python" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" ]] || { echo "missing pinned official evaluator" >&2; exit 1; }
[[ "$(cat "$official_dir/.official-contract-commit")" == "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f" ]] || { echo "wrong official evaluator commit" >&2; exit 1; }
[[ "$(cat "$stage1_root/status/stage1-wave2.execution-state.txt")" == "completed:passed" ]] || { echo "wave-2 Stage 1 did not complete" >&2; exit 1; }
[[ "$(sha256sum "$stage1_root/analysis/stage1-wave2-paired-selection.json" | cut -d' ' -f1)" == "2f04759ae25f0cea49cea4792f1386a55f3554095088c6ef622e0cc8b53b9b06" ]] || { echo "wave-2 Stage-1 analysis hash differs" >&2; exit 1; }
[[ "$(sha256sum "$stage1_root/configs/stage1-wave2-graph.json" | cut -d' ' -f1)" == "4ceca203a690c87b034c6298a21b5634f7110acc3bd184ca6f9b479c7d25b7fb" ]] || { echo "wave-2 Stage-1 graph hash differs" >&2; exit 1; }
[[ "$(sha256sum "$stage1_root/env/stage1-wave2-output-sha256.txt" | cut -d' ' -f1)" == "00b41396e0738d2b309cee4c206c4dc333b8294654d0e8286e95ef76feafa70d" ]] || { echo "wave-2 Stage-1 output manifest hash differs" >&2; exit 1; }
[[ "$(sha256sum "$stage1_root/env/immutable-sha256.txt" | cut -d' ' -f1)" == "f646760c5246f6c487968c11da5971ada6c20b8e42d92bf32bba637ad4241ccb" ]] || { echo "wave-2 Stage-1 immutable manifest hash differs" >&2; exit 1; }
[[ "$(sha256sum "$frozen_partition_root/configs/id-partition-attestation.json" | cut -d' ' -f1)" == "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7" ]] || { echo "frozen partition attestation hash differs" >&2; exit 1; }
[[ "$(sha256sum "$frozen_partition_root/partitions/confirmation-id.jsonl" | cut -d' ' -f1)" == "89649df26784a6573e3992707d7eab1f9f1f2ec249e6f6ece19681fe34fba609" ]] || { echo "frozen confirmation JSONL hash differs" >&2; exit 1; }
[[ "$(sha256sum "$source_data_root/train.jsonl" | cut -d' ' -f1)" == "d64fae6d2077b40db4dd962624dfa9575a072e8fa4950470aeeff081b0cd3146" ]] || { echo "frozen training JSONL hash differs" >&2; exit 1; }
sha256sum -c "$stage1_root/env/immutable-sha256.txt" >/dev/null
[[ "$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')" == "2.12.1+cu130" ]] || { echo "wrong Torch build" >&2; exit 1; }
[[ "$submit_stage" == 0 || "$submit_stage" == 1 ]] || { echo "SUBMIT_STAGE2_WAVE2 must be 0 or 1" >&2; exit 1; }
[[ ! -e "$run_root" ]] || { echo "run root already exists: $run_root" >&2; exit 1; }

mkdir -p "$run_root"/{analysis,checkpoints,configs,data/confirmation-id,env/runs,inputs,logs/cuda-preflight,logs/runs,manifests,results/runs,scripts,status/cuda-preflight,status/runs,submissions/wave2-stage2,telemetry/components,telemetry/gpu,telemetry/optimizer,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache"
rm -f "$run_root/evaluator/data/generated"
cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$script_dir/configs/nextlat-optimizer-p1-wave2-stage2.json" "$run_root/configs/prespecification.json"
for file in \
  generate-nextlat-optimizer-p1-wave2-stage2.py \
  validate-nextlat-optimizer-p1-wave2-stage2-contracts.py \
  nextlat-optimizer-p1-wave2-stage2-telemetry.py \
  nextlat_paired_telemetry.py \
  analyze-nextlat-optimizer-p1-wave2-stage2.py \
  run-nextlat-optimizer-p1-wave2-stage2-worker.sh \
  run-nextlat-paired-worker.sh \
  nextlat-optimizer-p1-wave2-stage2.sbatch; do
  cp "$script_dir/$file" "$run_root/scripts/$file"
done
chmod +x "$run_root/scripts/"*.py "$run_root/scripts/"*.sh "$run_root/scripts/"*.sbatch

"$venv_dir/bin/python" "$run_root/scripts/generate-nextlat-optimizer-p1-wave2-stage2.py" \
  --run-root "$run_root" \
  --spec "$run_root/configs/prespecification.json" \
  --stage1-root "$stage1_root" \
  --frozen-partition-root "$frozen_partition_root" \
  --base-manifest "$run_root/inputs/h100_easy_e1.pinned-official.json" \
  --source-data-root "$source_data_root" \
  | tee "$run_root/status/stage2-wave2-generation.json"

# Import and fully step all four exact treatment/control sources in fresh CPU processes.
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$run_root/evaluator" env -u LD_LIBRARY_PATH "$venv_dir/bin/python" \
  "$run_root/scripts/validate-nextlat-optimizer-p1-wave2-stage2-contracts.py" \
  check-run-root --run-root "$run_root" --device cpu \
  --output "$run_root/status/cpu-optimizer-contracts.json" \
  | tee "$run_root/logs/cpu-optimizer-contracts.log"

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "repo=$repo_dir"
  echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"
  echo "torch=$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')"
  echo "runtime_data_root=$run_root/data/confirmation-id"
  echo "runtime_data_files=dataset_config.json,test.jsonl,train.jsonl"
  echo "train_examples=600"
  echo "confirmation_examples=50"
  echo "development_examples_present=0"
  echo "development_metrics_copied=0"
  echo "ood_examples_present=0"
  echo "stage1_wave2_root=$stage1_root"
  echo "frozen_partition_root=$frozen_partition_root"
  echo "requested_tasks=16"
  echo "requested_pairs=8"
  echo "requested_cells=N1-k010,U1-k010"
  echo "requested_gpus=8"
  echo "maximum_concurrent_tasks=8"
  echo "requested_seeds=769,773,787,797"
  echo "kl_weight=0.10"
  echo "maximum_selected_cells=1"
  echo "conflict_method_materialization=false"
  echo "conflict_method_launch=false"
  echo "ood_launch=false"
  echo "hosted_submission=false"
  echo "submit_stage2_wave2=$submit_stage"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"

{
  find "$run_root/evaluator" "$run_root/configs" "$run_root/data/confirmation-id" \
    "$run_root/inputs" "$run_root/manifests" "$run_root/scripts" \
    "$run_root/submissions/wave2-stage2" -type f -print0
  printf '%s\0' "$run_root/status/cpu-optimizer-contracts.json"
} | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/stage2-wave2.pre-submit-immutable-verify.txt"

if [[ "$submit_stage" == 0 ]]; then
  printf 'prepared:not-submitted\n' > "$run_root/status/stage2-wave2.execution-state.txt"
  printf 'not-submitted\n' > "$run_root/status/stage2-wave2.slurm-job-id.submit.txt"
  printf 'not-created:not-launched\n' > "$run_root/status/conflict-method.execution-state.txt"
  printf 'not-materialized:not-launched\n' > "$run_root/status/ood.execution-state.txt"
  printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
  echo "Prepared and CPU-validated the 16-run wave-2 confirmation; no Slurm job submitted"
  echo "Run root: $run_root"
  exit 0
fi
[[ "${CONFIRM_STAGE2_WAVE2:-}" == "submit-16-confirmation-runs-on-8-h100s" ]] || {
  echo "set CONFIRM_STAGE2_WAVE2=submit-16-confirmation-runs-on-8-h100s to submit" >&2
  exit 1
}

submit_command=(sbatch --parsable --no-requeue
  --output="$run_root/logs/stage2-wave2-slurm-%j.out"
  --error="$run_root/logs/stage2-wave2-slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir"
  "$run_root/scripts/nextlat-optimizer-p1-wave2-stage2.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/stage2-wave2.submit-command.txt"
printf '\n' >> "$run_root/status/stage2-wave2.submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/stage2-wave2.slurm-job-id.submit.txt"
printf 'submitted:%s\n' "$job_id" > "$run_root/status/stage2-wave2.execution-state.txt"
printf 'not-created:not-launched\n' > "$run_root/status/conflict-method.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/ood.execution-state.txt"
printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
echo "Submitted wave-2 optimizer confirmation job $job_id"
echo "Run root: $run_root"
