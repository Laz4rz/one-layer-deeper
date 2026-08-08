#!/usr/bin/env bash
# Prepare by default. Submission requires both SUBMIT_STAGE2=1 and the exact
# confirmation token below. The batch may materialize, but can never launch,
# the conflict-method successor; hosted submission is always prohibited.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
source_data_root="${SOURCE_DATA_ROOT:-/fsx/mikolaj/data/one-layer-deeper/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
stage1_root="${STAGE1_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-minimal-optimizer-p1-e1-stage1-20260808T113220Z}"
run_name="${1:-nextlat-minimal-optimizer-p1-e1-stage2-confirmation-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"
submit_stage2="${SUBMIT_STAGE2:-0}"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python: $venv_dir/bin/python" >&2; exit 1; }
[[ -f "$source_data_root/train.jsonl" ]] || { echo "missing frozen training data" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" ]] || { echo "missing pinned official evaluator" >&2; exit 1; }
[[ "$(cat "$official_dir/.official-contract-commit")" == "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f" ]] || { echo "wrong official evaluator commit" >&2; exit 1; }
[[ "$(cat "$stage1_root/status/stage1.execution-state.txt")" == "completed:passed" ]] || { echo "Stage 1 did not complete successfully" >&2; exit 1; }
[[ "$(sha256sum "$stage1_root/analysis/stage1-paired-selection.json" | cut -d' ' -f1)" == "4b6ff027dd587964c580fb111fef3db5c1903bd7ceef4e2f2b777bbc96f663df" ]] || { echo "Stage-1 analysis hash differs" >&2; exit 1; }
[[ "$(sha256sum "$stage1_root/configs/stage1-graph.json" | cut -d' ' -f1)" == "cb7d085a82a09f5d554f52d98b677e988b35fc9ab7258ea54ff77725f04348fc" ]] || { echo "Stage-1 graph hash differs" >&2; exit 1; }
[[ "$(sha256sum "$stage1_root/env/stage1-output-sha256.txt" | cut -d' ' -f1)" == "015b6840467e9379fa1361995117e3fa51fd7026a7603c2ea10f86d1b7492a4a" ]] || { echo "Stage-1 output manifest hash differs" >&2; exit 1; }
[[ "$(sha256sum "$stage1_root/configs/id-partition-attestation.json" | cut -d' ' -f1)" == "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7" ]] || { echo "frozen partition attestation hash differs" >&2; exit 1; }
[[ "$(sha256sum "$stage1_root/partitions/confirmation-id.jsonl" | cut -d' ' -f1)" == "89649df26784a6573e3992707d7eab1f9f1f2ec249e6f6ece19681fe34fba609" ]] || { echo "frozen confirmation JSONL hash differs" >&2; exit 1; }
sha256sum -c "$stage1_root/env/immutable-sha256.txt" >/dev/null
sha256sum -c "$stage1_root/env/stage1-output-sha256.txt" >/dev/null
[[ "$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')" == "2.12.1+cu130" ]] || { echo "wrong Torch build" >&2; exit 1; }
[[ "$submit_stage2" == 0 || "$submit_stage2" == 1 ]] || { echo "SUBMIT_STAGE2 must be 0 or 1" >&2; exit 1; }
[[ ! -e "$run_root" ]] || { echo "run root already exists: $run_root" >&2; exit 1; }

mkdir -p "$run_root"/{analysis,checkpoints,configs,data/confirmation-id,env/runs,inputs,logs/cuda-preflight,logs/runs,manifests,results/runs,scripts,status/cuda-preflight,status/runs,submissions/stage2,telemetry/components,telemetry/gpu,telemetry/optimizer,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache"
rm -f "$run_root/evaluator/data/generated"
cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$script_dir/configs/nextlat-optimizer-p1-e1.json" "$run_root/configs/prespecification.json"
for file in \
  generate-nextlat-optimizer-p1-stage2.py \
  validate-nextlat-optimizer-p1-contracts.py \
  nextlat-optimizer-p1-stage2-telemetry.py \
  nextlat_paired_telemetry.py \
  analyze-nextlat-optimizer-p1-stage2.py \
  materialize-nextlat-optimizer-p1-conflict-stage.py \
  run-nextlat-optimizer-p1-stage2-worker.sh \
  run-nextlat-paired-worker.sh \
  nextlat-optimizer-p1-stage2.sbatch; do
  cp "$script_dir/$file" "$run_root/scripts/$file"
done
chmod +x "$run_root/scripts/"*.py "$run_root/scripts/"*.sh "$run_root/scripts/"*.sbatch

"$venv_dir/bin/python" "$run_root/scripts/generate-nextlat-optimizer-p1-stage2.py" \
  --run-root "$run_root" \
  --spec "$run_root/configs/prespecification.json" \
  --stage1-root "$stage1_root" \
  --base-manifest "$run_root/inputs/h100_easy_e1.pinned-official.json" \
  --source-data-root "$source_data_root" \
  | tee "$run_root/status/stage2-generation.json"

# Both exact full/zero L1 sources are imported and stepped in fresh CPU processes.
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
  echo "runtime_data_root=$run_root/data/confirmation-id"
  echo "train_examples=600"
  echo "confirmation_examples=50"
  echo "development_examples_present=0"
  echo "development_reuse=false"
  echo "ood_examples_present=0"
  echo "ood_access=false"
  echo "stage1_root=$stage1_root"
  echo "stage1_analysis_sha256=$(sha256sum "$stage1_root/analysis/stage1-paired-selection.json" | cut -d' ' -f1)"
  echo "requested_tasks=8"
  echo "requested_pairs=4"
  echo "requested_gpus=8"
  echo "requested_seeds=619,631,641,643"
  echo "automatic_conflict_method_launch=false"
  echo "hosted_submission=false"
  echo "submit_stage2=$submit_stage2"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"

{
  find "$run_root/evaluator" "$run_root/configs" "$run_root/data/confirmation-id" \
    "$run_root/inputs" "$run_root/manifests" "$run_root/scripts" \
    "$run_root/submissions/stage2" -type f -print0
  printf '%s\0' "$run_root/status/cpu-optimizer-contracts.json"
} | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/stage2.pre-submit-immutable-verify.txt"

if [[ "$submit_stage2" == 0 ]]; then
  printf 'prepared:not-submitted\n' > "$run_root/status/stage2.execution-state.txt"
  printf 'not-submitted\n' > "$run_root/status/stage2.slurm-job-id.submit.txt"
  printf 'not-materialized:not-launched\n' > "$run_root/status/conflict-method-stage.execution-state.txt"
  printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
  echo "Prepared and CPU-validated optimizer Stage-2 confirmation; no Slurm job submitted"
  echo "Run root: $run_root"
  exit 0
fi
[[ "${CONFIRM_STAGE2:-}" == "submit-8-confirmation-runs-on-8-h100s" ]] || {
  echo "set CONFIRM_STAGE2=submit-8-confirmation-runs-on-8-h100s to submit" >&2
  exit 1
}

submit_command=(sbatch --parsable --no-requeue
  --output="$run_root/logs/stage2-slurm-%j.out"
  --error="$run_root/logs/stage2-slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir"
  "$run_root/scripts/nextlat-optimizer-p1-stage2.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/stage2.submit-command.txt"
printf '\n' >> "$run_root/status/stage2.submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/stage2.slurm-job-id.submit.txt"
printf 'submitted:%s\n' "$job_id" > "$run_root/status/stage2.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/conflict-method-stage.execution-state.txt"
printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
echo "Submitted optimizer Stage-2 confirmation job $job_id"
echo "Run root: $run_root"
