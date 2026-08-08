#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Generation is the default. Submission requires both an explicit flag and token.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-$(cd "$script_dir/../.." && pwd)}"
run_parent="${RUN_PARENT:?RUN_PARENT must name the campaign artifact parent}"
data_dir="${DATA_DIR:?DATA_DIR must name the generated benchmark data root}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
source_data="$data_dir/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
plain_source="${PLAIN_SOURCE:-$repo_dir/submissions/dlms/submission.py}"
loopholing_source="${LOOPHOLING_SOURCE:-$repo_dir/submissions/loopholing_dlms/submission.py}"
run_name="${1:-dlms-p1-loopholing-p1-stage0a-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"
submit_stage0a="${SUBMIT_STAGE0A:-0}"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python: $venv_dir/bin/python" >&2; exit 1; }
[[ -f "$data_dir/.one-layer-public-v1.complete" ]] || { echo "missing dataset marker" >&2; exit 1; }
[[ -f "$source_data/dataset_config.json" && -f "$source_data/train.jsonl" ]] || { echo "missing E1 train data" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" ]] || { echo "missing pinned official evaluator" >&2; exit 1; }
[[ "$(cat "$official_dir/.official-contract-commit")" == "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f" ]] || { echo "wrong official evaluator commit" >&2; exit 1; }
[[ "$(sha256sum "$plain_source" | cut -d' ' -f1)" == "9ec14174243a8a87239df25bc7d916ed3d5f844b49ef0c8cf42524842fe69044" ]] || { echo "current plain DLMS source SHA-256 changed" >&2; exit 1; }
[[ "$(sha256sum "$loopholing_source" | cut -d' ' -f1)" == "d2c986f59da9d6e123af85f70737b7f681bc8615c08b583e174c4607f884f57f" ]] || { echo "current Loopholing DLMS source SHA-256 changed" >&2; exit 1; }
[[ "$(sha256sum "$source_data/train.jsonl" | cut -d' ' -f1)" == "d64fae6d2077b40db4dd962624dfa9575a072e8fa4950470aeeff081b0cd3146" ]] || { echo "frozen E1 train split changed" >&2; exit 1; }
[[ "$(sha256sum "$source_data/dataset_config.json" | cut -d' ' -f1)" == "6cdd6ed38f3a08ce57b62b574a8312c703b73373d11fa58e740f1ac586bda92f" ]] || { echo "frozen E1 dataset config changed" >&2; exit 1; }
torch_version=$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')
[[ "$torch_version" == "2.12.1+cu130" ]] || { echo "wrong Torch build: $torch_version" >&2; exit 1; }
[[ "$submit_stage0a" == 0 || "$submit_stage0a" == 1 ]] || { echo "SUBMIT_STAGE0A must be 0 or 1" >&2; exit 1; }
[[ ! -e "$run_root" ]] || { echo "run root already exists: $run_root" >&2; exit 1; }

mkdir -p "$run_root"/{analysis,configs/source-attestations,env/runs,inputs,logs/cuda-preflight,logs/runs,manifests,results/runs,scripts,status/cuda-preflight,status/runs,submissions/stage0a,submissions/stage0b,telemetry/components,telemetry/gpu,telemetry/optimizer,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache" "$run_root/evaluator/data/generated"
runtime_data="$run_root/evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
mkdir -p "$runtime_data"
cp "$source_data/dataset_config.json" "$runtime_data/dataset_config.json"
cp "$source_data/train.jsonl" "$runtime_data/train.jsonl"
head -n 32 "$source_data/train.jsonl" > "$runtime_data/train_probe.jsonl"
cmp -s "$runtime_data/train_probe.jsonl" <(head -n 32 "$runtime_data/train.jsonl") || { echo "train probe construction failed" >&2; exit 1; }
[[ "$(find "$runtime_data" -maxdepth 1 -type f -printf '%f\n' | sort | paste -sd, -)" == "dataset_config.json,train.jsonl,train_probe.jsonl" ]] || { echo "physical train-only split isolation failed" >&2; exit 1; }

cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$plain_source" "$run_root/inputs/plain-current.py"
cp "$loopholing_source" "$run_root/inputs/loopholing-current.py"
cp "$script_dir/configs/dlms-p1-campaign.json" "$run_root/configs/prespecification.json"
for file in \
  dlms_p1_campaign.py \
  generate-dlms-p1-campaign.py \
  dlms_p1_telemetry.py \
  validate-dlms-p1-campaign.py \
  analyze-dlms-p1-stage0a.py \
  run-dlms-p1-worker.sh \
  dlms-p1-stage0a.sbatch; do
  cp "$script_dir/$file" "$run_root/scripts/$file"
done
chmod +x "$run_root/scripts/"*.py "$run_root/scripts/"*.sh "$run_root/scripts/"*.sbatch

env -u LD_LIBRARY_PATH PYTHONPATH="$run_root/scripts" \
  "$venv_dir/bin/python" "$run_root/scripts/generate-dlms-p1-campaign.py" \
  --run-root "$run_root" --spec "$run_root/configs/prespecification.json" --phase stage0a \
  | tee "$run_root/status/stage0a-generation.json"
env -u LD_LIBRARY_PATH PYTHONPATH="$run_root/evaluator:$run_root/scripts" \
  "$venv_dir/bin/python" "$run_root/scripts/validate-dlms-p1-campaign.py" check-root \
  --run-root "$run_root" --task-file "$run_root/configs/stage0a-tasks.tsv" \
  --device cpu --jobs 4 --output "$run_root/status/stage0a-cpu-contracts.json" \
  | tee "$run_root/logs/stage0a-cpu-contracts.log"

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "repo=$repo_dir"
  echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"
  echo "torch=$torch_version"
  echo "venv=$venv_dir"
  echo "source_data_train=$source_data/train.jsonl"
  echo "runtime_data_files=dataset_config.json,train.jsonl,train_probe.jsonl"
  echo "development_present=false"
  echo "confirmation_present=false"
  echo "ood_present=false"
  echo "plain_source=$plain_source"
  echo "plain_source_sha256=$(sha256sum "$plain_source" | cut -d' ' -f1)"
  echo "loopholing_source=$loopholing_source"
  echo "loopholing_source_sha256=$(sha256sum "$loopholing_source" | cut -d' ' -f1)"
  echo "requested_stage0a_training_runs=16"
  echo "requested_gpus=8"
  echo "requested_stage0a_seeds=1009,1013"
  echo "automatic_stage0b_submission=false"
  echo "submit_stage0a=$submit_stage0a"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"

{
  find "$run_root/evaluator" "$run_root/configs" "$run_root/inputs" \
    "$run_root/manifests" "$run_root/scripts" "$run_root/submissions/stage0a" \
    -type f -print0
  find "$run_root/status" -maxdepth 1 -type f -name 'stage0a-cpu-contracts*.json' -print0
} | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/pre-submit-immutable-verify.txt"

if [[ "$submit_stage0a" == 0 ]]; then
  printf 'prepared:not-submitted\n' > "$run_root/status/stage0a.execution-state.txt"
  printf 'not-submitted\n' > "$run_root/status/slurm-job-id.submit.txt"
  echo "Prepared and CPU-validated 16-run DLMS p1 Stage 0A; no Slurm job submitted"
  echo "Run root: $run_root"
  exit 0
fi
[[ "${CONFIRM_STAGE0A:-}" == "submit-16-dlms-p1-runs-on-8-h100s" ]] || { echo "set CONFIRM_STAGE0A=submit-16-dlms-p1-runs-on-8-h100s to submit" >&2; exit 1; }
submit_command=(sbatch --parsable --no-requeue
  --output="$run_root/logs/slurm-%j.out"
  --error="$run_root/logs/slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir"
  "$run_root/scripts/dlms-p1-stage0a.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/submit-command.txt"; printf '\n' >> "$run_root/status/submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/slurm-job-id.submit.txt"
printf 'submitted:%s\n' "$job_id" > "$run_root/status/stage0a.execution-state.txt"
echo "Submitted DLMS p1 Stage 0A job $job_id"
echo "Run root: $run_root"
