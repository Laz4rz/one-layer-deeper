#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Prepare/CPU-validate by default; submission requires the exact 96-run token.
# No confirmation, OOD, hosted, or automatic successor command exists here.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-$(cd "$script_dir/../.." && pwd)}"
run_root="${RUN_ROOT:?RUN_ROOT must name a materialized DLMS p1 campaign root}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
frozen_partition_root="${FROZEN_PARTITION_ROOT:?FROZEN_PARTITION_ROOT must name the frozen ID partition root}"
frozen_development_root="$frozen_partition_root/data/development-id"
partition_attestation="$frozen_partition_root/configs/id-partition-attestation.json"
submit_stage1="${SUBMIT_STAGE1_DEVELOPMENT:-0}"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python: $venv_dir/bin/python" >&2; exit 1; }
[[ -d "$run_root" ]] || { echo "missing campaign run root" >&2; exit 1; }
[[ "$(cat "$run_root/status/stage1.execution-state.txt")" == "materialized:not-submitted" ]] || { echo "Stage 1 is not inert/materialized" >&2; exit 1; }
[[ "$(sha256sum "$partition_attestation" | cut -d' ' -f1)" == "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7" ]] || { echo "frozen development partition attestation changed" >&2; exit 1; }
[[ "$(sha256sum "$frozen_development_root/train.jsonl" | cut -d' ' -f1)" == "d64fae6d2077b40db4dd962624dfa9575a072e8fa4950470aeeff081b0cd3146" ]] || { echo "frozen train changed" >&2; exit 1; }
[[ "$(sha256sum "$frozen_development_root/test.jsonl" | cut -d' ' -f1)" == "3cc1b5e56a9faeea0fe1b73c18083a1e86103b9e89df8b4788d922504a504dfd" ]] || { echo "frozen development changed" >&2; exit 1; }
[[ "$(sha256sum "$frozen_development_root/dataset_config.json" | cut -d' ' -f1)" == "1f70c2309ce1f89a1f7b98863fd94392edc853b7355da27108f2f38dc11d4c08" ]] || { echo "frozen development metadata changed" >&2; exit 1; }
[[ "$(cat "$run_root/evaluator/.official-contract-commit")" == "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f" ]] || { echo "wrong official evaluator commit" >&2; exit 1; }
[[ "$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')" == "2.12.1+cu130" ]] || { echo "wrong Torch build" >&2; exit 1; }
[[ "$submit_stage1" == 0 || "$submit_stage1" == 1 ]] || { echo "SUBMIT_STAGE1_DEVELOPMENT must be 0 or 1" >&2; exit 1; }
sha256sum -c "$run_root/env/stage0b-and-materialized-stage1-output-sha256.txt" >/dev/null

for file in \
  prepare-dlms-p1-stage1-development.py \
  dlms_p1_stage1_telemetry.py \
  analyze-dlms-p1-stage1-development.py \
  run-dlms-p1-stage1-worker.sh \
  dlms-p1-stage1-development.sbatch; do
  cp "$script_dir/$file" "$run_root/scripts/$file"
done
chmod +x "$run_root/scripts/"{prepare-dlms-p1-stage1-development.py,dlms_p1_stage1_telemetry.py,analyze-dlms-p1-stage1-development.py,run-dlms-p1-stage1-worker.sh,dlms-p1-stage1-development.sbatch}

env -u LD_LIBRARY_PATH "$venv_dir/bin/python" "$run_root/scripts/prepare-dlms-p1-stage1-development.py" \
  --run-root "$run_root" \
  --frozen-development-root "$frozen_development_root" \
  --partition-attestation "$partition_attestation" \
  | tee "$run_root/status/stage1-development-preparation.json"

env -u LD_LIBRARY_PATH PYTHONPATH="$run_root/evaluator:$run_root/scripts" \
  "$venv_dir/bin/python" "$run_root/scripts/validate-dlms-p1-campaign.py" check-root \
  --run-root "$run_root" --task-file "$run_root/configs/stage1-development-tasks.tsv" \
  --device cpu --jobs 8 --output "$run_root/status/stage1-development-cpu-contracts.json" \
  | tee "$run_root/logs/stage1-development-cpu-contracts.log"

{
  echo "prepared_utc=$(date -u +%FT%TZ)"
  echo "action=stage1-broad-development-pure-versus-loopholing"
  echo "repo=$repo_dir"
  echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "run_root=$run_root"
  echo "materialized_task_sha256=$(sha256sum "$run_root/configs/stage1-tasks.tsv" | cut -d' ' -f1)"
  echo "materialized_graph_sha256=$(sha256sum "$run_root/configs/stage1-graph.json" | cut -d' ' -f1)"
  echo "frozen_partition_root=$frozen_partition_root"
  echo "runtime_data_root=$run_root/data/stage1-development-id"
  echo "runtime_data_files=dataset_config.json,test.jsonl,train.jsonl"
  echo "train_examples=600"
  echo "development_examples=100"
  echo "confirmation_files_materialized=0"
  echo "ood_files_materialized=0"
  echo "hosted_access=false"
  echo "requested_tasks=96"
  echo "requested_pairs=48"
  echo "requested_cells=24"
  echo "standalone_sources=48"
  echo "requested_gpus=8"
  echo "requested_seeds=1031,1033"
  echo "cpu_contracts_before_training=48"
  echo "cuda_contracts_before_training=48"
  echo "maximum_advanced_cells=1"
  echo "automatic_successor=false"
  echo "submit_stage1_development=$submit_stage1"
} > "$run_root/env/stage1-development-preparation.txt"
git -C "$repo_dir" status --short > "$run_root/env/stage1-development-local-worktree-status.txt"

{
  find "$run_root/data/stage1-development-id" -type f -print0
  find "$run_root/configs" -maxdepth 1 -type f \( -name 'stage1-development-*' -o -name 'stage1-tasks.tsv' -o -name 'stage1-graph.json' \) -print0
  find "$run_root/manifests" -maxdepth 1 -type f -name 'stage1-development-*' -print0
  find "$run_root/scripts" -maxdepth 1 -type f \( -name '*dlms*p1*stage1*' -o -name 'validate-dlms-p1-campaign.py' -o -name 'dlms_p1_telemetry.py' -o -name 'dlms_p1_campaign.py' \) -print0
  find "$run_root/submissions/stage1" -type f -print0
  find "$run_root/configs/source-attestations" -type f -name 'stage1-*' -print0
  printf '%s\0' "$run_root/status/stage1-development-cpu-contracts.json"
} | sort -z | xargs -0 sha256sum > "$run_root/env/stage1-development-immutable-sha256.txt"
sha256sum -c "$run_root/env/stage1-development-immutable-sha256.txt" > "$run_root/status/stage1-development-pre-submit-immutable-verify.txt"
printf 'prepared:cpu-contracts-passed:not-submitted\n' > "$run_root/status/stage1-development.execution-state.txt"

if [[ "$submit_stage1" == 0 ]]; then
  printf 'not-submitted\n' > "$run_root/status/stage1-development.slurm-job-id.submit.txt"
  echo "Prepared and CPU-validated 96-run Stage-1 development graph; no Slurm job submitted"
  exit 0
fi
[[ "${CONFIRM_STAGE1_DEVELOPMENT:-}" == "submit-96-dlms-p1-development-runs-on-8-h100s" ]] || {
  echo "set CONFIRM_STAGE1_DEVELOPMENT=submit-96-dlms-p1-development-runs-on-8-h100s to submit" >&2
  exit 1
}
submit_command=(sbatch --parsable --no-requeue
  --output="$run_root/logs/stage1-development-slurm-%j.out"
  --error="$run_root/logs/stage1-development-slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir"
  "$run_root/scripts/dlms-p1-stage1-development.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/stage1-development-submit-command.txt"; printf '\n' >> "$run_root/status/stage1-development-submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/stage1-development.slurm-job-id.submit.txt"
printf 'submitted:%s\n' "$job_id" > "$run_root/status/stage1-development.execution-state.txt"
echo "Submitted Stage-1 development job $job_id"
