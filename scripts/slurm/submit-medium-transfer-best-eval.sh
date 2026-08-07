#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
training_name="${1:?training run name is required}"
evaluation_name="${2:-${training_name}-eval}"
training_dir="${run_root}/${training_name}"
run_dir="${run_root}/${evaluation_name}"

if [[ ! -d "${training_dir}" ]]; then
    echo "Missing training run: ${training_dir}" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Evaluation run already exists: ${run_dir}" >&2
    exit 1
fi
if [[ "$(find "${training_dir}/status/runs" -type f -name '*.exit-code' | wc -l)" -ne 32 ]]; then
    echo "Training run does not have 32 worker statuses" >&2
    exit 1
fi
if find "${training_dir}/status/runs" -type f -name '*.exit-code' -exec awk '$1 != 0 {bad=1} END {exit bad}' {} +; then
    :
else
    echo "Training run has nonzero worker status" >&2
    exit 1
fi

mkdir -p \
    "${run_dir}/benchmark/manifests" \
    "${run_dir}/configs/runs" \
    "${run_dir}/configs/shards" \
    "${run_dir}/inputs/checkpoints" \
    "${run_dir}/inputs/original-results" \
    "${run_dir}/inputs" \
    "${run_dir}/logs/runs" \
    "${run_dir}/results" \
    "${run_dir}/status/runs" \
    "${run_dir}/submissions" \
    "${run_dir}/wandb"

for script in \
    medium-transfer-best-eval.sbatch \
    run-e1-replicated-eval-worker.sh \
    p1-paired-eval-checkpoint.py \
    accuracy-audit-checkpoint.py \
    proper-eval-checkpoint.py \
    log-p1-paired-eval-to-wandb.py \
    log-proper-eval-to-wandb.py \
    summarize-medium-transfer-best-eval.py \
    analyze-medium-transfer-best-reuse.py; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${training_dir}/configs/run-list.txt" "${run_dir}/configs/"
cp "${training_dir}/configs/shards/"*.txt "${run_dir}/configs/shards/"
cp "${training_dir}/inputs/task-contract-audit.json" "${run_dir}/inputs/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

while IFS= read -r run_id; do
    [[ -n "${run_id}" ]] || continue
    source_config="${training_dir}/configs/runs/${run_id}.env"
    set -a
    # shellcheck disable=SC1090
    source "${source_config}"
    set +a
    checkpoint_source="${training_dir}/checkpoints/${run_id}/seed-${TRAINING_SEED}.pt"
    original_source="${training_dir}/results/${run_id}.json"
    if [[ ! -f "${checkpoint_source}" || ! -f "${original_source}" ]]; then
        echo "Missing checkpoint or original result for ${run_id}" >&2
        exit 1
    fi
    mkdir -p "${run_dir}/submissions/${run_id}"
    cp "${training_dir}/${MANIFEST}" "${run_dir}/benchmark/manifests/${run_id}.json"
    cp "${training_dir}/${SUBMISSION}" "${run_dir}/submissions/${run_id}/submission.py"
    checkpoint_name="${run_id}-seed-${TRAINING_SEED}.pt"
    cp "${checkpoint_source}" "${run_dir}/inputs/checkpoints/${checkpoint_name}"
    cp "${original_source}" "${run_dir}/inputs/original-results/${run_id}.json"
    cp "${source_config}" "${run_dir}/configs/runs/${run_id}.env"
    printf '%s\n' \
        "CHECKPOINT=inputs/checkpoints/${checkpoint_name}" \
        "ORIGINAL_RESULT=inputs/original-results/${run_id}.json" \
        "SAMPLING_DRAWS=8" \
        "SAMPLING_SEED=1729" \
        "CORRUPTION_DRAWS=8" \
        "CORRUPTION_SEED=2718" \
        >>"${run_dir}/configs/runs/${run_id}.env"
done <"${run_dir}/configs/run-list.txt"

if [[ "$(find "${run_dir}/inputs/checkpoints" -type f -name '*.pt' | wc -l)" -ne 32 ]]; then
    echo "Expected 32 staged checkpoints" >&2
    exit 1
fi
printf '%s\n' "${training_dir}" >"${run_dir}/source-training-root.txt"

find \
    "${run_dir}/benchmark" \
    "${run_dir}/configs" \
    "${run_dir}/inputs" \
    "${run_dir}/submissions" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/medium-transfer-best-eval.sbatch" \
    "${run_dir}/run-e1-replicated-eval-worker.sh" \
    "${run_dir}/log-p1-paired-eval-to-wandb.py" \
    "${run_dir}/log-proper-eval-to-wandb.py"

job_id="$(sbatch \
    --parsable \
    --array='0-3%4' \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/medium-transfer-best-eval.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm array ${job_id} with four tasks and concurrency four"
echo "Run directory: ${run_dir}"
