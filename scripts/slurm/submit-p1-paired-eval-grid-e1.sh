#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
source_run="${SOURCE_RUN:-${run_root}/p1-arch-batch-lr-grid-e1-20260805-053951}"
run_name="${1:-p1-paired-eval-grid-e1-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
expected_runs=360
runs_per_array_task=8
expected_array_tasks=45
array_concurrency=16
sampling_draws=8
sampling_seed=1117403
corruption_draws=8
corruption_seed=917403

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi
for required in \
    "${source_run}/configs/p1-arch-batch-lr-grid-e1.txt" \
    "${source_run}/slurm-job-id.txt"; do
    if [[ ! -f "${required}" ]]; then
        echo "Missing source sweep artifact: ${required}" >&2
        exit 1
    fi
done

mkdir -p \
    "${run_dir}/configs/runs" \
    "${run_dir}/configs/shards" \
    "${run_dir}/inputs/benchmark" \
    "${run_dir}/inputs/original-results" \
    "${run_dir}/inputs/submissions" \
    "${run_dir}/logs/runs" \
    "${run_dir}/results" \
    "${run_dir}/status/runs" \
    "${run_dir}/wandb"

for script in \
    p1-paired-eval-checkpoint.py \
    accuracy-audit-checkpoint.py \
    proper-eval-checkpoint.py \
    log-p1-paired-eval-to-wandb.py \
    run-p1-paired-eval-worker.sh \
    p1-paired-eval-grid-e1.sbatch; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" \
    "${run_dir}/inputs/h100_easy_e1.json"
cp "${repo_dir}/benchmark/api.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/validation.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

run_list="${run_dir}/configs/run-list.txt"
cp "${source_run}/configs/p1-arch-batch-lr-grid-e1.txt" "${run_list}"
if [[ "$(wc -l <"${run_list}")" -ne "${expected_runs}" ]]; then
    echo "Expected ${expected_runs} source runs" >&2
    exit 1
fi

while IFS= read -r run_id; do
    source_config="${source_run}/configs/runs/${run_id}.env"
    source_submission="${source_run}/submissions/${run_id}/submission.py"
    source_result="${source_run}/results/${run_id}.json"
    source_checkpoint="${source_run}/checkpoints/${run_id}/seed-74.pt"
    for required in \
        "${source_config}" \
        "${source_submission}" \
        "${source_result}" \
        "${source_checkpoint}"; do
        if [[ ! -f "${required}" ]]; then
            echo "Missing source artifact: ${required}" >&2
            exit 1
        fi
    done

    mkdir -p "${run_dir}/inputs/submissions/${run_id}"
    cp "${source_submission}" \
        "${run_dir}/inputs/submissions/${run_id}/submission.py"
    cp "${source_result}" \
        "${run_dir}/inputs/original-results/${run_id}.json"
    cp "${source_config}" "${run_dir}/configs/runs/${run_id}.env"
    printf '%s\n' \
        "SUBMISSION=inputs/submissions/${run_id}/submission.py" \
        "ORIGINAL_RESULT=inputs/original-results/${run_id}.json" \
        "SOURCE_CHECKPOINT=${source_checkpoint}" \
        "SAMPLING_DRAWS=${sampling_draws}" \
        "SAMPLING_SEED=${sampling_seed}" \
        "CORRUPTION_DRAWS=${corruption_draws}" \
        "CORRUPTION_SEED=${corruption_seed}" \
        >>"${run_dir}/configs/runs/${run_id}.env"
done <"${run_list}"

split \
    --lines="${runs_per_array_task}" \
    --numeric-suffixes=0 \
    --suffix-length=2 \
    --additional-suffix=.txt \
    "${run_list}" \
    "${run_dir}/configs/shards/array-"

shard_count="$(find "${run_dir}/configs/shards" -type f -name 'array-*.txt' | wc -l)"
if [[ "${shard_count}" -ne "${expected_array_tasks}" ]]; then
    echo "Expected ${expected_array_tasks} shards, found ${shard_count}" >&2
    exit 1
fi
while IFS= read -r shard; do
    if [[ "$(wc -l <"${shard}")" -ne "${runs_per_array_task}" ]]; then
        echo "Invalid shard size: ${shard}" >&2
        exit 1
    fi
done < <(find "${run_dir}/configs/shards" -type f -name 'array-*.txt' | sort)

find \
    "${run_dir}/configs" \
    "${run_dir}/inputs" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/p1-paired-eval-checkpoint.py" \
    "${run_dir}/accuracy-audit-checkpoint.py" \
    "${run_dir}/proper-eval-checkpoint.py" \
    "${run_dir}/log-p1-paired-eval-to-wandb.py" \
    "${run_dir}/run-p1-paired-eval-worker.sh" \
    "${run_dir}/p1-paired-eval-grid-e1.sbatch"

array_end=$((expected_array_tasks - 1))
job_id="$(sbatch \
    --parsable \
    --array="0-${array_end}%${array_concurrency}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/p1-paired-eval-grid-e1.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm array ${job_id} with ${expected_array_tasks} tasks and concurrency ${array_concurrency}"
echo "Run directory: ${run_dir}"
