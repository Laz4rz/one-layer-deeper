#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-e1-replicated-eval-$(date -u +%Y%m%d-%H%M%S)}"
source_run="${2:-${SOURCE_RUN:-${run_root}/e1-replicated-screen-seed-blocked-20260805}}"
summary_script="${3:-summarize-e1-replicated-eval.py}"
slurm_time_limit="${SLURM_TIME_LIMIT:-00:12:00}"
run_dir="${run_root}/${run_name}"
expected_runs="${EXPECTED_RUNS:-32}"
expected_array_tasks="${EXPECTED_ARRAY_TASKS:-4}"
runs_per_array_task=$(((expected_runs + expected_array_tasks - 1) / expected_array_tasks))
array_concurrency="${ARRAY_CONCURRENCY:-4}"
sampling_draws=8
sampling_seed=1117403
corruption_draws=8
corruption_seed=917403

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ "${runs_per_array_task}" -gt 8 ]]; then
    echo "The evaluator needs ${runs_per_array_task} runs per node; at most eight are available" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi
for required in "${source_run}/configs/run-list.txt" "${source_run}/slurm-job-id.txt"; do
    if [[ ! -f "${required}" ]]; then
        echo "Missing source training artifact: ${required}" >&2
        exit 1
    fi
done

mkdir -p \
    "${run_dir}/configs/runs" \
    "${run_dir}/configs/shards" \
    "${run_dir}/inputs/benchmark" \
    "${run_dir}/inputs/checkpoints" \
    "${run_dir}/inputs/manifests" \
    "${run_dir}/inputs/original-results" \
    "${run_dir}/inputs/submissions" \
    "${run_dir}/logs/runs" \
    "${run_dir}/results" \
    "${run_dir}/status/runs" \
    "${run_dir}/wandb"

for script in \
    e1-replicated-eval.sbatch \
    run-e1-replicated-eval-worker.sh \
    proper-eval-checkpoint.py \
    p1-paired-eval-checkpoint.py \
    accuracy-audit-checkpoint.py \
    log-proper-eval-to-wandb.py \
    log-p1-paired-eval-to-wandb.py \
    "${summary_script}"; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${repo_dir}/benchmark/api.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/validation.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"
cp "${source_run}/configs/run-list.txt" "${run_dir}/configs/run-list.txt"

if [[ "$(wc -l <"${run_dir}/configs/run-list.txt")" -ne "${expected_runs}" ]]; then
    echo "Expected ${expected_runs} source runs" >&2
    exit 1
fi

while IFS= read -r run_id; do
    source_config="${source_run}/configs/runs/${run_id}.env"
    source_manifest="${source_run}/benchmark/manifests/${run_id}.json"
    source_submission="${source_run}/submissions/${run_id}/submission.py"
    source_result="${source_run}/results/${run_id}.json"
    source_status="${source_run}/status/runs/${run_id}.exit-code"
    for required in \
        "${source_config}" \
        "${source_manifest}" \
        "${source_submission}" \
        "${source_result}" \
        "${source_status}"; do
        if [[ ! -f "${required}" ]]; then
            echo "Missing source artifact: ${required}" >&2
            exit 1
        fi
    done
    if [[ "$(tr -d '\n' <"${source_status}")" != 0 ]]; then
        echo "Source training failed: ${run_id}" >&2
        exit 1
    fi

    # shellcheck disable=SC1090
    source "${source_config}"
    source_checkpoint="${source_run}/checkpoints/${run_id}/seed-${TRAINING_SEED}.pt"
    if [[ ! -f "${source_checkpoint}" ]]; then
        echo "Missing source checkpoint: ${source_checkpoint}" >&2
        exit 1
    fi

    mkdir -p "${run_dir}/inputs/submissions/${run_id}"
    cp "${source_config}" "${run_dir}/configs/runs/${run_id}.env"
    cp "${source_manifest}" "${run_dir}/inputs/manifests/${run_id}.json"
    cp "${source_submission}" \
        "${run_dir}/inputs/submissions/${run_id}/submission.py"
    cp "${source_result}" "${run_dir}/inputs/original-results/${run_id}.json"
    cp "${source_checkpoint}" \
        "${run_dir}/inputs/checkpoints/${run_id}-seed-${TRAINING_SEED}.pt"
    printf '%s\n' \
        "MANIFEST=inputs/manifests/${run_id}.json" \
        "SUBMISSION=inputs/submissions/${run_id}/submission.py" \
        "CHECKPOINT=inputs/checkpoints/${run_id}-seed-${TRAINING_SEED}.pt" \
        "ORIGINAL_RESULT=inputs/original-results/${run_id}.json" \
        "SAMPLING_DRAWS=${sampling_draws}" \
        "SAMPLING_SEED=${sampling_seed}" \
        "CORRUPTION_DRAWS=${corruption_draws}" \
        "CORRUPTION_SEED=${corruption_seed}" \
        >>"${run_dir}/configs/runs/${run_id}.env"
done <"${run_dir}/configs/run-list.txt"

split \
    --lines="${runs_per_array_task}" \
    --numeric-suffixes=0 \
    --suffix-length=2 \
    --additional-suffix=.txt \
    "${run_dir}/configs/run-list.txt" \
    "${run_dir}/configs/shards/array-"

shard_count="$(find "${run_dir}/configs/shards" -type f -name 'array-*.txt' | wc -l)"
if [[ "${shard_count}" -ne "${expected_array_tasks}" ]]; then
    echo "Expected ${expected_array_tasks} shards, found ${shard_count}" >&2
    exit 1
fi

find \
    "${run_dir}/configs" \
    "${run_dir}/inputs" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/e1-replicated-eval.sbatch" \
    "${run_dir}/run-e1-replicated-eval-worker.sh" \
    "${run_dir}/proper-eval-checkpoint.py" \
    "${run_dir}/p1-paired-eval-checkpoint.py" \
    "${run_dir}/accuracy-audit-checkpoint.py" \
    "${run_dir}/log-proper-eval-to-wandb.py" \
    "${run_dir}/log-p1-paired-eval-to-wandb.py" \
    "${run_dir}/${summary_script}"

array_end=$((expected_array_tasks - 1))
job_id="$(sbatch \
    --parsable \
    --time="${slurm_time_limit}" \
    --array="0-${array_end}%${array_concurrency}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/e1-replicated-eval.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm array ${job_id} with ${expected_array_tasks} tasks and concurrency ${array_concurrency}"
echo "Run directory: ${run_dir}"
