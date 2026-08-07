#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
selection_config="${SELECTION_CONFIG:-${script_dir}/configs/p1-selected-saturation-e1.tsv}"
run_name="${1:-p1-selected-saturation-e1-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
sampling_steps="1 2 4 8 16 32 64 128"
sampling_draws=8
sampling_seed=1117403
point_budget_seconds=30
runs_per_array_task=8
expected_runs="$(awk -F'\t' 'NR > 1 && NF {count++} END {print count + 0}' "${selection_config}")"
expected_array_tasks=$(((expected_runs + runs_per_array_task - 1) / runs_per_array_task))

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ "${expected_runs}" -lt 1 || "${expected_array_tasks}" -gt 4 ]]; then
    echo "Selection must contain 1--32 checkpoints" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi

mkdir -p \
    "${run_dir}/configs/runs" \
    "${run_dir}/configs/shards" \
    "${run_dir}/inputs/benchmark" \
    "${run_dir}/inputs/checkpoints" \
    "${run_dir}/inputs/paired-eval" \
    "${run_dir}/inputs/submissions" \
    "${run_dir}/logs" \
    "${run_dir}/results" \
    "${run_dir}/status" \
    "${run_dir}/wandb"

for script in \
    p1-paired-step-sweep.py \
    p1-paired-eval-checkpoint.py \
    accuracy-audit-checkpoint.py \
    proper-eval-checkpoint.py \
    run-p1-paired-saturation-worker.sh \
    p1-selected-saturation-e1.sbatch; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${selection_config}" "${run_dir}/configs/selection.tsv"
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" \
    "${run_dir}/inputs/h100_easy_e1.json"
cp "${repo_dir}/benchmark/api.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/validation.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

run_list="${run_dir}/configs/run-list.txt"
while IFS=$'\t' read -r selection_label training_run paired_eval_run run_id; do
    if [[ "${selection_label}" == "selection_label" ]]; then
        continue
    fi
    source_config="${training_run}/configs/runs/${run_id}.env"
    source_submission="${training_run}/submissions/${run_id}/submission.py"
    source_paired_eval="${paired_eval_run}/results/${run_id}.json"
    for required in "${source_config}" "${source_submission}" "${source_paired_eval}"; do
        if [[ ! -f "${required}" ]]; then
            echo "Missing source artifact: ${required}" >&2
            exit 1
        fi
    done
    # shellcheck disable=SC1090
    source "${source_config}"
    source_checkpoint="${training_run}/checkpoints/${run_id}/seed-${TRAINING_SEED}.pt"
    if [[ ! -f "${source_checkpoint}" ]]; then
        echo "Missing source checkpoint: ${source_checkpoint}" >&2
        exit 1
    fi

    mkdir -p "${run_dir}/inputs/submissions/${run_id}"
    cp "${source_config}" "${run_dir}/configs/runs/${run_id}.env"
    cp "${source_submission}" "${run_dir}/inputs/submissions/${run_id}/submission.py"
    cp "${source_checkpoint}" "${run_dir}/inputs/checkpoints/${run_id}-seed-${TRAINING_SEED}.pt"
    cp "${source_paired_eval}" "${run_dir}/inputs/paired-eval/${run_id}.json"
    printf '%s\n' \
        "SUBMISSION=inputs/submissions/${run_id}/submission.py" \
        "CHECKPOINT=inputs/checkpoints/${run_id}-seed-${TRAINING_SEED}.pt" \
        "SOURCE_PAIRED_EVAL=inputs/paired-eval/${run_id}.json" \
        "SELECTION_LABEL=${selection_label}" \
        "SAMPLING_STEPS=\"${sampling_steps}\"" \
        "SAMPLING_DRAWS=${sampling_draws}" \
        "SAMPLING_SEED=${sampling_seed}" \
        "POINT_BUDGET_SECONDS=${point_budget_seconds}" \
        >>"${run_dir}/configs/runs/${run_id}.env"
    printf '%s\n' "${run_id}" >>"${run_list}"
done <"${selection_config}"

if [[ "$(wc -l <"${run_list}")" -ne "${expected_runs}" ]]; then
    echo "Expected ${expected_runs} selected checkpoints" >&2
    exit 1
fi
split \
    --lines="${runs_per_array_task}" \
    --numeric-suffixes=0 \
    --suffix-length=2 \
    --additional-suffix=.txt \
    "${run_list}" \
    "${run_dir}/configs/shards/array-"
if [[ "$(find "${run_dir}/configs/shards" -type f -name 'array-*.txt' | wc -l)" -ne "${expected_array_tasks}" ]]; then
    echo "Expected ${expected_array_tasks} array shards" >&2
    exit 1
fi

find "${run_dir}/configs" "${run_dir}/inputs" -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"
chmod +x \
    "${run_dir}/p1-paired-step-sweep.py" \
    "${run_dir}/accuracy-audit-checkpoint.py" \
    "${run_dir}/proper-eval-checkpoint.py" \
    "${run_dir}/run-p1-paired-saturation-worker.sh" \
    "${run_dir}/p1-selected-saturation-e1.sbatch"

array_end=$((expected_array_tasks - 1))
job_id="$(sbatch \
    --parsable \
    --array="0-${array_end}%${expected_array_tasks}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/p1-selected-saturation-e1.sbatch")"
printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm array ${job_id} with ${expected_array_tasks} tasks"
echo "Run directory: ${run_dir}"
