#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
config_file="${script_dir}/configs/p1-schedule-extension.env"
run_name="${1:-p1-schedule-extension-$(date -u +%Y%m%d-%H%M%S)}"
eval_name="${run_name}-eval"
run_dir="${run_root}/${run_name}"
eval_dir="${run_root}/${eval_name}"

for required in \
    "${venv_dir}/bin/python" \
    "${config_file}" \
    "${script_dir}/prepare-p1-schedule-extension.py" \
    "${script_dir}/p1-schedule-extension.sbatch" \
    "${script_dir}/p1-schedule-extension-eval.sbatch"; do
    if [[ ! -e "${required}" ]]; then
        echo "Missing required input: ${required}" >&2
        exit 1
    fi
done

# shellcheck disable=SC1090
source "${config_file}"

"${venv_dir}/bin/python" "${script_dir}/prepare-p1-schedule-extension.py" \
    --repo-dir "${repo_dir}" \
    --run-dir "${run_dir}" \
    --eval-dir "${eval_dir}" \
    --source-training-root "${SOURCE_TRAINING_ROOT}" \
    --source-eval-root "${SOURCE_EVAL_ROOT}" \
    --extension-seconds "${EXTENSION_SECONDS}" \
    --schedule-min-factor "${SCHEDULE_MIN_FACTOR}" \
    --wsd-warmup-fraction "${WSD_WARMUP_FRACTION}" \
    --wsd-stable-fraction "${WSD_STABLE_FRACTION}" \
    --runs-per-node "${RUNS_PER_NODE}"

if [[ "${PREPARE_ONLY:-0}" == "1" ]]; then
    echo "Prepared training root without submission: ${run_dir}"
    echo "Prepared evaluation root without submission: ${eval_dir}"
    exit 0
fi

train_array_end="$(find "${run_dir}/configs/shards" -type f -name 'array-*.txt' | wc -l)"
train_array_end=$((train_array_end - 1))
eval_array_end="$(find "${eval_dir}/configs/shards" -type f -name 'array-*.txt' | wc -l)"
eval_array_end=$((eval_array_end - 1))

training_job_id="$(sbatch \
    --parsable \
    --array="0-${train_array_end}%${TRAIN_ARRAY_CONCURRENCY}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/p1-schedule-extension.sbatch")"
printf '%s\n' "${training_job_id}" >"${run_dir}/slurm-job-id.txt"

evaluation_job_id="$(sbatch \
    --parsable \
    --dependency="afterok:${training_job_id}" \
    --array="0-${eval_array_end}%${EVAL_ARRAY_CONCURRENCY}" \
    --output="${eval_dir}/logs/slurm-%A_%a.out" \
    --error="${eval_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${eval_dir},TRAINING_DIR=${run_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${eval_dir}/p1-schedule-extension-eval.sbatch")"
printf '%s\n' "${evaluation_job_id}" >"${eval_dir}/slurm-job-id.txt"

echo "Submitted training array ${training_job_id}"
echo "Submitted dependent evaluation array ${evaluation_job_id}"
echo "Training root: ${run_dir}"
echo "Evaluation root: ${eval_dir}"
