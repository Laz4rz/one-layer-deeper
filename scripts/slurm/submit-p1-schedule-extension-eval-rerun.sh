#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
training_dir="${1:?training root is required}"
source_eval_dir="${2:?failed evaluation root is required}"
eval_name="${3:-$(basename "${training_dir}")-eval-rerun-$(date -u +%Y%m%d-%H%M%S)}"
eval_dir="${run_root}/${eval_name}"

for required in \
    "${venv_dir}/bin/python" \
    "${training_dir}/campaign.json" \
    "${source_eval_dir}/configs/run-list.txt" \
    "${script_dir}/p1-schedule-extension-eval.sbatch" \
    "${script_dir}/run-p1-schedule-extension-eval-worker.sh" \
    "${script_dir}/proper-eval-checkpoint.py" \
    "${script_dir}/log-proper-eval-to-wandb.py"; do
    if [[ ! -e "${required}" ]]; then
        echo "Missing required input: ${required}" >&2
        exit 1
    fi
done
if [[ -e "${eval_dir}" ]]; then
    echo "Evaluation root already exists: ${eval_dir}" >&2
    exit 1
fi

mkdir -p "${eval_dir}"/{configs,inputs,logs/runs,results,status/runs,wandb}
cp -a "${source_eval_dir}/configs/." "${eval_dir}/configs/"
cp "${training_dir}/campaign.json" "${eval_dir}/campaign.json"
printf '%s\n' "${training_dir}" >"${eval_dir}/source-training-root.txt"
printf '%s\n' "${source_eval_dir}" >"${eval_dir}/supersedes-eval-root.txt"
for script in \
    p1-schedule-extension-eval.sbatch \
    run-p1-schedule-extension-eval-worker.sh \
    proper-eval-checkpoint.py \
    log-proper-eval-to-wandb.py; do
    cp "${script_dir}/${script}" "${eval_dir}/${script}"
    chmod +x "${eval_dir}/${script}"
done

find \
    "${eval_dir}" -type f ! -name SHA256SUMS -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${eval_dir}/SHA256SUMS"

array_count="$(find "${eval_dir}/configs/shards" -type f -name 'array-*.txt' | wc -l)"
array_end=$((array_count - 1))
evaluation_job_id="$(sbatch \
    --parsable \
    --array="0-${array_end}%4" \
    --output="${eval_dir}/logs/slurm-%A_%a.out" \
    --error="${eval_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${eval_dir},TRAINING_DIR=${training_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${eval_dir}/p1-schedule-extension-eval.sbatch")"
printf '%s\n' "${evaluation_job_id}" >"${eval_dir}/slurm-job-id.txt"

echo "Submitted evaluation array ${evaluation_job_id}"
echo "Evaluation root: ${eval_dir}"
