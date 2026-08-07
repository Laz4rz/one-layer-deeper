#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-p0-prediction-audit-e1-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"

grid_run="${run_root}/p0-arch-batch-lr-grid-e1-20260804-052559"
old_s_run="${run_root}/p0-size-lr-sweep-e1-20260804"

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi

mkdir -p \
    "${run_dir}/configs" \
    "${run_dir}/inputs/submissions" \
    "${run_dir}/logs" \
    "${run_dir}/results" \
    "${run_dir}/status"

cp "${script_dir}/checkpoint-prediction-audit.py" "${run_dir}/"
cp "${script_dir}/prediction-audit-e1.sbatch" "${run_dir}/"
cp "${script_dir}/run-checkpoint-prediction-audit-worker.sh" "${run_dir}/"
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" \
    "${run_dir}/inputs/h100_easy_e1.json"

declare -A submissions=(
    [plateau_raw]="${grid_run}/submissions/p0-d8-w512-bs64-lr02-e1/submission.py"
    [max_train]="${grid_run}/submissions/p0-d4-w512-bs512-lr06-e1/submission.py"
    [best_heldout_band]="${grid_run}/submissions/p0-d8-w512-bs64-lr07-e1/submission.py"
    [old_s_control]="${old_s_run}/submissions/p0-s-lr4p2e-4-e1/submission.py"
)
declare -A checkpoints=(
    [plateau_raw]="${grid_run}/checkpoints/p0-d8-w512-bs64-lr02-e1/seed-74.pt"
    [max_train]="${grid_run}/checkpoints/p0-d4-w512-bs512-lr06-e1/seed-74.pt"
    [best_heldout_band]="${grid_run}/checkpoints/p0-d8-w512-bs64-lr07-e1/seed-74.pt"
    [old_s_control]="${old_s_run}/checkpoints/p0-s-lr4p2e-4-e1/seed-74.pt"
)

config_file="${run_dir}/configs/checkpoints.tsv"
for checkpoint_id in plateau_raw max_train best_heldout_band old_s_control; do
    submission_copy="${run_dir}/inputs/submissions/${checkpoint_id}.py"
    cp "${submissions[${checkpoint_id}]}" "${submission_copy}"
    if [[ ! -f "${checkpoints[${checkpoint_id}]}" ]]; then
        echo "Missing checkpoint: ${checkpoints[${checkpoint_id}]}" >&2
        exit 1
    fi
    printf '%s\t%s\t%s\n' \
        "${checkpoint_id}" \
        "${submission_copy}" \
        "${checkpoints[${checkpoint_id}]}" \
        >>"${config_file}"
done

sha256sum \
    "${run_dir}/checkpoint-prediction-audit.py" \
    "${run_dir}/prediction-audit-e1.sbatch" \
    "${run_dir}/run-checkpoint-prediction-audit-worker.sh" \
    "${run_dir}/inputs/h100_easy_e1.json" \
    "${run_dir}"/inputs/submissions/*.py \
    >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/checkpoint-prediction-audit.py" \
    "${run_dir}/prediction-audit-e1.sbatch" \
    "${run_dir}/run-checkpoint-prediction-audit-worker.sh"

job_id="$(sbatch \
    --parsable \
    --output="${run_dir}/logs/slurm-%j.out" \
    --error="${run_dir}/logs/slurm-%j.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir}" \
    "${run_dir}/prediction-audit-e1.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm job ${job_id}"
echo "Run directory: ${run_dir}"
