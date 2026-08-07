#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-vanilla-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi

mkdir -p \
    "${run_dir}/benchmark/manifests" \
    "${run_dir}/configs" \
    "${run_dir}/logs" \
    "${run_dir}/results" \
    "${run_dir}/status" \
    "${run_dir}/submissions/baseline_adamw" \
    "${run_dir}/wandb"

cp "${script_dir}/baseline-node.sbatch" "${run_dir}/baseline-node.sbatch"
cp "${script_dir}/run-baseline-worker.sh" "${run_dir}/run-baseline-worker.sh"
cp "${script_dir}/log-result-to-wandb.py" "${run_dir}/log-result-to-wandb.py"
cp "${script_dir}/configs/"*.env "${run_dir}/configs/"
cp "${script_dir}/configs/vanilla-all.txt" "${run_dir}/configs/vanilla-all.txt"
cp "${repo_dir}/benchmark/manifests/h100_easy_"*.json "${run_dir}/benchmark/manifests/"
cp "${repo_dir}/benchmark/manifests/h100_medium_"*.json "${run_dir}/benchmark/manifests/"
cp \
    "${repo_dir}/submissions/baseline_adamw/submission.py" \
    "${run_dir}/submissions/baseline_adamw/submission.py"

chmod +x \
    "${run_dir}/log-result-to-wandb.py" \
    "${run_dir}/run-baseline-worker.sh"

job_id="$(sbatch \
    --parsable \
    --output="${run_dir}/logs/slurm-%j.out" \
    --error="${run_dir}/logs/slurm-%j.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir}" \
    "${run_dir}/baseline-node.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm job ${job_id}"
echo "Run directory: ${run_dir}"
