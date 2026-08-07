#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-timecond-p1-warmups-and-saturation-e1-$(date -u +%Y%m%d-%H%M%S)}"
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
    "${run_dir}/checkpoints" \
    "${run_dir}/configs" \
    "${run_dir}/inputs/benchmark" \
    "${run_dir}/inputs" \
    "${run_dir}/logs" \
    "${run_dir}/results" \
    "${run_dir}/status" \
    "${run_dir}/submissions/diffusion_gidd_uniform_timecond_warmup30" \
    "${run_dir}/submissions/diffusion_gidd_uniform_timecond_warmup1000" \
    "${run_dir}/wandb"

cp "${script_dir}/timecond-p1-warmups-and-saturation-e1.sbatch" "${run_dir}/"
cp "${script_dir}/run-baseline-worker.sh" "${run_dir}/"
cp "${script_dir}/log-result-to-wandb.py" "${run_dir}/"
cp "${script_dir}/checkpoint-step-sweep.py" "${run_dir}/"
cp "${script_dir}/configs/timecond-p1-warmup30-e1.env" "${run_dir}/configs/"
cp "${script_dir}/configs/timecond-p1-warmup1000-e1.env" "${run_dir}/configs/"
cp "${script_dir}/configs/timecond-p1-warmups-e1.txt" "${run_dir}/configs/"
cp "${script_dir}/configs/timecond-p1-warmups-and-saturation-e1.env" \
    "${run_dir}/configs/"
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" \
    "${run_dir}/benchmark/manifests/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/submissions/diffusion_gidd_uniform/submission.py" \
    "${run_dir}/submissions/diffusion_gidd_uniform_timecond_warmup30/"
cp "${repo_dir}/submissions/diffusion_gidd_uniform/submission.py" \
    "${run_dir}/submissions/diffusion_gidd_uniform_timecond_warmup1000/"
sed -i \
    's/^WARMUP_STEPS = 30$/WARMUP_STEPS = 1_000/' \
    "${run_dir}/submissions/diffusion_gidd_uniform_timecond_warmup1000/submission.py"
grep -qx 'WARMUP_STEPS = 30' \
    "${run_dir}/submissions/diffusion_gidd_uniform_timecond_warmup30/submission.py"
grep -qx 'WARMUP_STEPS = 1_000' \
    "${run_dir}/submissions/diffusion_gidd_uniform_timecond_warmup1000/submission.py"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

find \
    "${run_dir}/benchmark" \
    "${run_dir}/configs" \
    "${run_dir}/inputs" \
    "${run_dir}/submissions" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/checkpoint-step-sweep.py" \
    "${run_dir}/log-result-to-wandb.py" \
    "${run_dir}/run-baseline-worker.sh" \
    "${run_dir}/timecond-p1-warmups-and-saturation-e1.sbatch"

job_id="$(sbatch \
    --parsable \
    --output="${run_dir}/logs/slurm-%j.out" \
    --error="${run_dir}/logs/slurm-%j.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir}" \
    "${run_dir}/timecond-p1-warmups-and-saturation-e1.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm job ${job_id}"
echo "Run directory: ${run_dir}"
