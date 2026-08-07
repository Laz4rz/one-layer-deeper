#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
pdiff_dir="${PDIFF_DIR:-/admin/home/mikolaj/src/diff/PDiff}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-diffusion-gidd-uniform-e1-$(date -u +%Y%m%d-%H%M%S)}"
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
    "${run_dir}/inputs/benchmark" \
    "${run_dir}/inputs/pdiff/configs/model" \
    "${run_dir}/inputs/pdiff/configs" \
    "${run_dir}/inputs/pdiff/src/discrete_diffusion/algorithms" \
    "${run_dir}/inputs/pdiff/src/discrete_diffusion/models" \
    "${run_dir}/inputs/pdiff/src/discrete_diffusion/noise_schedules" \
    "${run_dir}/inputs/pdiff/src/discrete_diffusion/sampling" \
    "${run_dir}/checkpoints" \
    "${run_dir}/logs" \
    "${run_dir}/results" \
    "${run_dir}/status" \
    "${run_dir}/submissions/diffusion_gidd_uniform" \
    "${run_dir}/wandb"

cp "${script_dir}/diffusion-gidd-uniform-e1.sbatch" \
    "${run_dir}/diffusion-gidd-uniform-e1.sbatch"
cp "${script_dir}/run-baseline-worker.sh" "${run_dir}/run-baseline-worker.sh"
cp "${script_dir}/log-result-to-wandb.py" "${run_dir}/log-result-to-wandb.py"
cp "${script_dir}/configs/diffusion-gidd-uniform-e1.env" "${run_dir}/configs/"
cp "${script_dir}/configs/diffusion-gidd-uniform-e1.txt" "${run_dir}/configs/"
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" "${run_dir}/benchmark/manifests/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/submissions/diffusion_gidd_uniform/submission.py" \
    "${run_dir}/submissions/diffusion_gidd_uniform/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

cp "${pdiff_dir}/configs/gidd_brevo1_paper_notime_p1_diagnostic.yaml" \
    "${run_dir}/inputs/pdiff/configs/"
cp "${pdiff_dir}/configs/gidd_brevo1_paper_timecond_p1_nplus2.yaml" \
    "${run_dir}/inputs/pdiff/configs/"
cp "${pdiff_dir}/configs/model/dit_4l256d.yaml" \
    "${run_dir}/inputs/pdiff/configs/model/"
cp "${pdiff_dir}/src/discrete_diffusion/algorithms/gidd.py" \
    "${run_dir}/inputs/pdiff/src/discrete_diffusion/algorithms/"
cp "${pdiff_dir}/src/discrete_diffusion/models/common.py" \
    "${pdiff_dir}/src/discrete_diffusion/models/dit.py" \
    "${run_dir}/inputs/pdiff/src/discrete_diffusion/models/"
cp "${pdiff_dir}/src/discrete_diffusion/noise_schedules/gidd_constant_pi.py" \
    "${run_dir}/inputs/pdiff/src/discrete_diffusion/noise_schedules/"
cp "${pdiff_dir}/src/discrete_diffusion/sampling/gidd.py" \
    "${run_dir}/inputs/pdiff/src/discrete_diffusion/sampling/"

git -C "${pdiff_dir}" rev-parse HEAD >"${run_dir}/inputs/pdiff/base-commit.txt"
find "${run_dir}/inputs/pdiff" -type f ! -name SHA256SUMS -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/inputs/pdiff/SHA256SUMS"

chmod +x \
    "${run_dir}/diffusion-gidd-uniform-e1.sbatch" \
    "${run_dir}/log-result-to-wandb.py" \
    "${run_dir}/run-baseline-worker.sh"

job_id="$(sbatch \
    --parsable \
    --output="${run_dir}/logs/slurm-%j.out" \
    --error="${run_dir}/logs/slurm-%j.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir}" \
    "${run_dir}/diffusion-gidd-uniform-e1.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm job ${job_id}"
echo "Run directory: ${run_dir}"
