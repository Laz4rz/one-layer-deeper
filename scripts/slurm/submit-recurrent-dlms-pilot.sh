#!/usr/bin/env bash

set -euo pipefail

repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
canonical_dir="${CANONICAL_DIR:-/admin/home/mikolaj/scripts/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
timestamp="$(date -u +%Y%m%d-%H%M%S)"
run_dir="${run_root}/recurrent-dlms-pilot-e1-${timestamp}"

mkdir -p \
    "${run_dir}/inputs" \
    "${run_dir}/configs" \
    "${run_dir}/logs/runs" \
    "${run_dir}/results" \
    "${run_dir}/checkpoints" \
    "${run_dir}/status/runs" \
    "${run_dir}/provenance"

cp "${canonical_dir}/recurrent-dlms-pilot.sbatch" "${run_dir}/recurrent-dlms-pilot.sbatch"
cp "${canonical_dir}/recurrent-dlms-pilot.py" "${run_dir}/inputs/recurrent-dlms-pilot.py"
cp "${canonical_dir}/run-recurrent-dlms-pilot-worker.sh" "${run_dir}/inputs/run-recurrent-dlms-pilot-worker.sh"
cp "${canonical_dir}/summarize-recurrent-dlms.py" "${run_dir}/inputs/summarize-recurrent-dlms.py"
cp "${canonical_dir}/configs/recurrent-dlms-pilot-e1.tsv" "${run_dir}/configs/recurrent-dlms-pilot-e1.tsv"
cp "${repo_dir}/submissions/recurrent_dlms/submission.py" "${run_dir}/inputs/recurrent-dlms-submission.py"
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" "${run_dir}/inputs/h100_easy_e1.json"
chmod +x "${run_dir}/inputs/run-recurrent-dlms-pilot-worker.sh"

git -C "${repo_dir}" rev-parse HEAD >"${run_dir}/provenance/git-head.txt"
git -C "${repo_dir}" status --short >"${run_dir}/provenance/git-status.txt"
sha256sum \
    "${run_dir}/recurrent-dlms-pilot.sbatch" \
    "${run_dir}/inputs/recurrent-dlms-pilot.py" \
    "${run_dir}/inputs/run-recurrent-dlms-pilot-worker.sh" \
    "${run_dir}/inputs/summarize-recurrent-dlms.py" \
    "${run_dir}/inputs/recurrent-dlms-submission.py" \
    "${run_dir}/inputs/h100_easy_e1.json" \
    "${run_dir}/configs/recurrent-dlms-pilot-e1.tsv" \
    >"${run_dir}/provenance/sha256sums.txt"

job_id="$({ sbatch \
    --parsable \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},EXPECTED_RUNS=24" \
    --output="${run_dir}/logs/slurm-%j.out" \
    --error="${run_dir}/logs/slurm-%j.err" \
    "${run_dir}/recurrent-dlms-pilot.sbatch"; })"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
printf '%s\n' "${run_dir}" >"${run_root}/latest-recurrent-dlms-pilot-e1.txt"
printf 'RUN_DIR=%s\nJOB_ID=%s\n' "${run_dir}" "${job_id}"
