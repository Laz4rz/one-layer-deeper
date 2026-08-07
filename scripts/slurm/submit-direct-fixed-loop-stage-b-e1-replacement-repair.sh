#!/usr/bin/env bash

set -euo pipefail

parent_dir="${1:?usage: submit-direct-fixed-loop-stage-b-e1-replacement-repair.sh STAGE_B_RUN_DIR}"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
canonical_dir="${CANONICAL_DIR:-/admin/home/mikolaj/scripts/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
parent_job_id="$(tr -d '[:space:]' <"${parent_dir}/slurm-job-id.txt")"
timestamp="$(date -u +%Y%m%d-%H%M%S)"
run_dir="${run_root}/direct-fixed-loop-stage-b-e1-replacement-repair-${timestamp}"

mkdir -p "${run_dir}/inputs" "${run_dir}/configs" "${run_dir}/logs/runs" \
    "${run_dir}/results" "${run_dir}/checkpoints" "${run_dir}/status/runs" "${run_dir}/provenance"
cp "${canonical_dir}/direct-fixed-loop-stage-b-e1-replacement-repair.sbatch" "${run_dir}/repair.sbatch"
cp "${canonical_dir}/run-direct-fixed-loop-stage-b-e1-replacement-worker.sh" "${run_dir}/inputs/run-direct-fixed-loop-stage-b-e1-replacement-worker.sh"
cp "${canonical_dir}/direct-fixed-loop-time-sweep.py" "${run_dir}/inputs/direct-fixed-loop-time-sweep.py"
cp "${canonical_dir}/prepare-direct-fixed-loop-stage-b-e1-replacement-repair.py" "${run_dir}/inputs/prepare.py"
cp "${canonical_dir}/audit-direct-fixed-loop-stage.py" "${run_dir}/inputs/audit.py"
cp "${canonical_dir}/summarize-direct-fixed-loop-stage-a.py" "${run_dir}/inputs/summarize.py"
cp "${repo_dir}/submissions/recurrent_forward/submission.py" "${run_dir}/inputs/recurrent-forward-submission.py"
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" "${run_dir}/inputs/e1.json"
cp "${parent_dir}/configs/stage-b-grid.tsv" "${run_dir}/inputs/parent-stage-b-grid.tsv"
chmod +x "${run_dir}/inputs/run-direct-fixed-loop-stage-b-e1-replacement-worker.sh"

"${venv_dir}/bin/python" -P "${run_dir}/inputs/prepare.py" \
    --source-grid "${run_dir}/inputs/parent-stage-b-grid.tsv" \
    --output "${run_dir}/configs/stage-b-e1-replacement-grid.tsv"
printf '%s\n' "${parent_dir}" >"${run_dir}/provenance/parent-run-dir.txt"
printf '%s\n' "${parent_job_id}" >"${run_dir}/provenance/parent-job-id.txt"
git -C "${repo_dir}" rev-parse HEAD >"${run_dir}/provenance/git-head.txt"
git -C "${repo_dir}" status --short >"${run_dir}/provenance/git-status.txt"
sha256sum "${run_dir}/repair.sbatch" "${run_dir}/inputs/run-direct-fixed-loop-stage-b-e1-replacement-worker.sh" \
    "${run_dir}/inputs/direct-fixed-loop-time-sweep.py" "${run_dir}/inputs/prepare.py" \
    "${run_dir}/inputs/audit.py" "${run_dir}/inputs/summarize.py" \
    "${run_dir}/inputs/recurrent-forward-submission.py" "${run_dir}/inputs/e1.json" \
    "${run_dir}/inputs/parent-stage-b-grid.tsv" "${run_dir}/configs/stage-b-e1-replacement-grid.tsv" \
    >"${run_dir}/provenance/sha256sums.txt"

job_id="$({ sbatch --parsable --dependency="afterany:${parent_job_id}" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},GRID_FILE=${run_dir}/configs/stage-b-e1-replacement-grid.tsv" \
    --output="${run_dir}/logs/slurm-%j.out" --error="${run_dir}/logs/slurm-%j.err" \
    "${run_dir}/repair.sbatch"; })"
printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
printf '%s\n' "${run_dir}" >"${run_root}/latest-direct-fixed-loop-stage-b-e1-replacement-repair.txt"
printf 'RUN_DIR=%s\nJOB_ID=%s\nDEPENDENCY=afterany:%s\n' "${run_dir}" "${job_id}" "${parent_job_id}"
