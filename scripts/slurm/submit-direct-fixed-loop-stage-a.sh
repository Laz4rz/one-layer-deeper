#!/usr/bin/env bash

set -euo pipefail

repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
canonical_dir="${CANONICAL_DIR:-/admin/home/mikolaj/scripts/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
timestamp="$(date -u +%Y%m%d-%H%M%S)"
run_dir="${run_root}/direct-fixed-loop-stage-a-all-tasks-${timestamp}"

mkdir -p \
    "${run_dir}/inputs" \
    "${run_dir}/configs" \
    "${run_dir}/logs/runs" \
    "${run_dir}/results" \
    "${run_dir}/checkpoints" \
    "${run_dir}/status/runs" \
    "${run_dir}/provenance"

cp "${canonical_dir}/direct-fixed-loop-stage-a.sbatch" "${run_dir}/direct-fixed-loop-stage-a.sbatch"
cp "${canonical_dir}/run-direct-fixed-loop-stage-a-worker.sh" "${run_dir}/inputs/run-direct-fixed-loop-stage-a-worker.sh"
cp "${canonical_dir}/direct-fixed-loop-time-sweep.py" "${run_dir}/inputs/direct-fixed-loop-time-sweep.py"
cp "${canonical_dir}/prepare-direct-fixed-loop-stage-a.py" "${run_dir}/inputs/prepare-direct-fixed-loop-stage-a.py"
cp "${canonical_dir}/summarize-direct-fixed-loop-stage-a.py" "${run_dir}/inputs/summarize-direct-fixed-loop-stage-a.py"
cp "${canonical_dir}/select-direct-fixed-loop-stage-b.py" "${run_dir}/inputs/select-direct-fixed-loop-stage-b.py"
cp "${repo_dir}/submissions/recurrent_forward/submission.py" "${run_dir}/inputs/recurrent-forward-submission.py"
for task in e1 e2 e3 e4 e5; do
    cp "${repo_dir}/benchmark/manifests/h100_easy_${task}.json" "${run_dir}/inputs/${task}.json"
done
for task in m1 m2 m3 m4 m5; do
    cp "${repo_dir}/benchmark/manifests/h100_medium_${task}.json" "${run_dir}/inputs/${task}.json"
done
chmod +x "${run_dir}/inputs/run-direct-fixed-loop-stage-a-worker.sh"

"${venv_dir}/bin/python" -P "${run_dir}/inputs/prepare-direct-fixed-loop-stage-a.py" \
    --grid "${run_dir}/configs/stage-a-grid.tsv" \
    --tasks "${run_dir}/configs/stage-a-tasks.tsv"

git -C "${repo_dir}" rev-parse HEAD >"${run_dir}/provenance/git-head.txt"
git -C "${repo_dir}" status --short >"${run_dir}/provenance/git-status.txt"
sha256sum \
    "${run_dir}/direct-fixed-loop-stage-a.sbatch" \
    "${run_dir}/inputs/run-direct-fixed-loop-stage-a-worker.sh" \
    "${run_dir}/inputs/direct-fixed-loop-time-sweep.py" \
    "${run_dir}/inputs/prepare-direct-fixed-loop-stage-a.py" \
    "${run_dir}/inputs/summarize-direct-fixed-loop-stage-a.py" \
    "${run_dir}/inputs/select-direct-fixed-loop-stage-b.py" \
    "${run_dir}/inputs/recurrent-forward-submission.py" \
    "${run_dir}/configs/stage-a-grid.tsv" \
    "${run_dir}/configs/stage-a-tasks.tsv" \
    "${run_dir}/inputs/"{e1,e2,e3,e4,e5,m1,m2,m3,m4,m5}".json" \
    >"${run_dir}/provenance/sha256sums.txt"

job_id="$({ sbatch \
    --parsable \
    --array=0-9%4 \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},TASKS_FILE=${run_dir}/configs/stage-a-tasks.tsv,GRID_FILE=${run_dir}/configs/stage-a-grid.tsv" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    "${run_dir}/direct-fixed-loop-stage-a.sbatch"; })"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
printf '%s\n' "${run_dir}" >"${run_root}/latest-direct-fixed-loop-stage-a-all-tasks.txt"
printf 'RUN_DIR=%s\nJOB_ID=%s\n' "${run_dir}" "${job_id}"
