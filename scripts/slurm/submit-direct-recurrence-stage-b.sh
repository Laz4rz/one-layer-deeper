#!/usr/bin/env bash

set -euo pipefail

repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
canonical_dir="${CANONICAL_DIR:-/admin/home/mikolaj/scripts/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
direct_stage_a="${DIRECT_STAGE_A:-/fsx/mikolaj/runs/one-layer-deeper/direct-recurrence-stage-a-e1-20260806-235040}"
comparator_stage_a="${COMPARATOR_STAGE_A:-/fsx/mikolaj/runs/one-layer-deeper/direct-recurrence-stage-a-comparators-e1-20260806-235607}"
timestamp="$(date -u +%Y%m%d-%H%M%S)"
run_dir="${run_root}/direct-recurrence-stage-b-e1-${timestamp}"
grid="${run_dir}/configs/direct-recurrence-stage-b-e1.tsv"

mkdir -p \
    "${run_dir}/inputs" \
    "${run_dir}/configs" \
    "${run_dir}/logs/runs" \
    "${run_dir}/results" \
    "${run_dir}/checkpoints" \
    "${run_dir}/status/runs"

cp "${canonical_dir}/direct-recurrence-stage-a.sbatch" "${run_dir}/direct-recurrence-stage-b.sbatch"
cp "${canonical_dir}/direct-recurrence-comparison.py" "${run_dir}/inputs/direct-recurrence-comparison.py"
cp "${canonical_dir}/lddm-arch-comparison.py" "${run_dir}/inputs/lddm-arch-comparison.py"
cp "${canonical_dir}/run-direct-recurrence-stage-a-worker.sh" "${run_dir}/inputs/run-direct-recurrence-stage-a-worker.sh"
cp "${canonical_dir}/summarize-direct-recurrence.py" "${run_dir}/inputs/summarize-direct-recurrence.py"
cp "${canonical_dir}/prepare-direct-recurrence-stage-b.py" "${run_dir}/inputs/prepare-direct-recurrence-stage-b.py"
cp "${repo_dir}/submissions/recurrent_forward/submission.py" "${run_dir}/inputs/recurrent-forward-submission.py"
cp "${repo_dir}/submissions/dlms/submission.py" "${run_dir}/inputs/dlms-submission.py"
cp "${repo_dir}/submissions/loopholing_dlms/submission.py" "${run_dir}/inputs/loopholing-dlms-submission.py"
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" "${run_dir}/inputs/h100_easy_e1.json"
chmod +x "${run_dir}/inputs/run-direct-recurrence-stage-a-worker.sh"

"${venv_dir}/bin/python" -P "${run_dir}/inputs/prepare-direct-recurrence-stage-b.py" \
    --output "${grid}" \
    --selection-output "${run_dir}/configs/stage-b-selection.json" \
    --direct-stage-a "${direct_stage_a}" \
    --comparator-stage-a "${comparator_stage_a}"

job_id="$({ sbatch \
    --parsable \
    --job-name=old-direct-b \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},EXPECTED_RUNS=141,GRID_FILE=${grid}" \
    --output="${run_dir}/logs/slurm-%j.out" \
    --error="${run_dir}/logs/slurm-%j.err" \
    "${run_dir}/direct-recurrence-stage-b.sbatch"; })"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
printf '%s\n' "${run_dir}" >"${run_root}/latest-direct-recurrence-stage-b-e1.txt"
printf 'RUN_DIR=%s\nJOB_ID=%s\n' "${run_dir}" "${job_id}"
