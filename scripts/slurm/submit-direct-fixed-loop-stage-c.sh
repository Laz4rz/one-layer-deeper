#!/usr/bin/env bash

set -euo pipefail

stage_a_dir="${1:?usage: submit-direct-fixed-loop-stage-c.sh STAGE_A_RUN_DIR STAGE_B_RUN_DIR}"
stage_b_dir="${2:?usage: submit-direct-fixed-loop-stage-c.sh STAGE_A_RUN_DIR STAGE_B_RUN_DIR}"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
canonical_dir="${CANONICAL_DIR:-/admin/home/mikolaj/scripts/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
timestamp="$(date -u +%Y%m%d-%H%M%S)"
run_dir="${run_root}/direct-fixed-loop-stage-c-all-tasks-${timestamp}"
shard_count=4
stage_b_screen="${STAGE_B_SCREEN:-${stage_b_dir}/stage-b-checkpoint-screen.tsv}"
if [[ -f "${stage_b_dir}/stage-b-checkpoint-screen-combined.tsv" && -z "${STAGE_B_SCREEN:-}" ]]; then
    stage_b_screen="${stage_b_dir}/stage-b-checkpoint-screen-combined.tsv"
fi

mkdir -p \
    "${run_dir}/inputs" \
    "${run_dir}/configs" \
    "${run_dir}/logs/runs" \
    "${run_dir}/results" \
    "${run_dir}/checkpoints" \
    "${run_dir}/status/runs" \
    "${run_dir}/provenance"

cp "${canonical_dir}/direct-fixed-loop-stage-c.sbatch" "${run_dir}/direct-fixed-loop-stage-c.sbatch"
cp "${canonical_dir}/run-direct-fixed-loop-stage-c-worker.sh" "${run_dir}/inputs/run-direct-fixed-loop-stage-c-worker.sh"
cp "${canonical_dir}/direct-fixed-loop-time-sweep.py" "${run_dir}/inputs/direct-fixed-loop-time-sweep.py"
cp "${canonical_dir}/select-direct-fixed-loop-stage-c.py" "${run_dir}/inputs/select-direct-fixed-loop-stage-c.py"
cp "${canonical_dir}/prepare-direct-fixed-loop-stage-c.py" "${run_dir}/inputs/prepare-direct-fixed-loop-stage-c.py"
cp "${canonical_dir}/summarize-direct-fixed-loop-stage-a.py" "${run_dir}/inputs/summarize-direct-fixed-loop-stage.py"
cp "${canonical_dir}/audit-direct-fixed-loop-stage.py" "${run_dir}/inputs/audit-direct-fixed-loop-stage.py"
cp "${repo_dir}/submissions/recurrent_forward/submission.py" "${run_dir}/inputs/recurrent-forward-submission.py"
cp "${stage_a_dir}/stage-a-checkpoint-screen.tsv" "${run_dir}/inputs/stage-a-checkpoint-screen.tsv"
cp "${stage_b_screen}" "${run_dir}/inputs/stage-b-checkpoint-screen.tsv"
for task in e1 e2 e3 e4 e5; do
    cp "${repo_dir}/benchmark/manifests/h100_easy_${task}.json" "${run_dir}/inputs/${task}.json"
done
for task in m1 m2 m3 m4 m5; do
    cp "${repo_dir}/benchmark/manifests/h100_medium_${task}.json" "${run_dir}/inputs/${task}.json"
done
chmod +x "${run_dir}/inputs/run-direct-fixed-loop-stage-c-worker.sh"

"${venv_dir}/bin/python" -P "${run_dir}/inputs/select-direct-fixed-loop-stage-c.py" \
    --screen "${run_dir}/inputs/stage-a-checkpoint-screen.tsv" \
    --screen "${run_dir}/inputs/stage-b-checkpoint-screen.tsv" \
    --output "${run_dir}/configs/stage-c-finalists.tsv" \
    --decision "${run_dir}/configs/stage-c-selection.json"
"${venv_dir}/bin/python" -P "${run_dir}/inputs/prepare-direct-fixed-loop-stage-c.py" \
    --finalists "${run_dir}/configs/stage-c-finalists.tsv" \
    --grid "${run_dir}/configs/stage-c-grid.tsv"

git -C "${repo_dir}" rev-parse HEAD >"${run_dir}/provenance/git-head.txt"
git -C "${repo_dir}" status --short >"${run_dir}/provenance/git-status.txt"
sha256sum \
    "${run_dir}/direct-fixed-loop-stage-c.sbatch" \
    "${run_dir}/inputs/run-direct-fixed-loop-stage-c-worker.sh" \
    "${run_dir}/inputs/direct-fixed-loop-time-sweep.py" \
    "${run_dir}/inputs/select-direct-fixed-loop-stage-c.py" \
    "${run_dir}/inputs/prepare-direct-fixed-loop-stage-c.py" \
    "${run_dir}/inputs/summarize-direct-fixed-loop-stage.py" \
    "${run_dir}/inputs/audit-direct-fixed-loop-stage.py" \
    "${run_dir}/inputs/recurrent-forward-submission.py" \
    "${run_dir}/inputs/stage-a-checkpoint-screen.tsv" \
    "${run_dir}/inputs/stage-b-checkpoint-screen.tsv" \
    "${run_dir}/configs/stage-c-finalists.tsv" \
    "${run_dir}/configs/stage-c-selection.json" \
    "${run_dir}/configs/stage-c-grid.tsv" \
    "${run_dir}/inputs/"{e1,e2,e3,e4,e5,m1,m2,m3,m4,m5}".json" \
    >"${run_dir}/provenance/sha256sums.txt"

job_id="$({ sbatch \
    --parsable \
    --array="0-$((shard_count - 1))%4" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},GRID_FILE=${run_dir}/configs/stage-c-grid.tsv,SHARD_COUNT=${shard_count}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    "${run_dir}/direct-fixed-loop-stage-c.sbatch"; })"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
printf '%s\n' "${run_dir}" >"${run_root}/latest-direct-fixed-loop-stage-c-all-tasks.txt"
printf 'RUN_DIR=%s\nJOB_ID=%s\n' "${run_dir}" "${job_id}"
