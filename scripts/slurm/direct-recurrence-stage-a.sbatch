#!/usr/bin/env bash
#SBATCH --job-name=old-direct-a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=04:00:00

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${REPO_DIR:?REPO_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"
: "${EXPECTED_RUNS:=44}"

export PATH="${VENV_DIR}/bin:${PATH}"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled

export HF_HOME=/fsx/mikolaj/cache/huggingface
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
export JOB_SCRATCH="/scratch/${USER}/${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${JOB_SCRATCH}/xdg"
export TRITON_CACHE_DIR="${JOB_SCRATCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_SCRATCH}/torchinductor"
export TMPDIR="${JOB_SCRATCH}/tmp"

mkdir -p \
    "${HF_HOME}" \
    "${HF_HUB_CACHE}" \
    "${XDG_CACHE_HOME}" \
    "${TRITON_CACHE_DIR}" \
    "${TORCHINDUCTOR_CACHE_DIR}" \
    "${TMPDIR}" \
    "${RUN_DIR}/logs/runs" \
    "${RUN_DIR}/results" \
    "${RUN_DIR}/checkpoints" \
    "${RUN_DIR}/status/runs"

exec > >(tee -a "${RUN_DIR}/logs/slurm-${SLURM_JOB_ID}.batch.log") 2>&1

worker_pids=()
for slot in $(seq 0 7); do
    srun \
        --exclusive \
        --exact \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task=8 \
        --mem=64G \
        --gpus-per-task=1 \
        "${RUN_DIR}/inputs/run-direct-recurrence-stage-a-worker.sh" "${slot}" 8 &
    worker_pids+=("$!")
done

overall_status=0
for worker_pid in "${worker_pids[@]}"; do
    if ! wait "${worker_pid}"; then
        overall_status=1
    fi
done

"${VENV_DIR}/bin/python" -P "${RUN_DIR}/inputs/summarize-direct-recurrence.py" \
    --run-dir "${RUN_DIR}" --expected-runs "${EXPECTED_RUNS}" || overall_status=1
printf '%s\n' "${overall_status}" >"${RUN_DIR}/status/job.exit-code"
exit "${overall_status}"
