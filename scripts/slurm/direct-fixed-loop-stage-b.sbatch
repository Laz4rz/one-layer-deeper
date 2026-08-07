#!/usr/bin/env bash
#SBATCH --job-name=direct-loop-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=02:00:00

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${REPO_DIR:?REPO_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"
: "${TASKS_FILE:?TASKS_FILE is required}"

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

mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${XDG_CACHE_HOME}" \
    "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TMPDIR}" \
    "${RUN_DIR}/logs/runs" "${RUN_DIR}/results" "${RUN_DIR}/checkpoints" \
    "${RUN_DIR}/status/runs"

task_id="$(awk -F $'\t' -v array_index="${SLURM_ARRAY_TASK_ID}" 'NR == array_index + 2 {print $1}' "${TASKS_FILE}")"
if [[ -z "${task_id}" ]]; then
    echo "No task for array index ${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
fi
exec > >(tee -a "${RUN_DIR}/logs/slurm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.batch.log") 2>&1

worker_pids=()
for slot in $(seq 0 7); do
    srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G \
        --gpus-per-task=1 "${RUN_DIR}/inputs/run-direct-fixed-loop-stage-b-worker.sh" \
        "${task_id}" "${slot}" 8 &
    worker_pids+=("$!")
done

overall_status=0
for worker_pid in "${worker_pids[@]}"; do
    if ! wait "${worker_pid}"; then
        overall_status=1
    fi
done
printf '%s\n' "${overall_status}" >"${RUN_DIR}/status/task-${task_id}.exit-code"
exit "${overall_status}"
