#!/usr/bin/env bash
#SBATCH --job-name=old-e1-time-scale
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:20:00

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${REPO_DIR:?REPO_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"
: "${SLURM_ARRAY_JOB_ID:?SLURM_ARRAY_JOB_ID is required}"
: "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Missing prepared Python environment: ${VENV_DIR}/bin/python" >&2
    exit 1
fi

export PATH="${VENV_DIR}/bin:${PATH}"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-one-layer-deeper}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-${RUN_DIR##*/}}"
export WANDB_CONSOLE="${WANDB_CONSOLE:-off}"

export JOB_SCRATCH="/scratch/${USER}/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export XDG_CACHE_HOME="${JOB_SCRATCH}/xdg"
export TRITON_CACHE_DIR="${JOB_SCRATCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_SCRATCH}/torchinductor"
export TMPDIR="${JOB_SCRATCH}/tmp"
export WANDB_CACHE_DIR="${JOB_SCRATCH}/wandb-cache"
export WANDB_CONFIG_DIR="${JOB_SCRATCH}/wandb-config"
export WANDB_DIR="${WANDB_DIR:-${RUN_DIR}/wandb}"

mkdir -p \
    "${XDG_CACHE_HOME}" \
    "${TRITON_CACHE_DIR}" \
    "${TORCHINDUCTOR_CACHE_DIR}" \
    "${TMPDIR}" \
    "${WANDB_CACHE_DIR}" \
    "${WANDB_CONFIG_DIR}" \
    "${WANDB_DIR}"

exec > >(tee -a "${RUN_DIR}/logs/array-${SLURM_ARRAY_TASK_ID}.batch.log") 2>&1

dataset_marker="${DATA_WORKDIR}/data/generated/.one-layer-public-v1.complete"
if [[ ! -f "${dataset_marker}" ]]; then
    echo "Missing prepared public datasets: ${dataset_marker}" >&2
    exit 1
fi

printf -v shard_name 'array-%02d.txt' "${SLURM_ARRAY_TASK_ID}"
shard_path="${RUN_DIR}/configs/shards/${shard_name}"
if [[ ! -f "${shard_path}" ]]; then
    echo "Missing array shard: ${shard_path}" >&2
    exit 1
fi
mapfile -t run_ids < <(sed -e '/^[[:space:]]*$/d' "${shard_path}")
if [[ "${#run_ids[@]}" -gt 8 ]]; then
    echo "Shard exceeds eight GPU workers: ${#run_ids[@]}" >&2
    exit 1
fi

worker_pids=()
for slot in "${!run_ids[@]}"; do
    srun \
        --exclusive \
        --exact \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task=8 \
        --mem=64G \
        --gpus-per-task=1 \
        "${RUN_DIR}/run-e1-replicated-screen-worker.sh" "${slot}" "${shard_path}" &
    worker_pids+=("$!")
done

overall_status=0
for worker_pid in "${worker_pids[@]}"; do
    if ! wait "${worker_pid}"; then
        overall_status=1
    fi
done
printf '%s\n' "${overall_status}" \
    >"${RUN_DIR}/status/array-${SLURM_ARRAY_TASK_ID}.exit-code"
exit "${overall_status}"
