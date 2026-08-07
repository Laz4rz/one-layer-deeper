#!/usr/bin/env bash
#SBATCH --job-name=old-p0-pred-audit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:06:00

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${REPO_DIR:?REPO_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Missing prepared Python environment: ${VENV_DIR}/bin/python" >&2
    exit 1
fi

export PATH="${VENV_DIR}/bin:${PATH}"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export JOB_SCRATCH="/scratch/${USER}/${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${JOB_SCRATCH}/xdg"
export TRITON_CACHE_DIR="${JOB_SCRATCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_SCRATCH}/torchinductor"
export TMPDIR="${JOB_SCRATCH}/tmp"

mkdir -p \
    "${XDG_CACHE_HOME}" \
    "${TRITON_CACHE_DIR}" \
    "${TORCHINDUCTOR_CACHE_DIR}" \
    "${TMPDIR}"

exec > >(tee -a "${RUN_DIR}/logs/batch.log") 2>&1

dataset_marker="${DATA_WORKDIR}/data/generated/.one-layer-public-v1.complete"
if [[ ! -f "${dataset_marker}" ]]; then
    echo "Missing prepared public datasets: ${dataset_marker}" >&2
    exit 1
fi

worker_pids=()
for slot in $(seq 0 3); do
    srun \
        --exclusive \
        --exact \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task=16 \
        --mem=64G \
        --gpus-per-task=1 \
        "${RUN_DIR}/run-checkpoint-prediction-audit-worker.sh" "${slot}" &
    worker_pids+=("$!")
done

overall_status=0
for worker_pid in "${worker_pids[@]}"; do
    if ! wait "${worker_pid}"; then
        overall_status=1
    fi
done

printf '%s\n' "${overall_status}" >"${RUN_DIR}/status/job.exit-code"
exit "${overall_status}"
