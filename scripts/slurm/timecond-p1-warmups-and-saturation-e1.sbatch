#!/usr/bin/env bash
#SBATCH --job-name=old-p1-tc-warmups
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

PYTHON_BIN="${VENV_DIR}/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Missing prepared Python environment: ${PYTHON_BIN}" >&2
    exit 1
fi

set -a
# shellcheck disable=SC1091
source "${RUN_DIR}/configs/timecond-p1-warmups-and-saturation-e1.env"
set +a

export PATH="${VENV_DIR}/bin:${PATH}"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_PROJECT="${WANDB_PROJECT:-one-layer-deeper}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-${RUN_DIR##*/}}"
export WANDB_CONSOLE="${WANDB_CONSOLE:-off}"

export JOB_SCRATCH="/scratch/${USER}/${SLURM_JOB_ID}"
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

printf '%s\n' "${SLURM_JOB_ID}" >"${RUN_DIR}/slurm-job-id.txt"
exec > >(tee -a "${RUN_DIR}/logs/batch.log") 2>&1

DATASET_MARKER="${DATA_WORKDIR}/data/generated/.one-layer-public-v1.complete"
if [[ ! -f "${DATASET_MARKER}" ]]; then
    echo "Missing prepared public datasets: ${DATASET_MARKER}" >&2
    exit 1
fi

training_pids=()
for slot in 0 1; do
    srun \
        --exclusive \
        --exact \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task=8 \
        --mem=64G \
        --gpus-per-task=1 \
        "${RUN_DIR}/run-baseline-worker.sh" \
        "${slot}" \
        "${RUN_DIR}/${TRAIN_CONFIG_LIST}" &
    training_pids+=("$!")
done

training_status=0
for worker_pid in "${training_pids[@]}"; do
    if ! wait "${worker_pid}"; then
        training_status=1
    fi
done
if [[ "${training_status}" -ne 0 ]]; then
    echo "Time-conditioned p1 training failed; skipping saturation sweeps" >&2
    exit "${training_status}"
fi

read -r -a uniform_steps <<<"${UNIFORM_STEPS}"
cd "${DATA_WORKDIR}"

sweep_pids=()
srun \
    --exclusive \
    --exact \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=8 \
    --mem=64G \
    --gpus-per-task=1 \
    "${PYTHON_BIN}" "${RUN_DIR}/checkpoint-step-sweep.py" \
    --manifest "${RUN_DIR}/${MANIFEST}" \
    --submission-file "${RUN_DIR}/${WARMUP30_SUBMISSION}" \
    --checkpoint "${RUN_DIR}/checkpoints/${WARMUP30_RUN_ID}/seed-${SEED}.pt" \
    --sampler uniform_p1 \
    --run-label timecond-p1-warmup30-saturation \
    --steps "${uniform_steps[@]}" \
    --seed "${SEED}" \
    --budget-seconds "${EVALUATION_BUDGET_SECONDS}" \
    --output "${RUN_DIR}/results/timecond-p1-warmup30-saturation.json" \
    >"${RUN_DIR}/logs/timecond-p1-warmup30-saturation.log" 2>&1 &
sweep_pids+=("$!")

srun \
    --exclusive \
    --exact \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=8 \
    --mem=64G \
    --gpus-per-task=1 \
    "${PYTHON_BIN}" "${RUN_DIR}/checkpoint-step-sweep.py" \
    --manifest "${RUN_DIR}/${MANIFEST}" \
    --submission-file "${RUN_DIR}/${WARMUP1000_SUBMISSION}" \
    --checkpoint "${RUN_DIR}/checkpoints/${WARMUP1000_RUN_ID}/seed-${SEED}.pt" \
    --sampler uniform_p1 \
    --run-label timecond-p1-warmup1000-saturation \
    --steps "${uniform_steps[@]}" \
    --seed "${SEED}" \
    --budget-seconds "${EVALUATION_BUDGET_SECONDS}" \
    --output "${RUN_DIR}/results/timecond-p1-warmup1000-saturation.json" \
    >"${RUN_DIR}/logs/timecond-p1-warmup1000-saturation.log" 2>&1 &
sweep_pids+=("$!")

sweep_status=0
for sweep_pid in "${sweep_pids[@]}"; do
    if ! wait "${sweep_pid}"; then
        sweep_status=1
    fi
done
printf '%s\n' "${sweep_status}" >"${RUN_DIR}/status/saturation.exit-code"

echo "Time-conditioned p1 warm-up comparison and saturation finished"
exit "${sweep_status}"
