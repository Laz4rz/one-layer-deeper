#!/usr/bin/env bash
#SBATCH --job-name=old-vanilla
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=01:00:00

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
    "${DATA_WORKDIR}" \
    "${RUN_DIR}/benchmark/manifests" \
    "${RUN_DIR}/configs" \
    "${RUN_DIR}/inputs" \
    "${RUN_DIR}/logs" \
    "${RUN_DIR}/results" \
    "${RUN_DIR}/status" \
    "${RUN_DIR}/submissions/baseline_adamw" \
    "${WANDB_DIR}" \
    "${WANDB_CACHE_DIR}" \
    "${WANDB_CONFIG_DIR}" \
    "${XDG_CACHE_HOME}" \
    "${TRITON_CACHE_DIR}" \
    "${TORCHINDUCTOR_CACHE_DIR}" \
    "${TMPDIR}"

install -m 0755 \
    "${REPO_DIR}/scripts/slurm/baseline-node.sbatch" \
    "${RUN_DIR}/baseline-node.sbatch"
install -m 0755 \
    "${REPO_DIR}/scripts/slurm/run-baseline-worker.sh" \
    "${RUN_DIR}/run-baseline-worker.sh"
install -m 0755 \
    "${REPO_DIR}/scripts/slurm/log-result-to-wandb.py" \
    "${RUN_DIR}/log-result-to-wandb.py"
install -m 0644 \
    "${REPO_DIR}/scripts/slurm/configs/"*.env \
    "${REPO_DIR}/scripts/slurm/configs/vanilla-all.txt" \
    "${RUN_DIR}/configs/"
install -m 0644 \
    "${REPO_DIR}/benchmark/manifests/h100_easy_"*.json \
    "${REPO_DIR}/benchmark/manifests/h100_medium_"*.json \
    "${RUN_DIR}/benchmark/manifests/"
install -m 0644 \
    "${REPO_DIR}/submissions/baseline_adamw/submission.py" \
    "${RUN_DIR}/submissions/baseline_adamw/submission.py"
install -m 0644 \
    "${REPO_DIR}/docs/experiments/experiment_journal.md" \
    "${RUN_DIR}/inputs/experiment_journal.md"
printf '%s\n' "${SLURM_JOB_ID}" >"${RUN_DIR}/slurm-job-id.txt"

exec > >(tee -a "${RUN_DIR}/logs/batch.log") 2>&1

DATASET_MARKER="${DATA_WORKDIR}/data/generated/.one-layer-public-v1.complete"
if [[ ! -f "${DATASET_MARKER}" ]]; then
    echo "Generating the public Easy and Medium datasets in ${DATA_WORKDIR}"
    cd "${DATA_WORKDIR}"
    bash "${REPO_DIR}/scripts/generate_datasets.sh" \
        >"${RUN_DIR}/logs/dataset-generation.log" 2>&1
    mkdir -p "$(dirname "${DATASET_MARKER}")"
    touch "${DATASET_MARKER}"
fi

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
        "${RUN_DIR}/run-baseline-worker.sh" \
        "${slot}" \
        "${RUN_DIR}/configs/vanilla-all.txt" &
    worker_pids+=("$!")
done

overall_status=0
for worker_pid in "${worker_pids[@]}"; do
    if ! wait "${worker_pid}"; then
        overall_status=1
    fi
done

echo "Vanilla baseline workers finished with status ${overall_status}"
exit "${overall_status}"
