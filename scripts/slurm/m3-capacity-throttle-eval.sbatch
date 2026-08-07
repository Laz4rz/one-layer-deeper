#!/usr/bin/env bash
#SBATCH --job-name=old-m3-cap-eval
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
: "${TRAINING_DIR:?TRAINING_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

export PATH="${VENV_DIR}/bin:${PATH}"
export PYTHONPATH="${TRAINING_DIR}/inputs${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-one-layer-deeper}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-${RUN_DIR##*/}}"
export WANDB_CONSOLE="${WANDB_CONSOLE:-off}"

export HF_HOME="/fsx/mikolaj/cache/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
export JOB_SCRATCH="/scratch/${USER}/${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${JOB_SCRATCH}/xdg"
export TRITON_CACHE_DIR="${JOB_SCRATCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_SCRATCH}/torchinductor"
export TMPDIR="${JOB_SCRATCH}/tmp"
export WANDB_CACHE_DIR="${JOB_SCRATCH}/wandb-cache"
export WANDB_CONFIG_DIR="${JOB_SCRATCH}/wandb-config"
export WANDB_DIR="${WANDB_DIR:-${RUN_DIR}/wandb}"

mkdir -p \
    "${HF_HOME}" \
    "${HF_HUB_CACHE}" \
    "${XDG_CACHE_HOME}" \
    "${TRITON_CACHE_DIR}" \
    "${TORCHINDUCTOR_CACHE_DIR}" \
    "${TMPDIR}" \
    "${WANDB_CACHE_DIR}" \
    "${WANDB_CONFIG_DIR}" \
    "${WANDB_DIR}"

exec > >(tee -a "${RUN_DIR}/logs/batch.log") 2>&1

work_file="${RUN_DIR}/configs/checkpoint-work.tsv"
: >"${work_file}"
while IFS= read -r run_id; do
    [[ -n "${run_id}" ]] || continue
    checkpoint_dir="${TRAINING_DIR}/checkpoints/${run_id}"
    for checkpoint_path in "${checkpoint_dir}"/*.pt; do
        [[ -f "${checkpoint_path}" ]] || continue
        checkpoint_name="${checkpoint_path##*/}"
        if [[ "${checkpoint_name}" == "seed-17.pt" ]]; then
            checkpoint_id="final"
        else
            checkpoint_id="${checkpoint_name#seed-17-}"
            checkpoint_id="${checkpoint_id%.pt}"
        fi
        printf '%s\t%s\t%s\n' \
            "${run_id}" "${checkpoint_id}" "${checkpoint_path}" \
            >>"${work_file}"
    done
done <"${TRAINING_DIR}/configs/run-list.txt"

work_count="$(wc -l <"${work_file}")"
if [[ "${work_count}" -lt 8 ]]; then
    echo "Expected at least eight checkpoints, found ${work_count}" >&2
    exit 1
fi
echo "Evaluating ${work_count} checkpoints"

worker_pids=()
for slot in $(seq 0 7); do
    srun \
        --exclusive \
        --exact \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task=8 \
        --mem=60G \
        --gpus-per-task=1 \
        "${RUN_DIR}/run-m3-capacity-throttle-eval-worker.sh" "${slot}" &
    worker_pids+=("$!")
done

overall_status=0
for worker_pid in "${worker_pids[@]}"; do
    if ! wait "${worker_pid}"; then
        overall_status=1
    fi
done
printf '%s\n' "${overall_status}" >"${RUN_DIR}/status/batch.exit-code"
exit "${overall_status}"
