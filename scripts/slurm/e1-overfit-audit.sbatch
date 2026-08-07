#!/usr/bin/env bash
#SBATCH --job-name=old-e1-overfit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:30:00

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

export PATH="${VENV_DIR}/bin:${PATH}"
export PYTHONPATH="${RUN_DIR}/inputs${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export JOB_SCRATCH="/scratch/${USER}/${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${JOB_SCRATCH}/xdg"
export TMPDIR="${JOB_SCRATCH}/tmp"
mkdir -p "${XDG_CACHE_HOME}" "${TMPDIR}" "${RUN_DIR}/logs" "${RUN_DIR}/results" "${RUN_DIR}/checkpoints"

exec > >(tee -a "${RUN_DIR}/logs/batch.log") 2>&1

variants=(
    "p0-control|p0.py|256|4|4|3e-4|30"
    "p1-control|p1.py|256|4|4|3e-4|30"
    "p0-notebook|p0.py|512|12|8|1e-6|0"
    "p1-notebook|p1.py|512|12|8|1e-6|0"
)

pids=()
for variant in "${variants[@]}"; do
    IFS='|' read -r run_id submission width depth heads learning_rate warmup_steps <<<"${variant}"
    srun \
        --exclusive \
        --exact \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task=12 \
        --mem=96G \
        --gpus-per-task=1 \
        "${VENV_DIR}/bin/python" -P "${RUN_DIR}/inputs/e1-overfit-audit.py" \
        --manifest "${RUN_DIR}/inputs/h100_easy_e1.json" \
        --data-root "${DATA_WORKDIR}/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123" \
        --submission-file "${RUN_DIR}/inputs/${submission}" \
        --run-id "${run_id}" \
        --output "${RUN_DIR}/results/${run_id}.json" \
        --checkpoint "${RUN_DIR}/checkpoints/${run_id}.pt" \
        --width "${width}" \
        --depth "${depth}" \
        --heads "${heads}" \
        --learning-rate "${learning_rate}" \
        --warmup-steps "${warmup_steps}" \
        --steps 3000 \
        --scheduler-total-steps 10000 \
        --subset-size 32 \
        --canvas-length 5 \
        --eval-draws 4 \
        >"${RUN_DIR}/logs/${run_id}.log" 2>&1 &
    pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        status=1
    fi
done
exit "${status}"
