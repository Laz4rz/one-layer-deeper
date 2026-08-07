#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${TRAINING_DIR:?TRAINING_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
shard_path="${2:?shard path is required}"
mapfile -t run_ids < <(sed -e '/^[[:space:]]*$/d' "${shard_path}")
run_id="${run_ids[${slot}]:-}"
if [[ -z "${run_id}" ]]; then
    echo "No evaluation configured for worker slot ${slot}" >&2
    exit 2
fi

training_status_file="${TRAINING_DIR}/status/runs/${run_id}.exit-code"
status_file="${RUN_DIR}/status/runs/${run_id}.exit-code"
if [[ ! -f "${training_status_file}" || "$(<"${training_status_file}")" != "0" ]]; then
    printf '%s\n' 125 >"${status_file}"
    printf '%s\n' "training cell unavailable" \
        >"${RUN_DIR}/status/runs/${run_id}.skipped"
    echo "Skipping evaluation for unavailable training cell ${run_id}"
    exit 0
fi

config_file="${TRAINING_DIR}/configs/runs/${run_id}.env"
set -a
# shellcheck disable=SC1090
source "${config_file}"
set +a

if [[ "${DIFFUSION_ENDPOINT}" == "uniform-p1" ]]; then
    sampling_draws=8
else
    sampling_draws=1
fi

python_bin="${VENV_DIR}/bin/python"
checkpoint_path="${TRAINING_DIR}/checkpoints/${run_id}/seed-${TRAINING_SEED}.pt"
result_file="${RUN_DIR}/results/${run_id}.json"
log_file="${RUN_DIR}/logs/runs/${run_id}.log"
wandb_log_file="${RUN_DIR}/logs/runs/${run_id}.wandb.log"
wandb_status_file="${RUN_DIR}/status/runs/${run_id}.wandb-exit-code"

echo "Starting scaling eval ${run_id}; sampling_draws=${sampling_draws}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
cd "${DATA_WORKDIR}"
set +e
"${python_bin}" -P "${RUN_DIR}/proper-eval-checkpoint.py" \
    --manifest "${TRAINING_DIR}/${MANIFEST}" \
    --submission-file "${TRAINING_DIR}/${SUBMISSION}" \
    --checkpoint "${checkpoint_path}" \
    --run-config "${config_file}" \
    --run-id "${run_id}" \
    --seed "${TRAINING_SEED}" \
    --sampling-draws "${sampling_draws}" \
    --sampling-seed 1117403 \
    --draws 8 \
    --corruption-seed 917403 \
    --output "${result_file}" \
    >"${log_file}" 2>&1
eval_status=$?
set -e
printf '%s\n' "${eval_status}" >"${status_file}"
if [[ "${eval_status}" -ne 0 ]]; then
    echo "Retained failed evaluation ${run_id}; exit=${eval_status}; log=${log_file}" >&2
    exit 0
fi

set +e
"${python_bin}" "${RUN_DIR}/log-proper-eval-to-wandb.py" \
    --result "${result_file}" \
    --log "${log_file}" \
    >"${wandb_log_file}" 2>&1
wandb_status=$?
set -e
printf '%s\n' "${wandb_status}" >"${wandb_status_file}"
if [[ "${wandb_status}" -ne 0 ]]; then
    echo "Offline W&B logging failed for ${run_id}; log=${wandb_log_file}" >&2
fi
echo "Completed scaling eval ${run_id}"
