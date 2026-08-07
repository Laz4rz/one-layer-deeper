#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${TRAINING_DIR:?TRAINING_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
run_id="$(sed -n "$((slot + 1))p" "${TRAINING_DIR}/configs/run-list.txt")"
if [[ -z "${run_id}" ]]; then
    echo "No evaluation configured for worker slot ${slot}" >&2
    exit 2
fi

config_file="${TRAINING_DIR}/configs/runs/${run_id}.env"
set -a
# shellcheck disable=SC1090
source "${config_file}"
set +a

python_bin="${VENV_DIR}/bin/python"
checkpoint_path="${TRAINING_DIR}/checkpoints/${run_id}/seed-17.pt"
result_file="${RUN_DIR}/results/${run_id}-final.json"
log_file="${RUN_DIR}/logs/runs/${run_id}-final.log"
status_file="${RUN_DIR}/status/runs/${run_id}-final.exit-code"
wandb_log_file="${RUN_DIR}/logs/runs/${run_id}-final.wandb.log"
wandb_status_file="${RUN_DIR}/status/runs/${run_id}-final.wandb-exit-code"

echo "Starting packed strict eval ${run_id}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
cd "${DATA_WORKDIR}"
set +e
"${python_bin}" -P "${RUN_DIR}/proper-eval-checkpoint.py" \
    --manifest "${TRAINING_DIR}/${MANIFEST}" \
    --submission-file "${TRAINING_DIR}/${SUBMISSION}" \
    --checkpoint "${checkpoint_path}" \
    --run-config "${config_file}" \
    --run-id "${run_id}-final" \
    --seed "${TRAINING_SEED}" \
    --draws 8 \
    --corruption-seed 917403 \
    --output "${result_file}" \
    >"${log_file}" 2>&1
eval_status=$?
set -e
printf '%s\n' "${eval_status}" >"${status_file}"
if [[ "${eval_status}" -ne 0 ]]; then
    echo "Packed strict eval failed for ${run_id}; log=${log_file}" >&2
    exit "${eval_status}"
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
echo "Completed packed strict eval ${run_id}"
