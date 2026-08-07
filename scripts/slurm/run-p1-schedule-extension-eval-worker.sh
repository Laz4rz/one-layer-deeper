#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${TRAINING_DIR:?TRAINING_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
shard_path="${2:?shard path is required}"
mapfile -t eval_ids < <(sed -e '/^[[:space:]]*$/d' "${shard_path}")
eval_id="${eval_ids[${slot}]:-}"
if [[ -z "${eval_id}" ]]; then
    echo "No evaluation configured for worker slot ${slot}" >&2
    exit 2
fi

config_file="${RUN_DIR}/configs/runs/${eval_id}.env"
set -a
# shellcheck disable=SC1090
source "${config_file}"
set +a

training_status_file="${TRAINING_DIR}/status/runs/${SOURCE_TRAINING_RUN_ID}.exit-code"
status_file="${RUN_DIR}/status/runs/${eval_id}.exit-code"
if [[ ! -f "${training_status_file}" || "$(<"${training_status_file}")" != "0" ]]; then
    printf '%s\n' 125 >"${status_file}"
    printf '%s\n' "training cell unavailable" \
        >"${RUN_DIR}/status/runs/${eval_id}.skipped"
    echo "Skipping ${eval_id}; training cell unavailable"
    exit 0
fi

python_bin="${VENV_DIR}/bin/python"
checkpoint_path="${TRAINING_DIR}/${CHECKPOINT}"
result_file="${RUN_DIR}/results/${eval_id}.json"
log_file="${RUN_DIR}/logs/runs/${eval_id}.log"
wandb_log_file="${RUN_DIR}/logs/runs/${eval_id}.wandb.log"
wandb_status_file="${RUN_DIR}/status/runs/${eval_id}.wandb-exit-code"

echo "Starting ${eval_id}; task=${TASK_ID}; schedule=${LR_SCHEDULE}; extension=${EXTENSION_TIMEPOINT_SECONDS}s; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
cd "${DATA_WORKDIR}"
set +e
"${python_bin}" -P "${RUN_DIR}/proper-eval-checkpoint.py" \
    --manifest "${TRAINING_DIR}/${MANIFEST}" \
    --submission-file "${TRAINING_DIR}/${SUBMISSION}" \
    --checkpoint "${checkpoint_path}" \
    --run-config "${config_file}" \
    --run-id "${eval_id}" \
    --seed "${TRAINING_SEED}" \
    --sampling-draws 8 \
    --sampling-seed 1117403 \
    --draws 8 \
    --corruption-seed 917403 \
    --output "${result_file}" \
    >"${log_file}" 2>&1
eval_status=$?
set -e
printf '%s\n' "${eval_status}" >"${status_file}"
if [[ "${eval_status}" -ne 0 ]]; then
    echo "Retained failed evaluation ${eval_id}; exit=${eval_status}; log=${log_file}" >&2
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
    echo "Offline W&B logging failed for ${eval_id}; log=${wandb_log_file}" >&2
fi
echo "Completed ${eval_id}"
