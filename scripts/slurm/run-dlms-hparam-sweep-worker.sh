#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
shard_path="${2:?shard path is required}"
mapfile -t run_ids < <(sed -e '/^[[:space:]]*$/d' "${shard_path}")
run_id="${run_ids[${slot}]:-}"
if [[ -z "${run_id}" ]]; then
    echo "No run configured for worker slot ${slot}" >&2
    exit 2
fi

config_file="${RUN_DIR}/configs/runs/${run_id}.env"
set -a
# shellcheck disable=SC1090
source "${config_file}"
set +a

python_bin="${VENV_DIR}/bin/python"
result_file="${RUN_DIR}/results/${run_id}.json"
checkpoint_file="${RUN_DIR}/checkpoints/${run_id}/final.pt"
log_file="${RUN_DIR}/logs/runs/${run_id}.log"
status_file="${RUN_DIR}/status/runs/${run_id}.exit-code"
wandb_log_file="${RUN_DIR}/logs/runs/${run_id}.wandb.log"
wandb_status_file="${RUN_DIR}/status/runs/${run_id}.wandb-exit-code"

echo "Starting ${run_id}; task=${TASK:-easy1}; endpoint=${ENDPOINT:-p0}; implementation=${IMPLEMENTATION}; lr=${LEARNING_RATE}; width=${D_MODEL}; depth=${NUM_BLOCKS}; pad_weight=${PAD_LOSS_WEIGHT}; canvas=${CANVAS_LENGTH:-5}; sampling_budget=${SAMPLING_BUDGET}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
set +e
"${python_bin}" -P "${RUN_DIR}/dlms-hparam-sweep.py" \
    --submission-file "${RUN_DIR}/${SUBMISSION}" \
    --manifest "${RUN_DIR}/${MANIFEST}" \
    --data-workdir "${DATA_WORKDIR}" \
    --run-id "${run_id}" \
    --task "${TASK:-easy1}" \
    --endpoint "${ENDPOINT:-p0}" \
    --width "${D_MODEL}" \
    --depth "${NUM_BLOCKS}" \
    --heads "${NUM_HEADS}" \
    --learning-rate "${LEARNING_RATE}" \
    --pad-loss-weight "${PAD_LOSS_WEIGHT}" \
    --seed "${TRAINING_SEED}" \
    --training-seconds "${TRAINING_BUDGET_SECONDS}" \
    --batch-size "${TRAIN_BATCH_SIZE}" \
    --eval-batch-size "${EVAL_BATCH_SIZE}" \
    --sampling-budget "${SAMPLING_BUDGET}" \
    --canvas-length "${CANVAS_LENGTH:-5}" \
    --samplers "${SAMPLERS:-}" \
    --trace-every "${TRACE_EVERY_STEPS}" \
    --output "${result_file}" \
    --checkpoint "${checkpoint_file}" \
    >"${log_file}" 2>&1
run_status=$?
set -e
printf '%s\n' "${run_status}" >"${status_file}"
if [[ "${run_status}" -ne 0 ]]; then
    echo "Failed ${run_id}; exit=${run_status}; log=${log_file}" >&2
    exit 0
fi

set +e
"${python_bin}" -P "${RUN_DIR}/log-dlms-hparam-sweep-to-wandb.py" \
    --run-id "${run_id}" \
    --result "${result_file}" \
    --log "${log_file}" \
    --config "${config_file}" \
    --submission "${RUN_DIR}/${SUBMISSION}" \
    >"${wandb_log_file}" 2>&1
wandb_status=$?
set -e
printf '%s\n' "${wandb_status}" >"${wandb_status_file}"
if [[ "${wandb_status}" -ne 0 ]]; then
    echo "W&B replay failed for ${run_id}; log=${wandb_log_file}" >&2
fi
echo "Completed ${run_id}"
