#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${REPO_DIR:?REPO_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
shard_path="${2:?shard path is required}"
python_bin="${VENV_DIR}/bin/python"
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

result_file="${RUN_DIR}/results/${run_id}.json"
log_file="${RUN_DIR}/logs/runs/${run_id}.log"
status_file="${RUN_DIR}/status/runs/${run_id}.exit-code"
wandb_log_file="${RUN_DIR}/logs/runs/${run_id}.wandb.log"
wandb_status_file="${RUN_DIR}/status/runs/${run_id}.wandb-exit-code"

echo "Starting paired p1 eval ${run_id}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
cd "${DATA_WORKDIR}"
set +e
"${python_bin}" -P "${RUN_DIR}/p1-paired-eval-checkpoint.py" \
    --manifest "${RUN_DIR}/inputs/h100_easy_e1.json" \
    --submission-file "${RUN_DIR}/${SUBMISSION}" \
    --checkpoint "${SOURCE_CHECKPOINT}" \
    --original-result "${RUN_DIR}/${ORIGINAL_RESULT}" \
    --run-config "${config_file}" \
    --run-id "${run_id}" \
    --seed 74 \
    --sampling-draws "${SAMPLING_DRAWS}" \
    --sampling-seed "${SAMPLING_SEED}" \
    --corruption-draws "${CORRUPTION_DRAWS}" \
    --corruption-seed "${CORRUPTION_SEED}" \
    --output "${result_file}" \
    >"${log_file}" 2>&1
eval_status=$?
set -e
printf '%s\n' "${eval_status}" >"${status_file}"
if [[ "${eval_status}" -ne 0 ]]; then
    echo "Paired p1 eval failed for ${run_id}; log=${log_file}" >&2
    exit "${eval_status}"
fi

set +e
"${python_bin}" "${RUN_DIR}/log-p1-paired-eval-to-wandb.py" \
    --result "${result_file}" \
    --log "${log_file}" \
    >"${wandb_log_file}" 2>&1
wandb_status=$?
set -e
printf '%s\n' "${wandb_status}" >"${wandb_status_file}"
if [[ "${wandb_status}" -ne 0 ]]; then
    echo "Offline W&B logging failed for ${run_id}; log=${wandb_log_file}" >&2
fi
echo "Completed paired p1 eval ${run_id}"
