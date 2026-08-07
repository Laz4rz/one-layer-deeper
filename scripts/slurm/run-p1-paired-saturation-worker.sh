#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

run_id="${1:?run id is required}"
config_file="${RUN_DIR}/configs/runs/${run_id}.env"
python_bin="${VENV_DIR}/bin/python"

set -a
# shellcheck disable=SC1090
source "${config_file}"
set +a

result_file="${RUN_DIR}/results/${run_id}.json"
log_file="${RUN_DIR}/logs/${run_id}.log"
status_file="${RUN_DIR}/status/${run_id}.exit-code"

echo "Starting paired p1 saturation ${run_id}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
cd "${DATA_WORKDIR}"
set +e
"${python_bin}" -P "${RUN_DIR}/p1-paired-step-sweep.py" \
    --manifest "${RUN_DIR}/inputs/h100_easy_e1.json" \
    --submission-file "${RUN_DIR}/${SUBMISSION}" \
    --checkpoint "${RUN_DIR}/${CHECKPOINT}" \
    --source-paired-eval "${RUN_DIR}/${SOURCE_PAIRED_EVAL}" \
    --run-config "${config_file}" \
    --run-id "${run_id}" \
    --selection-label "${SELECTION_LABEL}" \
    --steps ${SAMPLING_STEPS} \
    --seed "${TRAINING_SEED:-74}" \
    --sampling-draws "${SAMPLING_DRAWS}" \
    --sampling-seed "${SAMPLING_SEED}" \
    --budget-seconds "${POINT_BUDGET_SECONDS}" \
    --output "${result_file}" \
    >"${log_file}" 2>&1
worker_status=$?
set -e
printf '%s\n' "${worker_status}" >"${status_file}"
if [[ "${worker_status}" -ne 0 ]]; then
    echo "Paired p1 saturation failed for ${run_id}; log=${log_file}" >&2
    exit "${worker_status}"
fi
echo "Completed paired p1 saturation ${run_id}"
