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
log_file="${RUN_DIR}/logs/runs/${run_id}.log"
status_file="${RUN_DIR}/status/runs/${run_id}.exit-code"
wandb_log_file="${RUN_DIR}/logs/runs/${run_id}.wandb.log"
wandb_status_file="${RUN_DIR}/status/runs/${run_id}.wandb-exit-code"

echo "Starting ${run_id}; task=${TASK_ID}; schedule=${LR_SCHEDULE}; seed=${TRAINING_SEED}; horizon_steps=${SCHEDULE_HORIZON_STEPS}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
cd "${DATA_WORKDIR}"
set +e
{
    "${python_bin}" -c 'import json, platform, torch; print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"), "gpu_count": torch.cuda.device_count(), "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, sort_keys=True))'
    "${python_bin}" -P -m benchmark.runner \
        --manifest "${RUN_DIR}/${MANIFEST}" \
        --submission-file "${RUN_DIR}/${SUBMISSION}" \
        --include-structured-metrics \
        --checkpoint-dir "${RUN_DIR}/checkpoints/${run_id}" \
        --checkpoint-seconds 60 180 \
        --initial-checkpoint "${SOURCE_CHECKPOINT}" \
        --save-training-state
} >"${log_file}" 2>&1
run_status=$?
set -e

printf '%s\n' "${run_status}" >"${status_file}"
if [[ "${run_status}" -ne 0 ]]; then
    echo "Retained failed cell ${run_id}; exit=${run_status}; log=${log_file}" >&2
    exit 0
fi

sed -n 's/^RESULT_JSON=//p' "${log_file}" | tail -n 1 >"${result_file}"
set +e
"${python_bin}" "${RUN_DIR}/log-result-to-wandb.py" \
    --run-id "${run_id}" \
    --result "${result_file}" \
    --log "${log_file}" \
    --manifest "${RUN_DIR}/${MANIFEST}" \
    --submission "${RUN_DIR}/${SUBMISSION}" \
    >"${wandb_log_file}" 2>&1
wandb_status=$?
set -e
printf '%s\n' "${wandb_status}" >"${wandb_status_file}"
if [[ "${wandb_status}" -ne 0 ]]; then
    echo "Offline W&B logging failed for ${run_id}; log=${wandb_log_file}" >&2
fi
echo "Completed ${run_id}"
