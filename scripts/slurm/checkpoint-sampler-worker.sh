#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
work_list="${2:?work list is required}"
worker_count="${SAMPLER_WORKER_COUNT:-8}"
python_bin="${VENV_DIR}/bin/python"
config_file="${RUN_DIR}/configs/masked-sampler-matrix-e1.json"

mapfile -t work_items < <(sed -e '/^[[:space:]]*$/d' -e '/^[[:space:]]*#/d' "${work_list}")
worker_status=0

for ((index = slot; index < ${#work_items[@]}; index += worker_count)); do
    IFS=$'\t' read -r checkpoint_id sampler <<<"${work_items[index]}"
    result_dir="${RUN_DIR}/results/${checkpoint_id}"
    log_dir="${RUN_DIR}/logs/${checkpoint_id}"
    status_dir="${RUN_DIR}/status/${checkpoint_id}"
    mkdir -p "${result_dir}" "${log_dir}" "${status_dir}"

    log_file="${log_dir}/${sampler}.log"
    result_file="${result_dir}/${sampler}.json"
    status_file="${status_dir}/${sampler}.exit-code"

    echo "Starting ${checkpoint_id}/${sampler} on worker ${slot}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    cd "${DATA_WORKDIR}"
    set +e
    "${python_bin}" "${RUN_DIR}/masked-sampler-eval.py" \
        --config "${config_file}" \
        --run-dir "${RUN_DIR}" \
        --checkpoint-id "${checkpoint_id}" \
        --sampler "${sampler}" \
        --output "${result_file}" \
        >"${log_file}" 2>&1
    run_status=$?
    set -e

    printf '%s\n' "${run_status}" >"${status_file}"
    if [[ "${run_status}" -eq 0 ]]; then
        echo "Completed ${checkpoint_id}/${sampler}; log=${log_file}"
    else
        worker_status=1
        echo "Failed ${checkpoint_id}/${sampler} with exit code ${run_status}; log=${log_file}" >&2
    fi
done

exit "${worker_status}"
