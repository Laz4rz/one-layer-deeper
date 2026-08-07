#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
worker_count="${2:?worker count is required}"
grid="${GRID_FILE:-${RUN_DIR}/configs/recurrent-dlms-pilot-e1.tsv}"
python_bin="${VENV_DIR}/bin/python"

line_index=0
while IFS=$'\t' read -r run_id endpoint loopholing width physical_blocks inner_recurrence heads learning_rate; do
    if [[ "${run_id}" == "run_id" || -z "${run_id}" ]]; then
        continue
    fi
    if (( line_index % worker_count != slot )); then
        line_index=$((line_index + 1))
        continue
    fi
    line_index=$((line_index + 1))

    log_file="${RUN_DIR}/logs/runs/${run_id}.log"
    result_file="${RUN_DIR}/results/${run_id}.json"
    checkpoint_dir="${RUN_DIR}/checkpoints/${run_id}"
    checkpoint_file="${checkpoint_dir}/final.pt"
    status_file="${RUN_DIR}/status/runs/${run_id}.exit-code"
    mkdir -p "${checkpoint_dir}"
    echo "Starting ${run_id} on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

    set +e
    "${python_bin}" -P "${RUN_DIR}/inputs/recurrent-dlms-pilot.py" \
        --submission-file "${RUN_DIR}/inputs/recurrent-dlms-submission.py" \
        --manifest "${RUN_DIR}/inputs/h100_easy_e1.json" \
        --data-workdir "${DATA_WORKDIR}" \
        --run-id "${run_id}" \
        --endpoint "${endpoint}" \
        --width "${width}" \
        --physical-blocks "${physical_blocks}" \
        --inner-recurrence "${inner_recurrence}" \
        --use-loopholing "${loopholing}" \
        --heads "${heads}" \
        --seed 17 \
        --steps 1000 \
        --batch-size 512 \
        --eval-examples 512 \
        --learning-rate "${learning_rate}" \
        --warmup-steps 10 \
        --pad-corruption-rate 0.01 \
        --self-condition-rate 0.9 \
        --eval-pairs "1x1,1x2,1x4,1x8,1x15,2x1,2x2,2x4,2x8,2x15,4x1,4x2,4x4,4x8,8x1,8x2,8x4" \
        --output "${result_file}" \
        --checkpoint "${checkpoint_file}" \
        --submission-snapshot "${checkpoint_dir}/submission.py" \
        >"${log_file}" 2>&1
    run_status=$?
    set -e
    printf '%s\n' "${run_status}" >"${status_file}"
    if [[ "${run_status}" -ne 0 ]]; then
        echo "Failed ${run_id}; exit=${run_status}; log=${log_file}" >&2
    else
        echo "Completed ${run_id}"
    fi
done <"${grid}"
