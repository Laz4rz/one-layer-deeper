#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${REPO_DIR:?REPO_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
worker_count="${2:?worker count is required}"
grid="${RUN_DIR}/configs/lddm-arch-comparison-e1.tsv"
python_bin="${VENV_DIR}/bin/python"

line_index=0
while IFS=$'\t' read -r run_id endpoint loopholing width depth heads; do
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
    checkpoint_file="${RUN_DIR}/checkpoints/${run_id}/final.pt"
    status_file="${RUN_DIR}/status/runs/${run_id}.exit-code"
    case "${loopholing}" in
        0) submission_file="${RUN_DIR}/inputs/submissions/dlms/submission.py" ;;
        1) submission_file="${RUN_DIR}/inputs/submissions/loopholing_dlms/submission.py" ;;
        *) echo "Invalid loopholing selector for ${run_id}: ${loopholing}" >&2; exit 2 ;;
    esac
    echo "Starting ${run_id} on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

    set +e
    "${python_bin}" -P "${RUN_DIR}/inputs/lddm-arch-comparison.py" \
        --submission-file "${submission_file}" \
        --manifest "${RUN_DIR}/inputs/h100_easy_e1.json" \
        --data-workdir "${DATA_WORKDIR}" \
        --run-id "${run_id}" \
        --endpoint "${endpoint}" \
        --width "${width}" \
        --depth "${depth}" \
        --heads "${heads}" \
        --seed 17 \
        --steps 1000 \
        --batch-size 512 \
        --eval-examples 512 \
        --learning-rate 1e-4 \
        --warmup-steps 10 \
        --pad-corruption-rate 0.01 \
        --self-condition-rate 0.9 \
        --budgets 1,2,4,8,15 \
        --output "${result_file}" \
        --checkpoint "${checkpoint_file}" \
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
