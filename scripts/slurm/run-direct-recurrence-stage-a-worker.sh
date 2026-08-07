#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
worker_count="${2:?worker count is required}"
grid="${GRID_FILE:-${RUN_DIR}/configs/direct-recurrence-stage-a-e1.tsv}"
python_bin="${VENV_DIR}/bin/python"

line_index=0
while IFS=$'\t' read -r run_id model_kind family variant width blocks recurrence heads learning_rate; do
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
    echo "Starting ${run_id} on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

    set +e
    if [[ "${model_kind}" == "direct" ]]; then
        "${python_bin}" -P "${RUN_DIR}/inputs/direct-recurrence-comparison.py" \
            --submission "${RUN_DIR}/inputs/recurrent-forward-submission.py" \
            --manifest "${RUN_DIR}/inputs/h100_easy_e1.json" \
            --data-workdir "${DATA_WORKDIR}" \
            --run-id "${run_id}" \
            --family "${family}" \
            --variant "${variant}" \
            --width "${width}" \
            --physical-blocks "${blocks}" \
            --recurrence "${recurrence}" \
            --heads "${heads}" \
            --seed 17 \
            --steps 1000 \
            --batch-size 512 \
            --eval-examples 512 \
            --learning-rate "${learning_rate}" \
            --warmup-steps 10 \
            --budgets 1,2,4,8,16,32 \
            --output "${result_file}" \
            --checkpoint "${checkpoint_file}" \
            --submission-snapshot "${checkpoint_dir}/submission.py" \
            >"${log_file}" 2>&1
        run_status=$?
    else
        submission_file="${RUN_DIR}/inputs/dlms-submission.py"
        if [[ "${variant}" == "loopholing" ]]; then
            submission_file="${RUN_DIR}/inputs/loopholing-dlms-submission.py"
        fi
        "${python_bin}" -P "${RUN_DIR}/inputs/lddm-arch-comparison.py" \
            --submission-file "${submission_file}" \
            --manifest "${RUN_DIR}/inputs/h100_easy_e1.json" \
            --data-workdir "${DATA_WORKDIR}" \
            --run-id "${run_id}" \
            --endpoint "${family}" \
            --width "${width}" \
            --depth "${blocks}" \
            --heads "${heads}" \
            --seed 17 \
            --steps 1000 \
            --batch-size 512 \
            --eval-examples 512 \
            --learning-rate "${learning_rate}" \
            --warmup-steps 10 \
            --pad-corruption-rate 0.01 \
            --self-condition-rate 0.9 \
            --budgets 1,2,4,8,15 \
            --output "${result_file}" \
            --checkpoint "${checkpoint_file}" \
            >"${log_file}" 2>&1
        run_status=$?
    fi
    set -e
    printf '%s\n' "${run_status}" >"${status_file}"
    if [[ "${run_status}" -ne 0 ]]; then
        echo "Failed ${run_id}; exit=${run_status}; log=${log_file}" >&2
    else
        echo "Completed ${run_id}"
    fi
done <"${grid}"
