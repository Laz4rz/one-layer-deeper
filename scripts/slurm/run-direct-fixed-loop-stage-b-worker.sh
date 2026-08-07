#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

task_id="${1:?task id is required}"
slot="${2:?worker slot is required}"
worker_count="${3:?worker count is required}"
grid="${GRID_FILE:-${RUN_DIR}/configs/stage-b-grid.tsv}"
python_bin="${VENV_DIR}/bin/python"

matching_index=0
overall_status=0
while IFS=$'\t' read -r run_id row_task base_run_id profile width physical_blocks recurrence heads batch_size learning_rate schedule warmup_fraction lr_min_factor time_seconds; do
    if [[ "${run_id}" == "run_id" || "${row_task}" != "${task_id}" ]]; then
        continue
    fi
    if (( matching_index % worker_count != slot )); then
        matching_index=$((matching_index + 1))
        continue
    fi
    matching_index=$((matching_index + 1))

    log_file="${RUN_DIR}/logs/runs/${run_id}.log"
    result_file="${RUN_DIR}/results/${run_id}.json"
    checkpoint_dir="${RUN_DIR}/checkpoints/${run_id}"
    status_file="${RUN_DIR}/status/runs/${run_id}.exit-code"
    mkdir -p "${checkpoint_dir}"
    echo "Starting ${run_id} on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    set +e
    "${python_bin}" -P "${RUN_DIR}/inputs/direct-fixed-loop-time-sweep.py" \
        --submission "${RUN_DIR}/inputs/recurrent-forward-submission.py" \
        --manifest "${RUN_DIR}/inputs/${row_task}.json" \
        --data-workdir "${DATA_WORKDIR}" \
        --run-id "${run_id}" \
        --task-id "${row_task}" \
        --width "${width}" \
        --physical-blocks "${physical_blocks}" \
        --recurrence "${recurrence}" \
        --heads "${heads}" \
        --seed 17 \
        --time-seconds "${time_seconds}" \
        --batch-size "${batch_size}" \
        --learning-rate "${learning_rate}" \
        --schedule "${schedule}" \
        --warmup-fraction "${warmup_fraction}" \
        --lr-min-factor "${lr_min_factor}" \
        --checkpoint-fractions "0.25,0.5,0.75,1.0" \
        --eval-examples 512 \
        --eval-budgets native \
        --output "${result_file}" \
        --checkpoint-dir "${checkpoint_dir}" \
        --submission-snapshot "${checkpoint_dir}/submission.py" \
        >"${log_file}" 2>&1
    run_status=$?
    set -e
    printf '%s\n' "${run_status}" >"${status_file}"
    if [[ "${run_status}" -ne 0 ]]; then
        echo "Failed ${run_id}; exit=${run_status}; log=${log_file}" >&2
        overall_status=1
    else
        echo "Completed ${run_id}"
    fi
done <"${grid}"
exit "${overall_status}"
