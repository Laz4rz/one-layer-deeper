#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"
: "${SHARD_COUNT:?SHARD_COUNT is required}"

shard_index="${1:?shard index is required}"
slot="${2:?worker slot is required}"
worker_count="${3:?worker count is required}"
grid="${GRID_FILE:-${RUN_DIR}/configs/stage-c-grid.tsv}"
python_bin="${VENV_DIR}/bin/python"
global_worker=$((shard_index * worker_count + slot))
global_workers=$((SHARD_COUNT * worker_count))

row_index=0
overall_status=0
while IFS=$'\t' read -r run_id task_id base_run_id profile width physical_blocks recurrence heads batch_size learning_rate schedule warmup_fraction lr_min_factor time_seconds seed; do
    if [[ "${run_id}" == "run_id" ]]; then
        continue
    fi
    if (( row_index % global_workers != global_worker )); then
        row_index=$((row_index + 1))
        continue
    fi
    row_index=$((row_index + 1))

    log_file="${RUN_DIR}/logs/runs/${run_id}.log"
    result_file="${RUN_DIR}/results/${run_id}.json"
    checkpoint_dir="${RUN_DIR}/checkpoints/${run_id}"
    status_file="${RUN_DIR}/status/runs/${run_id}.exit-code"
    mkdir -p "${checkpoint_dir}"
    echo "Starting ${run_id} on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    set +e
    "${python_bin}" -P "${RUN_DIR}/inputs/direct-fixed-loop-time-sweep.py" \
        --submission "${RUN_DIR}/inputs/recurrent-forward-submission.py" \
        --manifest "${RUN_DIR}/inputs/${task_id}.json" \
        --data-workdir "${DATA_WORKDIR}" \
        --run-id "${run_id}" \
        --task-id "${task_id}" \
        --width "${width}" \
        --physical-blocks "${physical_blocks}" \
        --recurrence "${recurrence}" \
        --heads "${heads}" \
        --seed "${seed}" \
        --time-seconds "${time_seconds}" \
        --batch-size "${batch_size}" \
        --learning-rate "${learning_rate}" \
        --schedule "${schedule}" \
        --warmup-fraction "${warmup_fraction}" \
        --lr-min-factor "${lr_min_factor}" \
        --checkpoint-fractions "0.25,0.5,0.75,1.0" \
        --eval-examples 0 \
        --eval-budgets "1,2,4,8,16,32" \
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
