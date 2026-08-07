#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${TRAINING_DIR:?TRAINING_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
worker_count=8
python_bin="${VENV_DIR}/bin/python"
mapfile -t work_items <"${RUN_DIR}/configs/checkpoint-work.tsv"
worker_status=0

for ((index = slot; index < ${#work_items[@]}; index += worker_count)); do
    IFS=$'\t' read -r run_id checkpoint_id checkpoint_path <<<"${work_items[index]}"
    config_file="${TRAINING_DIR}/configs/runs/${run_id}.env"
    set -a
    # shellcheck disable=SC1090
    source "${config_file}"
    set +a

    eval_id="${run_id}-${checkpoint_id}"
    result_file="${RUN_DIR}/results/${eval_id}.json"
    log_file="${RUN_DIR}/logs/runs/${eval_id}.log"
    status_file="${RUN_DIR}/status/runs/${eval_id}.exit-code"
    wandb_log_file="${RUN_DIR}/logs/runs/${eval_id}.wandb.log"
    wandb_status_file="${RUN_DIR}/status/runs/${eval_id}.wandb-exit-code"
    original_args=()
    if [[ "${checkpoint_id}" == "final" ]]; then
        original_args=(--original-result "${TRAINING_DIR}/results/${run_id}.json")
    fi

    echo "Starting proper eval ${eval_id}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    cd "${DATA_WORKDIR}"
    set +e
    "${python_bin}" -P "${RUN_DIR}/proper-eval-checkpoint.py" \
        --manifest "${TRAINING_DIR}/${MANIFEST}" \
        --submission-file "${TRAINING_DIR}/${SUBMISSION}" \
        --checkpoint "${checkpoint_path}" \
        --run-config "${config_file}" \
        --run-id "${eval_id}" \
        --seed "${TRAINING_SEED}" \
        --draws 8 \
        --corruption-seed 917403 \
        --output "${result_file}" \
        "${original_args[@]}" \
        >"${log_file}" 2>&1
    eval_status=$?
    set -e
    printf '%s\n' "${eval_status}" >"${status_file}"
    if [[ "${eval_status}" -ne 0 ]]; then
        echo "Proper eval failed for ${eval_id}; log=${log_file}" >&2
        worker_status=1
        continue
    fi

    set +e
    "${python_bin}" "${RUN_DIR}/log-proper-eval-to-wandb.py" \
        --result "${result_file}" \
        --log "${log_file}" \
        >"${wandb_log_file}" 2>&1
    wandb_status=$?
    set -e
    printf '%s\n' "${wandb_status}" >"${wandb_status_file}"
    if [[ "${wandb_status}" -ne 0 ]]; then
        echo "Offline W&B logging failed for ${eval_id}; log=${wandb_log_file}" >&2
    fi
    echo "Completed proper eval ${eval_id}"
done

exit "${worker_status}"
