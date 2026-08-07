#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${REPO_DIR:?REPO_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
config_list="${2:?config list is required}"
worker_count=8
python_bin="${VENV_DIR}/bin/python"

mapfile -t run_ids < <(sed -e '/^[[:space:]]*$/d' -e '/^[[:space:]]*#/d' "${config_list}")
worker_status=0

for ((index = slot; index < ${#run_ids[@]}; index += worker_count)); do
    run_id="${run_ids[index]}"
    config_file="${RUN_DIR}/configs/runs/${run_id}.env"
    log_file="${RUN_DIR}/logs/runs/${run_id}.log"
    wandb_log_file="${RUN_DIR}/logs/runs/${run_id}.wandb.log"
    result_file="${RUN_DIR}/results/${run_id}.json"
    status_file="${RUN_DIR}/status/runs/${run_id}.exit-code"
    wandb_status_file="${RUN_DIR}/status/runs/${run_id}.wandb-exit-code"

    if [[ ! -f "${config_file}" ]]; then
        echo "Missing run config: ${config_file}" >&2
        printf '%s\n' 2 >"${status_file}"
        worker_status=1
        continue
    fi

    set -a
    # shellcheck disable=SC1090
    source "${config_file}"
    set +a

    manifest_path="${RUN_DIR}/${MANIFEST}"
    submission_path="${RUN_DIR}/${SUBMISSION}"

    echo "Starting ${run_id} on worker ${slot}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    cd "${DATA_WORKDIR}"
    set +e
    {
        "${python_bin}" -c 'import json, platform, torch; print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"), "gpu_count": torch.cuda.device_count(), "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, sort_keys=True))'
        "${python_bin}" -P -m benchmark.runner \
            --manifest "${manifest_path}" \
            --submission-file "${submission_path}" \
            --include-structured-metrics \
            --include-train-diagnostic \
            --checkpoint-dir "${RUN_DIR}/checkpoints/${run_id}"
    } >"${log_file}" 2>&1
    run_status=$?
    set -e

    printf '%s\n' "${run_status}" >"${status_file}"
    if [[ "${run_status}" -eq 0 ]]; then
        sed -n 's/^RESULT_JSON=//p' "${log_file}" | tail -n 1 >"${result_file}"
        if [[ "${WANDB_MODE:-disabled}" != "disabled" ]]; then
            set +e
            "${python_bin}" "${RUN_DIR}/log-result-to-wandb.py" \
                --run-id "${run_id}" \
                --result "${result_file}" \
                --log "${log_file}" \
                --manifest "${manifest_path}" \
                --submission "${submission_path}" \
                >"${wandb_log_file}" 2>&1
            wandb_status=$?
            set -e
            printf '%s\n' "${wandb_status}" >"${wandb_status_file}"
            if [[ "${wandb_status}" -ne 0 ]]; then
                echo "W&B replay failed for ${run_id}; log=${wandb_log_file}" >&2
            fi
        fi
        echo "Completed ${run_id}; log=${log_file}"
    else
        worker_status=1
        echo "Failed ${run_id} with exit code ${run_status}; log=${log_file}" >&2
    fi
done

exit "${worker_status}"
