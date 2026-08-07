#!/usr/bin/env bash

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${REPO_DIR:?REPO_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${DATA_WORKDIR:?DATA_WORKDIR is required}"

slot="${1:?worker slot is required}"
config_file="${RUN_DIR}/configs/checkpoints.tsv"
line="$(sed -n "$((slot + 1))p" "${config_file}")"
if [[ -z "${line}" ]]; then
    echo "No checkpoint configured for slot ${slot}" >&2
    exit 2
fi

IFS=$'\t' read -r checkpoint_id submission_file checkpoint_path <<<"${line}"
output_file="${RUN_DIR}/results/${checkpoint_id}.json"
log_file="${RUN_DIR}/logs/${checkpoint_id}.log"
status_file="${RUN_DIR}/status/${checkpoint_id}.exit-code"
python_bin="${VENV_DIR}/bin/python"

cd "${DATA_WORKDIR}"
set +e
"${python_bin}" -P "${RUN_DIR}/checkpoint-prediction-audit.py" \
    --manifest "${RUN_DIR}/inputs/h100_easy_e1.json" \
    --submission-file "${submission_file}" \
    --checkpoint "${checkpoint_path}" \
    --checkpoint-id "${checkpoint_id}" \
    --seed 74 \
    --output "${output_file}" \
    >"${log_file}" 2>&1
status=$?
set -e
printf '%s\n' "${status}" >"${status_file}"
exit "${status}"
