#!/usr/bin/env bash
#SBATCH --job-name=dlms-grid-plots
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:15:00

set -euo pipefail

: "${RUN_DIR:?RUN_DIR is required}"
: "${VENV_DIR:?VENV_DIR is required}"
: "${BASE_P0_RUN_DIR:?BASE_P0_RUN_DIR is required}"
: "${BASE_P1_RUN_DIR:?BASE_P1_RUN_DIR is required}"
: "${EXPECTED_RUNS:?EXPECTED_RUNS is required}"

export PATH="${VENV_DIR}/bin:${PATH}"
export PYTHONUNBUFFERED=1

overall_status=0
"${VENV_DIR}/bin/python" -P "${RUN_DIR}/summarize-dlms-hparam-sweep.py" \
    --run-dir "${RUN_DIR}" \
    --expected-runs "${EXPECTED_RUNS}" || overall_status=1

if "${VENV_DIR}/bin/python" -P "${RUN_DIR}/plot-dlms-expanded-grid.py" \
    --base-p0-run-dir "${BASE_P0_RUN_DIR}" \
    --base-p1-run-dir "${BASE_P1_RUN_DIR}" \
    --expansion-run-dir "${RUN_DIR}" \
    --output-dir "${RUN_DIR}/analysis"; then
    mapfile -d '' figure_svgs < <(
        find "${RUN_DIR}/analysis" -maxdepth 1 -type f -name '*.svg' -print0 \
            | sort -z
    )
    if [[ "${#figure_svgs[@]}" -gt 0 ]]; then
        "${VENV_DIR}/bin/python" -P "${RUN_DIR}/rasterize-simple-svg.py" \
            "${figure_svgs[@]}" || overall_status=1
    fi
else
    overall_status=1
fi

failed_statuses=0
while IFS= read -r status_path; do
    if [[ "$(<"${status_path}")" -ne 0 ]]; then
        failed_statuses=$((failed_statuses + 1))
    fi
done < <(find "${RUN_DIR}/status/runs" -maxdepth 1 -name '*.exit-code' -type f)
if [[ "${failed_statuses}" -ne 0 ]]; then
    overall_status=1
fi

printf '%s\n' "${overall_status}" >"${RUN_DIR}/status/postprocess.exit-code"
exit "${overall_status}"
