#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-dlms-grid-expansion-e1-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
sweep_config="${script_dir}/configs/dlms-grid-expansion-e1.env"
experiment_plan="${script_dir}/configs/dlms-grid-expansion-e1-plan.md"

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "${sweep_config}"

for base_run_dir in "${BASE_P0_RUN_DIR}" "${BASE_P1_RUN_DIR}"; do
    if [[ ! -f "${base_run_dir}/summary.json" ]]; then
        echo "Missing completed base run: ${base_run_dir}" >&2
        exit 1
    fi
done

mkdir -p \
    "${run_dir}/analysis" \
    "${run_dir}/checkpoints" \
    "${run_dir}/configs/runs" \
    "${run_dir}/configs/shards" \
    "${run_dir}/inputs/benchmark/manifests" \
    "${run_dir}/inputs/data" \
    "${run_dir}/inputs/submissions/dlms" \
    "${run_dir}/inputs/submissions/loopholing_dlms" \
    "${run_dir}/logs/runs" \
    "${run_dir}/results" \
    "${run_dir}/status/runs" \
    "${run_dir}/wandb"

for file in \
    dlms-grid-expansion-e1.sbatch \
    dlms-grid-expansion-postprocess-e1.sbatch \
    dlms-hparam-sweep.py \
    run-dlms-hparam-sweep-worker.sh \
    log-dlms-hparam-sweep-to-wandb.py \
    summarize-dlms-hparam-sweep.py; do
    cp "${script_dir}/${file}" "${run_dir}/${file}"
done
cp "${repo_dir}/scripts/analysis/plot-dlms-expanded-grid.py" \
    "${run_dir}/plot-dlms-expanded-grid.py"
cp "${repo_dir}/scripts/analysis/rasterize-simple-svg.py" \
    "${run_dir}/rasterize-simple-svg.py"
cp "${sweep_config}" "${run_dir}/configs/"
cp "${experiment_plan}" "${run_dir}/experiment-plan.md"
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" \
    "${run_dir}/inputs/benchmark/manifests/"
cp "${repo_dir}"/benchmark/*.py "${run_dir}/inputs/benchmark/"
cp "${repo_dir}"/data/*.py "${run_dir}/inputs/data/"
cp "${repo_dir}/submissions/dlms/submission.py" \
    "${run_dir}/inputs/submissions/dlms/submission.py"
cp "${repo_dir}/submissions/loopholing_dlms/submission.py" \
    "${run_dir}/inputs/submissions/loopholing_dlms/submission.py"

run_list="${run_dir}/configs/dlms-grid-expansion-e1.txt"
run_count=0
learning_rate_index=0
for learning_rate in ${LEARNING_RATES}; do
    for endpoint in ${ENDPOINTS}; do
        for implementation in ${IMPLEMENTATIONS}; do
            case "${implementation}" in
                dlms) submission="inputs/submissions/dlms/submission.py" ;;
                loopholing_dlms) submission="inputs/submissions/loopholing_dlms/submission.py" ;;
                *) echo "Unknown implementation: ${implementation}" >&2; exit 1 ;;
            esac
            for depth in ${DEPTHS}; do
                for width in ${WIDTHS}; do
                    if [[ " ${BASE_LEARNING_RATES} " == *" ${learning_rate} "* \
                        && " ${BASE_WIDTHS} " == *" ${width} "* ]]; then
                        continue
                    fi
                    heads=$((width / 64))
                    for pad_loss_weight in ${PAD_LOSS_WEIGHTS}; do
                        pad_slug="${pad_loss_weight/./p}"
                        printf -v run_id \
                            '%s-%s-d%d-w%d-xlr%02d-pad%s-e1' \
                            "${implementation}" "${endpoint}" "${depth}" "${width}" \
                            "${learning_rate_index}" "${pad_slug}"
                        config_file="${run_dir}/configs/runs/${run_id}.env"
                        printf '%s\n' \
                            "RUN_ID=${run_id}" \
                            "ENDPOINT=${endpoint}" \
                            "IMPLEMENTATION=${implementation}" \
                            "MANIFEST=inputs/benchmark/manifests/h100_easy_e1.json" \
                            "SUBMISSION=${submission}" \
                            "D_MODEL=${width}" \
                            "NUM_BLOCKS=${depth}" \
                            "NUM_HEADS=${heads}" \
                            "LEARNING_RATE=${learning_rate}" \
                            "LEARNING_RATE_INDEX=${learning_rate_index}" \
                            "PAD_LOSS_WEIGHT=${pad_loss_weight}" \
                            "SAMPLERS=${SAMPLERS}" \
                            "TRAINING_SEED=${TRAINING_SEED}" \
                            "TRAINING_BUDGET_SECONDS=${TRAINING_BUDGET_SECONDS}" \
                            "TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}" \
                            "EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE}" \
                            "SAMPLING_BUDGET=${SAMPLING_BUDGET}" \
                            "TRACE_EVERY_STEPS=${TRACE_EVERY_STEPS}" \
                            >"${config_file}"
                        printf '%s\n' "${run_id}" >>"${run_list}"
                        run_count=$((run_count + 1))
                    done
                done
            done
        done
    done
    learning_rate_index=$((learning_rate_index + 1))
done

if [[ "${run_count}" -ne "${EXPECTED_RUNS}" ]]; then
    echo "Expected ${EXPECTED_RUNS} incremental runs, generated ${run_count}" >&2
    exit 1
fi

split \
    --lines="${RUNS_PER_ARRAY_TASK}" \
    --numeric-suffixes=0 \
    --suffix-length=3 \
    --additional-suffix=.txt \
    "${run_list}" \
    "${run_dir}/configs/shards/array-"

shard_count="$(find "${run_dir}/configs/shards" -type f -name 'array-*.txt' | wc -l)"
if [[ "${shard_count}" -ne "${EXPECTED_ARRAY_TASKS}" ]]; then
    echo "Expected ${EXPECTED_ARRAY_TASKS} array shards, found ${shard_count}" >&2
    exit 1
fi

find \
    "${run_dir}/configs" \
    "${run_dir}/inputs" \
    "${run_dir}/experiment-plan.md" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/dlms-grid-expansion-e1.sbatch" \
    "${run_dir}/dlms-grid-expansion-postprocess-e1.sbatch" \
    "${run_dir}/run-dlms-hparam-sweep-worker.sh" \
    "${run_dir}/log-dlms-hparam-sweep-to-wandb.py" \
    "${run_dir}/plot-dlms-expanded-grid.py"

array_end=$((EXPECTED_ARRAY_TASKS - 1))
array_job_id="$(sbatch \
    --parsable \
    --array="0-${array_end}%${ARRAY_CONCURRENCY}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir}" \
    "${run_dir}/dlms-grid-expansion-e1.sbatch")"

postprocess_job_id="$(sbatch \
    --parsable \
    --dependency="afterany:${array_job_id}" \
    --output="${run_dir}/logs/postprocess-%j.out" \
    --error="${run_dir}/logs/postprocess-%j.err" \
    --export="ALL,RUN_DIR=${run_dir},VENV_DIR=${venv_dir},BASE_P0_RUN_DIR=${BASE_P0_RUN_DIR},BASE_P1_RUN_DIR=${BASE_P1_RUN_DIR},EXPECTED_RUNS=${EXPECTED_RUNS}" \
    "${run_dir}/dlms-grid-expansion-postprocess-e1.sbatch")"

printf '%s\n' "${array_job_id}" >"${run_dir}/slurm-array-job-id.txt"
printf '%s\n' "${postprocess_job_id}" >"${run_dir}/slurm-postprocess-job-id.txt"
printf '%s\n' "${run_dir}" >"${run_root}/latest-dlms-grid-expansion-e1.txt"
printf 'RUN_DIR=%s\nARRAY_JOB_ID=%s\nPOSTPROCESS_JOB_ID=%s\n' \
    "${run_dir}" "${array_job_id}" "${postprocess_job_id}"
