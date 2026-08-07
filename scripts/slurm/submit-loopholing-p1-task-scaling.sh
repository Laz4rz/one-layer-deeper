#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-loopholing-p1-task-scaling-e2-m5-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
campaign_config="${script_dir}/configs/loopholing-p1-task-scaling.env"
task_table="${script_dir}/configs/loopholing-p1-task-scaling.tsv"
experiment_plan="${script_dir}/configs/loopholing-p1-task-scaling-plan.md"

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "${campaign_config}"

mkdir -p \
    "${run_dir}/analysis" \
    "${run_dir}/checkpoints" \
    "${run_dir}/configs/runs" \
    "${run_dir}/configs/shards" \
    "${run_dir}/inputs/benchmark/manifests" \
    "${run_dir}/inputs/data" \
    "${run_dir}/inputs/submissions/loopholing_dlms" \
    "${run_dir}/logs/runs" \
    "${run_dir}/results" \
    "${run_dir}/status/runs" \
    "${run_dir}/wandb"

for file in \
    loopholing-p1-task-scaling.sbatch \
    loopholing-p1-task-scaling-postprocess.sbatch \
    dlms-hparam-sweep.py \
    run-dlms-hparam-sweep-worker.sh \
    log-dlms-hparam-sweep-to-wandb.py \
    summarize-dlms-hparam-sweep.py; do
    cp "${script_dir}/${file}" "${run_dir}/${file}"
done
cp "${repo_dir}/scripts/analysis/plot-loopholing-task-scaling.py" \
    "${run_dir}/plot-loopholing-task-scaling.py"
cp "${repo_dir}/scripts/analysis/rasterize-simple-svg.py" \
    "${run_dir}/rasterize-simple-svg.py"
cp "${campaign_config}" "${run_dir}/configs/"
cp "${task_table}" "${run_dir}/configs/"
cp "${experiment_plan}" "${run_dir}/experiment-plan.md"
cp "${repo_dir}/docs/experiments/experiment_journal.md" \
    "${run_dir}/inputs/experiment_journal.md"
cp "${repo_dir}"/benchmark/*.py "${run_dir}/inputs/benchmark/"
cp "${repo_dir}"/data/*.py "${run_dir}/inputs/data/"
cp "${repo_dir}/submissions/loopholing_dlms/submission.py" \
    "${run_dir}/inputs/submissions/loopholing_dlms/submission.py"

task_count=0
while IFS=$'\t' read -r task tier manifest training_seconds canvas_length sampling_budget; do
    if [[ "${task}" == "task" ]]; then
        continue
    fi
    if [[ ! -f "${repo_dir}/${manifest}" ]]; then
        echo "Missing manifest for ${task}: ${repo_dir}/${manifest}" >&2
        exit 1
    fi
    cp "${repo_dir}/${manifest}" "${run_dir}/inputs/benchmark/manifests/"
    task_count=$((task_count + 1))
done <"${task_table}"
if [[ "${task_count}" -ne "${EXPECTED_TASKS}" ]]; then
    echo "Expected ${EXPECTED_TASKS} tasks, found ${task_count}" >&2
    exit 1
fi

run_list="${run_dir}/configs/run-list.txt"
run_count=0
width_index=0
for width in ${WIDTHS}; do
    heads=$((width / 64))
    printf -v shard_name 'width-%03d.txt' "${width_index}"
    shard_path="${run_dir}/configs/shards/${shard_name}"
    while IFS=$'\t' read -r task tier manifest training_seconds canvas_length sampling_budget; do
        if [[ "${task}" == "task" ]]; then
            continue
        fi
        manifest_name="${manifest##*/}"
        run_id="loopholing-p1-d${DEPTH}-w${width}-${task}"
        config_file="${run_dir}/configs/runs/${run_id}.env"
        printf '%s\n' \
            "RUN_ID=${run_id}" \
            "TASK=${task}" \
            "TIER=${tier}" \
            "ENDPOINT=p1" \
            "IMPLEMENTATION=loopholing_dlms" \
            "MANIFEST=inputs/benchmark/manifests/${manifest_name}" \
            "SUBMISSION=inputs/submissions/loopholing_dlms/submission.py" \
            "D_MODEL=${width}" \
            "NUM_BLOCKS=${DEPTH}" \
            "NUM_HEADS=${heads}" \
            "LEARNING_RATE=${LEARNING_RATE}" \
            "PAD_LOSS_WEIGHT=${PAD_LOSS_WEIGHT}" \
            "SAMPLERS=${SAMPLERS}" \
            "TRAINING_SEED=${TRAINING_SEED}" \
            "TRAINING_BUDGET_SECONDS=${training_seconds}" \
            "TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}" \
            "EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE}" \
            "CANVAS_LENGTH=${canvas_length}" \
            "SAMPLING_BUDGET=${sampling_budget}" \
            "TRACE_EVERY_STEPS=${TRACE_EVERY_STEPS}" \
            >"${config_file}"
        printf '%s\n' "${run_id}" >>"${shard_path}"
        printf '%s\n' "${run_id}" >>"${run_list}"
        run_count=$((run_count + 1))
    done <"${task_table}"
    width_index=$((width_index + 1))
done

if [[ "${width_index}" -ne "${EXPECTED_WIDTHS}" ]]; then
    echo "Expected ${EXPECTED_WIDTHS} widths, generated ${width_index}" >&2
    exit 1
fi
if [[ "${run_count}" -ne "${EXPECTED_RUNS}" ]]; then
    echo "Expected ${EXPECTED_RUNS} runs, generated ${run_count}" >&2
    exit 1
fi
shard_count="$(find "${run_dir}/configs/shards" -type f -name 'width-*.txt' | wc -l)"
if [[ "${shard_count}" -ne "${EXPECTED_ARRAY_TASKS}" ]]; then
    echo "Expected ${EXPECTED_ARRAY_TASKS} width shards, found ${shard_count}" >&2
    exit 1
fi
while IFS= read -r shard_path; do
    if [[ "$(wc -l <"${shard_path}")" -ne "${EXPECTED_TASKS}" ]]; then
        echo "Invalid width shard: ${shard_path}" >&2
        exit 1
    fi
done < <(find "${run_dir}/configs/shards" -type f -name 'width-*.txt' | sort)

find \
    "${run_dir}/configs" \
    "${run_dir}/inputs" \
    "${run_dir}/experiment-plan.md" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/loopholing-p1-task-scaling.sbatch" \
    "${run_dir}/loopholing-p1-task-scaling-postprocess.sbatch" \
    "${run_dir}/run-dlms-hparam-sweep-worker.sh" \
    "${run_dir}/log-dlms-hparam-sweep-to-wandb.py" \
    "${run_dir}/plot-loopholing-task-scaling.py"

array_end=$((EXPECTED_ARRAY_TASKS - 1))
array_job_id="$(sbatch \
    --parsable \
    --array="0-${array_end}%${ARRAY_CONCURRENCY}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WORKERS_PER_NODE=${WORKERS_PER_NODE}" \
    "${run_dir}/loopholing-p1-task-scaling.sbatch")"

postprocess_job_id="$(sbatch \
    --parsable \
    --dependency="afterany:${array_job_id}" \
    --output="${run_dir}/logs/postprocess-%j.out" \
    --error="${run_dir}/logs/postprocess-%j.err" \
    --export="ALL,RUN_DIR=${run_dir},VENV_DIR=${venv_dir},EXPECTED_RUNS=${EXPECTED_RUNS}" \
    "${run_dir}/loopholing-p1-task-scaling-postprocess.sbatch")"

printf '%s\n' "${array_job_id}" >"${run_dir}/slurm-array-job-id.txt"
printf '%s\n' "${postprocess_job_id}" >"${run_dir}/slurm-postprocess-job-id.txt"
printf '%s\n' "${run_dir}" >"${run_root}/latest-loopholing-p1-task-scaling.txt"
printf 'RUN_DIR=%s\nARRAY_JOB_ID=%s\nPOSTPROCESS_JOB_ID=%s\n' \
    "${run_dir}" "${array_job_id}" "${postprocess_job_id}"
