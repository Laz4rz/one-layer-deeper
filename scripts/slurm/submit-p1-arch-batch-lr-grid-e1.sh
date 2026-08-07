#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-p1-arch-batch-lr-grid-e1-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
grid_config="${script_dir}/configs/p1-arch-batch-lr-grid-e1.env"

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "${grid_config}"

mkdir -p \
    "${run_dir}/benchmark/manifests" \
    "${run_dir}/checkpoints" \
    "${run_dir}/configs/runs" \
    "${run_dir}/configs/shards" \
    "${run_dir}/inputs/benchmark" \
    "${run_dir}/inputs" \
    "${run_dir}/logs/runs" \
    "${run_dir}/results" \
    "${run_dir}/status/runs" \
    "${run_dir}/submissions" \
    "${run_dir}/wandb"

cp "${script_dir}/p1-arch-batch-lr-grid-e1.sbatch" "${run_dir}/"
cp "${script_dir}/run-p1-arch-batch-lr-worker.sh" "${run_dir}/"
cp "${script_dir}/log-result-to-wandb.py" "${run_dir}/"
cp "${grid_config}" "${run_dir}/configs/"
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" \
    "${run_dir}/benchmark/manifests/"
cp "${repo_dir}/benchmark/api.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/validation.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

run_list="${run_dir}/configs/p1-arch-batch-lr-grid-e1.txt"
lr_index=0
for learning_rate in ${LEARNING_RATES}; do
    for depth in ${DEPTHS}; do
        for width in ${WIDTHS}; do
            num_heads=$((width / 64))
            for effective_batch_size in ${EFFECTIVE_BATCH_SIZES}; do
                case "${effective_batch_size}" in
                    64)
                        physical_batch_size=64
                        accumulation_steps=1
                        ;;
                    512)
                        physical_batch_size=512
                        accumulation_steps=1
                        ;;
                    1024)
                        physical_batch_size=512
                        accumulation_steps=2
                        ;;
                    2048)
                        physical_batch_size=512
                        accumulation_steps=4
                        ;;
                    *)
                        echo "Unsupported effective batch size: ${effective_batch_size}" >&2
                        exit 1
                        ;;
                esac

                printf -v run_id \
                    'p1-d%d-w%d-bs%d-lr%02d-e1' \
                    "${depth}" "${width}" "${effective_batch_size}" "${lr_index}"
                submission_dir="${run_dir}/submissions/${run_id}"
                mkdir -p "${submission_dir}"
                cp "${repo_dir}/submissions/diffusion_gidd_uniform/submission.py" \
                    "${submission_dir}/submission.py"
                sed -i \
                    -e "s/^D_MODEL = 256$/D_MODEL = ${width}/" \
                    -e "s/^NUM_BLOCKS = 4$/NUM_BLOCKS = ${depth}/" \
                    -e "s/^NUM_HEADS = 4$/NUM_HEADS = ${num_heads}/" \
                    -e "s/^LEARNING_RATE = 3e-4$/LEARNING_RATE = ${learning_rate}/" \
                    -e "s/^WARMUP_STEPS = 30$/WARMUP_STEPS = 0/" \
                    -e "s/^LR_MIN_FACTOR = 0.1$/LR_MIN_FACTOR = 1.0/" \
                    -e "s/^TRAIN_BATCH_SIZE = 256$/TRAIN_BATCH_SIZE = ${physical_batch_size}/" \
                    -e "s/^GRADIENT_ACCUMULATION_STEPS = 1$/GRADIENT_ACCUMULATION_STEPS = ${accumulation_steps}/" \
                    "${submission_dir}/submission.py"

                grep -qx "D_MODEL = ${width}" "${submission_dir}/submission.py"
                grep -qx "NUM_BLOCKS = ${depth}" "${submission_dir}/submission.py"
                grep -qx "NUM_HEADS = ${num_heads}" "${submission_dir}/submission.py"
                grep -qx "LEARNING_RATE = ${learning_rate}" "${submission_dir}/submission.py"
                grep -qx "WARMUP_STEPS = 0" "${submission_dir}/submission.py"
                grep -qx "LR_MIN_FACTOR = 1.0" "${submission_dir}/submission.py"
                grep -qx "TRAIN_BATCH_SIZE = ${physical_batch_size}" "${submission_dir}/submission.py"
                grep -qx "GRADIENT_ACCUMULATION_STEPS = ${accumulation_steps}" "${submission_dir}/submission.py"

                config_file="${run_dir}/configs/runs/${run_id}.env"
                printf '%s\n' \
                    "MANIFEST=benchmark/manifests/h100_easy_e1.json" \
                    "SUBMISSION=submissions/${run_id}/submission.py" \
                    "SWEEP_NAME=p1-arch-batch-lr-grid-e1" \
                    "DIFFUSION_ENDPOINT=p1-uniform" \
                    "TIME_CONDITIONING=adaln" \
                    "MODEL_SIZE=d${depth}-w${width}" \
                    "NUM_BLOCKS=${depth}" \
                    "D_MODEL=${width}" \
                    "NUM_HEADS=${num_heads}" \
                    "LEARNING_RATE=${learning_rate}" \
                    "LEARNING_RATE_INDEX=${lr_index}" \
                    "LR_SCHEDULE=constant" \
                    "PHYSICAL_BATCH_SIZE=${physical_batch_size}" \
                    "EFFECTIVE_BATCH_SIZE=${effective_batch_size}" \
                    "GRADIENT_ACCUMULATION_STEPS=${accumulation_steps}" \
                    >"${config_file}"
                printf '%s\n' "${run_id}" >>"${run_list}"
            done
        done
    done
    lr_index=$((lr_index + 1))
done

if [[ "$(wc -l <"${run_list}")" -ne "${EXPECTED_RUNS}" ]]; then
    echo "Expected ${EXPECTED_RUNS} sweep runs" >&2
    exit 1
fi

split \
    --lines="${RUNS_PER_ARRAY_TASK}" \
    --numeric-suffixes=0 \
    --suffix-length=2 \
    --additional-suffix=.txt \
    "${run_list}" \
    "${run_dir}/configs/shards/array-"

shard_count="$(find "${run_dir}/configs/shards" -type f -name 'array-*.txt' | wc -l)"
if [[ "${shard_count}" -ne "${EXPECTED_ARRAY_TASKS}" ]]; then
    echo "Expected ${EXPECTED_ARRAY_TASKS} array shards, found ${shard_count}" >&2
    exit 1
fi
while IFS= read -r shard; do
    if [[ "$(wc -l <"${shard}")" -ne "${RUNS_PER_ARRAY_TASK}" ]]; then
        echo "Shard does not contain ${RUNS_PER_ARRAY_TASK} runs: ${shard}" >&2
        exit 1
    fi
done < <(find "${run_dir}/configs/shards" -type f -name 'array-*.txt' | sort)

find \
    "${run_dir}/benchmark" \
    "${run_dir}/configs" \
    "${run_dir}/inputs" \
    "${run_dir}/submissions" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/log-result-to-wandb.py" \
    "${run_dir}/p1-arch-batch-lr-grid-e1.sbatch" \
    "${run_dir}/run-p1-arch-batch-lr-worker.sh"

array_end=$((EXPECTED_ARRAY_TASKS - 1))
job_id="$(sbatch \
    --parsable \
    --array="0-${array_end}%${ARRAY_CONCURRENCY}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir}" \
    "${run_dir}/p1-arch-batch-lr-grid-e1.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm array ${job_id} with ${EXPECTED_ARRAY_TASKS} tasks and concurrency ${ARRAY_CONCURRENCY}"
echo "Run directory: ${run_dir}"
