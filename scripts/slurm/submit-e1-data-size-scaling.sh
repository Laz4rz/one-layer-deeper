#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-e1-data-size-scaling-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
variant_config="${script_dir}/configs/e1-data-size-scaling.tsv"
source_dataset="${data_workdir}/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
seeds=(17 31 53 97)
train_sizes=(75 150 300 600)
physical_train_size=600
expected_runs=32
runs_per_array_task=8
expected_array_tasks=4
array_concurrency=4

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ ! -f "${variant_config}" ]]; then
    echo "Missing variant config: ${variant_config}" >&2
    exit 1
fi
if [[ ! -f "${source_dataset}/train.jsonl" ]]; then
    echo "Missing source E1 dataset: ${source_dataset}" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi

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

"${venv_dir}/bin/python" "${script_dir}/prepare-e1-data-subsets.py" \
    --source-root "${source_dataset}" \
    --output-root "${run_dir}/datasets" \
    --physical-train-size "${physical_train_size}" \
    --sizes "${train_sizes[@]}"

for script in \
    e1-data-size-scaling.sbatch \
    run-e1-replicated-screen-worker.sh \
    log-result-to-wandb.py \
    prepare-e1-data-subsets.py; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${variant_config}" "${run_dir}/configs/"
cp "${repo_dir}/benchmark/api.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/validation.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

run_list="${run_dir}/configs/run-list.txt"
for seed in "${seeds[@]}"; do
for train_size in "${train_sizes[@]}"; do
while IFS=$'\t' read -r endpoint variant depth width heads physical_batch effective_batch accumulation learning_rate; do
    if [[ "${endpoint}" == "endpoint" ]]; then
        continue
    fi
    case "${endpoint}" in
        p0)
            base_submission="${repo_dir}/submissions/diffusion_gidd/submission.py"
            diffusion_endpoint="masked-p0"
            ;;
        p1)
            base_submission="${repo_dir}/submissions/diffusion_gidd_uniform/submission.py"
            diffusion_endpoint="uniform-p1"
            ;;
        *)
            echo "Unknown endpoint: ${endpoint}" >&2
            exit 1
            ;;
    esac

    run_id="${endpoint}-${variant}-train${train_size}-seed${seed}-e1"
    submission_dir="${run_dir}/submissions/${run_id}"
    manifest_path="${run_dir}/benchmark/manifests/${run_id}.json"
    subset_root="${run_dir}/datasets/train-${train_size}"
    mkdir -p "${submission_dir}"
    cp "${base_submission}" "${submission_dir}/submission.py"
    cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" "${manifest_path}"
    sed -i \
        -e "s/^D_MODEL = 256$/D_MODEL = ${width}/" \
        -e "s/^NUM_BLOCKS = 4$/NUM_BLOCKS = ${depth}/" \
        -e "s/^NUM_HEADS = 4$/NUM_HEADS = ${heads}/" \
        -e "s/^LEARNING_RATE = 3e-4$/LEARNING_RATE = ${learning_rate}/" \
        -e "s/^WARMUP_STEPS = 30$/WARMUP_STEPS = 0/" \
        -e "s/^LR_MIN_FACTOR = 0.1$/LR_MIN_FACTOR = 1.0/" \
        -e "s/^TRAIN_BATCH_SIZE = 256$/TRAIN_BATCH_SIZE = ${physical_batch}/" \
        -e "s/^GRADIENT_ACCUMULATION_STEPS = 1$/GRADIENT_ACCUMULATION_STEPS = ${accumulation}/" \
        "${submission_dir}/submission.py"
    sed -i \
        -e "/\"seeds\": \[/,/]/{s/74/${seed}/}" \
        -e "s#\"data_root\": \"data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123\"#\"data_root\": \"${subset_root}\"#" \
        "${manifest_path}"

    grep -qx "D_MODEL = ${width}" "${submission_dir}/submission.py"
    grep -qx "NUM_BLOCKS = ${depth}" "${submission_dir}/submission.py"
    grep -qx "NUM_HEADS = ${heads}" "${submission_dir}/submission.py"
    grep -qx "LEARNING_RATE = ${learning_rate}" "${submission_dir}/submission.py"
    grep -qx "WARMUP_STEPS = 0" "${submission_dir}/submission.py"
    grep -qx "LR_MIN_FACTOR = 1.0" "${submission_dir}/submission.py"
    grep -qx "TRAIN_BATCH_SIZE = ${physical_batch}" "${submission_dir}/submission.py"
    grep -qx "GRADIENT_ACCUMULATION_STEPS = ${accumulation}" "${submission_dir}/submission.py"
    grep -q "      ${seed}" "${manifest_path}"
    grep -Fq "\"data_root\": \"${subset_root}\"" "${manifest_path}"

    config_file="${run_dir}/configs/runs/${run_id}.env"
    printf '%s\n' \
        "MANIFEST=benchmark/manifests/${run_id}.json" \
        "SUBMISSION=submissions/${run_id}/submission.py" \
        "SWEEP_NAME=e1-data-size-scaling" \
        "VARIANT=${variant}" \
        "DIFFUSION_ENDPOINT=${diffusion_endpoint}" \
        "TRAINING_SEED=${seed}" \
        "TRAIN_DATA_SIZE=${train_size}" \
        "PHYSICAL_TRAIN_ROWS=${physical_train_size}" \
        "TRAINING_BUDGET_SECONDS=60" \
        "MODEL_SIZE=d${depth}-w${width}" \
        "NUM_BLOCKS=${depth}" \
        "D_MODEL=${width}" \
        "NUM_HEADS=${heads}" \
        "LEARNING_RATE=${learning_rate}" \
        "LR_SCHEDULE=constant" \
        "WARMUP_STEPS=0" \
        "LR_MIN_FACTOR=1.0" \
        "PHYSICAL_BATCH_SIZE=${physical_batch}" \
        "EFFECTIVE_BATCH_SIZE=${effective_batch}" \
        "GRADIENT_ACCUMULATION_STEPS=${accumulation}" \
        >"${config_file}"
    printf '%s\n' "${run_id}" >>"${run_list}"
done <"${variant_config}"
done
done

if [[ "$(wc -l <"${run_list}")" -ne "${expected_runs}" ]]; then
    echo "Expected ${expected_runs} runs" >&2
    exit 1
fi

split \
    --lines="${runs_per_array_task}" \
    --numeric-suffixes=0 \
    --suffix-length=2 \
    --additional-suffix=.txt \
    "${run_list}" \
    "${run_dir}/configs/shards/array-"

shard_count="$(find "${run_dir}/configs/shards" -type f -name 'array-*.txt' | wc -l)"
if [[ "${shard_count}" -ne "${expected_array_tasks}" ]]; then
    echo "Expected ${expected_array_tasks} shards, found ${shard_count}" >&2
    exit 1
fi

find \
    "${run_dir}/benchmark" \
    "${run_dir}/configs" \
    "${run_dir}/datasets" \
    "${run_dir}/inputs" \
    "${run_dir}/submissions" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/e1-data-size-scaling.sbatch" \
    "${run_dir}/run-e1-replicated-screen-worker.sh" \
    "${run_dir}/log-result-to-wandb.py" \
    "${run_dir}/prepare-e1-data-subsets.py"

array_end=$((expected_array_tasks - 1))
job_id="$(sbatch \
    --parsable \
    --array="0-${array_end}%${array_concurrency}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/e1-data-size-scaling.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm array ${job_id} with ${expected_array_tasks} tasks and concurrency ${array_concurrency}"
echo "Run directory: ${run_dir}"
