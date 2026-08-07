#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-medium-transfer-best-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
task_config="${TASK_CONFIG:-${script_dir}/configs/medium-transfer-best-tasks.tsv}"
variant_config="${VARIANT_CONFIG:-${script_dir}/configs/medium-transfer-best-variants.tsv}"
seeds=(17 31 53 97)
expected_runs=32
expected_array_tasks=4
array_concurrency=4

for required in \
    "${venv_dir}/bin/python" \
    "${task_config}" \
    "${variant_config}" \
    "${script_dir}/validate-medium-transfer-task-contracts.py"; do
    if [[ ! -e "${required}" ]]; then
        echo "Missing required input: ${required}" >&2
        exit 1
    fi
done
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi

task_count="$(awk -F'\t' 'NR > 1 && NF {count++} END {print count + 0}' "${task_config}")"
variant_count="$(awk -F'\t' 'NR > 1 && NF {count++} END {print count + 0}' "${variant_config}")"
if [[ "${task_count}" -ne 4 || "${variant_count}" -ne 2 ]]; then
    echo "Expected four tasks and two variants" >&2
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

for script in \
    transfer-task-screen.sbatch \
    run-e1-replicated-screen-worker.sh \
    log-result-to-wandb.py \
    validate-medium-transfer-task-contracts.py; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${task_config}" "${variant_config}" "${run_dir}/configs/"
cp "${repo_dir}/benchmark/api.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/validation.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

"${venv_dir}/bin/python" "${run_dir}/validate-medium-transfer-task-contracts.py" \
    --repo-dir "${repo_dir}" \
    --data-workdir "${data_workdir}" \
    --task-config "${task_config}" \
    --output "${run_dir}/inputs/task-contract-audit.json"

run_list="${run_dir}/configs/run-list.txt"
for seed in "${seeds[@]}"; do
while IFS=$'\t' read -r task manifest_source canvas_length; do
    if [[ "${task}" == "task" ]]; then
        continue
    fi
while IFS=$'\t' read -r variant depth width heads physical_batch effective_batch accumulation learning_rate; do
    if [[ "${variant}" == "variant" ]]; then
        continue
    fi
    run_id="p1-${variant}-${task}-seed${seed}"
    submission_dir="${run_dir}/submissions/${run_id}"
    manifest_path="${run_dir}/benchmark/manifests/${run_id}.json"
    mkdir -p "${submission_dir}"
    cp "${repo_dir}/submissions/diffusion_gidd_uniform/submission.py" \
        "${submission_dir}/submission.py"
    cp "${repo_dir}/${manifest_source}" "${manifest_path}"
    sed -i \
        -e "s/^D_MODEL = 256$/D_MODEL = ${width}/" \
        -e "s/^NUM_BLOCKS = 4$/NUM_BLOCKS = ${depth}/" \
        -e "s/^NUM_HEADS = 4$/NUM_HEADS = ${heads}/" \
        -e "s/^LEARNING_RATE = 3e-4$/LEARNING_RATE = ${learning_rate}/" \
        -e "s/^WARMUP_STEPS = 30$/WARMUP_STEPS = 0/" \
        -e "s/^LR_MIN_FACTOR = 0.1$/LR_MIN_FACTOR = 1.0/" \
        -e "s/^TRAIN_BATCH_SIZE = 256$/TRAIN_BATCH_SIZE = ${physical_batch}/" \
        -e "s/^GRADIENT_ACCUMULATION_STEPS = 1$/GRADIENT_ACCUMULATION_STEPS = ${accumulation}/" \
        -e "s/^        self.canvas_length = 4$/        self.canvas_length = ${canvas_length}/" \
        "${submission_dir}/submission.py"
    sed -i \
        "/\"seeds\": \[/,/\]/{s/74/${seed}/}" \
        "${manifest_path}"

    grep -qx "D_MODEL = ${width}" "${submission_dir}/submission.py"
    grep -qx "NUM_BLOCKS = ${depth}" "${submission_dir}/submission.py"
    grep -qx "NUM_HEADS = ${heads}" "${submission_dir}/submission.py"
    grep -qx "LEARNING_RATE = ${learning_rate}" "${submission_dir}/submission.py"
    grep -qx "WARMUP_STEPS = 0" "${submission_dir}/submission.py"
    grep -qx "LR_MIN_FACTOR = 1.0" "${submission_dir}/submission.py"
    grep -qx "TRAIN_BATCH_SIZE = ${physical_batch}" "${submission_dir}/submission.py"
    grep -qx "GRADIENT_ACCUMULATION_STEPS = ${accumulation}" "${submission_dir}/submission.py"
    grep -qx "        self.canvas_length = ${canvas_length}" "${submission_dir}/submission.py"
    grep -q "      ${seed}" "${manifest_path}"

    config_file="${run_dir}/configs/runs/${run_id}.env"
    printf '%s\n' \
        "MANIFEST=benchmark/manifests/${run_id}.json" \
        "SUBMISSION=submissions/${run_id}/submission.py" \
        "SWEEP_NAME=medium-transfer-best" \
        "TASK_ID=${task}" \
        "VARIANT=${variant}" \
        "DIFFUSION_ENDPOINT=uniform-p1" \
        "TRAINING_SEED=${seed}" \
        "TRAINING_BUDGET_SECONDS=600" \
        "EXPECTED_CANVAS_LENGTH=${canvas_length}" \
        "MODEL_SIZE=d${depth}-w${width}" \
        "NUM_BLOCKS=${depth}" \
        "D_MODEL=${width}" \
        "NUM_HEADS=${heads}" \
        "LEARNING_RATE=${learning_rate}" \
        "WEIGHT_DECAY=0.03" \
        "MIN_LOSS_WEIGHT=0.1" \
        "TIME_CONDITIONING=1" \
        "LR_SCHEDULE=constant" \
        "WARMUP_STEPS=0" \
        "LR_MIN_FACTOR=1.0" \
        "PHYSICAL_BATCH_SIZE=${physical_batch}" \
        "EFFECTIVE_BATCH_SIZE=${effective_batch}" \
        "GRADIENT_ACCUMULATION_STEPS=${accumulation}" \
        >"${config_file}"
    printf '%s\n' "${run_id}" >>"${run_list}"
done <"${variant_config}"
done <"${task_config}"
done

if [[ "$(wc -l <"${run_list}")" -ne "${expected_runs}" ]]; then
    echo "Expected ${expected_runs} runs" >&2
    exit 1
fi

split \
    --lines=8 \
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
    "${run_dir}/inputs" \
    "${run_dir}/submissions" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/transfer-task-screen.sbatch" \
    "${run_dir}/run-e1-replicated-screen-worker.sh" \
    "${run_dir}/log-result-to-wandb.py"

job_id="$(sbatch \
    --parsable \
    --array="0-3%${array_concurrency}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/transfer-task-screen.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm array ${job_id} with four tasks and concurrency four"
echo "Run directory: ${run_dir}"
