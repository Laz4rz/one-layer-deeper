#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-e2-p1-cross-task-fixed-step-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
e2_dataset="${data_workdir}/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_899_t124"
e1_dataset="${data_workdir}/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
seeds=(17 31 53 97)
added_sizes=(0 600)
step_targets=(700 3000)
learning_rates=(1.291550e-3 4.641589e-4)
expected_runs=32
runs_per_array_task=8

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
for required in "${e2_dataset}/train.jsonl" "${e1_dataset}/train.jsonl"; do
    if [[ ! -f "${required}" ]]; then
        echo "Missing source artifact: ${required}" >&2
        exit 1
    fi
done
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

"${venv_dir}/bin/python" "${script_dir}/prepare-related-task-augmentation.py" \
    --base-root "${e2_dataset}" \
    --source-root "${e1_dataset}" \
    --output-root "${run_dir}/datasets" \
    --added-sizes "${added_sizes[@]}" \
    --base-task e2 \
    --source-task e1

for script in \
    e1-training-time-scaling.sbatch \
    run-e1-replicated-screen-worker.sh \
    log-result-to-wandb.py \
    prepare-related-task-augmentation.py; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${repo_dir}/benchmark/api.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/validation.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

run_list="${run_dir}/configs/run-list.txt"
for seed in "${seeds[@]}"; do
for added_size in "${added_sizes[@]}"; do
for step_target in "${step_targets[@]}"; do
for learning_rate in "${learning_rates[@]}"; do
    lr_label="${learning_rate//./p}"
    lr_label="${lr_label//-/m}"
    run_id="p1-e1add${added_size}-step${step_target}-lr${lr_label}-seed${seed}-e2"
    submission_dir="${run_dir}/submissions/${run_id}"
    manifest_path="${run_dir}/benchmark/manifests/${run_id}.json"
    augmented_root="${run_dir}/datasets/e1-add-${added_size}"
    mkdir -p "${submission_dir}"
    cp "${repo_dir}/submissions/diffusion_gidd_uniform/submission.py" \
        "${submission_dir}/submission.py"
    cp "${repo_dir}/benchmark/manifests/h100_easy_e2.json" "${manifest_path}"
    sed -i \
        -e 's/^D_MODEL = 256$/D_MODEL = 128/' \
        -e 's/^NUM_HEADS = 4$/NUM_HEADS = 2/' \
        -e "s/^LEARNING_RATE = 3e-4$/LEARNING_RATE = ${learning_rate}/" \
        -e 's/^WARMUP_STEPS = 30$/WARMUP_STEPS = 0/' \
        -e "s/^MAX_STEPS = 100_000$/MAX_STEPS = ${step_target}/" \
        -e 's/^LR_MIN_FACTOR = 0.1$/LR_MIN_FACTOR = 1.0/' \
        -e 's/^TRAIN_BATCH_SIZE = 256$/TRAIN_BATCH_SIZE = 512/' \
        "${submission_dir}/submission.py"
    sed -i \
        -e "/\"seeds\": \[/,/]/{s/74/${seed}/}" \
        -E -e 's/("total_training_time_seconds": )[0-9]+/\1600/' \
        -e "s#\"data_root\": \"data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_899_t124\"#\"data_root\": \"${augmented_root}\"#" \
        "${manifest_path}"

    grep -qx 'D_MODEL = 128' "${submission_dir}/submission.py"
    grep -qx 'NUM_BLOCKS = 4' "${submission_dir}/submission.py"
    grep -qx 'NUM_HEADS = 2' "${submission_dir}/submission.py"
    grep -qx "LEARNING_RATE = ${learning_rate}" "${submission_dir}/submission.py"
    grep -qx 'WARMUP_STEPS = 0' "${submission_dir}/submission.py"
    grep -qx "MAX_STEPS = ${step_target}" "${submission_dir}/submission.py"
    grep -qx 'LR_MIN_FACTOR = 1.0' "${submission_dir}/submission.py"
    grep -qx 'TRAIN_BATCH_SIZE = 512' "${submission_dir}/submission.py"
    grep -q "      ${seed}" "${manifest_path}"
    grep -q '"total_training_time_seconds": 600' "${manifest_path}"
    grep -Fq "\"data_root\": \"${augmented_root}\"" "${manifest_path}"

    total_unique_train_size=$((1920 + added_size))
    config_file="${run_dir}/configs/runs/${run_id}.env"
    printf '%s\n' \
        "MANIFEST=benchmark/manifests/${run_id}.json" \
        "SUBMISSION=submissions/${run_id}/submission.py" \
        "SWEEP_NAME=e2-p1-cross-task-fixed-step" \
        "TASK_ID=e2" \
        "VARIANT=e1-add-${added_size}-step-${step_target}-lr-${learning_rate}" \
        "DIFFUSION_ENDPOINT=uniform-p1" \
        "TRAINING_SEED=${seed}" \
        "TRAINING_BUDGET_SECONDS=600" \
        "COMPETITION_BUDGET=false" \
        "EXPECTED_CANVAS_LENGTH=4" \
        "BASE_E2_TRAIN_SIZE=1920" \
        "E1_ADDED_TRAIN_SIZE=${added_size}" \
        "TOTAL_UNIQUE_TRAIN_SIZE=${total_unique_train_size}" \
        "MODEL_SIZE=d4-w128" \
        "NUM_BLOCKS=4" \
        "D_MODEL=128" \
        "NUM_HEADS=2" \
        "LEARNING_RATE=${learning_rate}" \
        "LR_SCHEDULE=constant" \
        "WARMUP_STEPS=0" \
        "MAX_STEPS=${step_target}" \
        "LR_MIN_FACTOR=1.0" \
        "PHYSICAL_BATCH_SIZE=512" \
        "EFFECTIVE_BATCH_SIZE=512" \
        "GRADIENT_ACCUMULATION_STEPS=1" \
        >"${config_file}"
    printf '%s\n' "${run_id}" >>"${run_list}"
done
done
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
if [[ "$(find "${run_dir}/configs/shards" -type f -name 'array-*.txt' | wc -l)" -ne 4 ]]; then
    echo "Expected four array shards" >&2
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
    "${run_dir}/e1-training-time-scaling.sbatch" \
    "${run_dir}/run-e1-replicated-screen-worker.sh" \
    "${run_dir}/log-result-to-wandb.py" \
    "${run_dir}/prepare-related-task-augmentation.py"

job_id="$(sbatch \
    --parsable \
    --time=00:15:00 \
    --array='0-3%4' \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/e1-training-time-scaling.sbatch")"
printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm array ${job_id} with four tasks and concurrency four"
echo "Run directory: ${run_dir}"
