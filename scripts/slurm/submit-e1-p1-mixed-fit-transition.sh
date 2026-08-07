#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-e1-p1-mixed-fit-transition-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
e1_dataset="${data_workdir}/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
e2_dataset="${data_workdir}/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_899_t124"
seeds=(17 31 53 97)
depth="${DEPTH:-4}"
width="${WIDTH:-128}"
heads=$((width / 64))
read -r -a step_targets <<<"${STEP_TARGETS:-600 1000 1800 3000}"
read -r -a learning_rates <<<"${LEARNING_RATES:-1.291550e-3 4.641589e-4}"
runs_per_array_task=$((${#step_targets[@]} * ${#learning_rates[@]}))
expected_runs=$((${#seeds[@]} * runs_per_array_task))

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
for required in "${e1_dataset}/train.jsonl" "${e2_dataset}/train.jsonl"; do
    if [[ ! -f "${required}" ]]; then
        echo "Missing source artifact: ${required}" >&2
        exit 1
    fi
done
if [[ "${runs_per_array_task}" -lt 1 || "${runs_per_array_task}" -gt 8 ]]; then
    echo "The per-seed grid needs ${runs_per_array_task} GPUs; at most eight are available" >&2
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

"${venv_dir}/bin/python" "${script_dir}/prepare-e1-cross-task-augmentation.py" \
    --e1-root "${e1_dataset}" \
    --e2-root "${e2_dataset}" \
    --output-root "${run_dir}/datasets" \
    --added-sizes 1800 \
    --physical-train-size 2400

for script in \
    e1-training-time-scaling.sbatch \
    run-e1-replicated-screen-worker.sh \
    log-result-to-wandb.py \
    prepare-e1-cross-task-augmentation.py; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${repo_dir}/benchmark/api.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/validation.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

run_list="${run_dir}/configs/run-list.txt"
for seed in "${seeds[@]}"; do
for step_target in "${step_targets[@]}"; do
for learning_rate in "${learning_rates[@]}"; do
    lr_label="${learning_rate//./p}"
    lr_label="${lr_label//-/m}"
    run_id="p1-d${depth}-w${width}-mixed-step${step_target}-lr${lr_label}-seed${seed}-e1"
    submission_dir="${run_dir}/submissions/${run_id}"
    manifest_path="${run_dir}/benchmark/manifests/${run_id}.json"
    augmented_root="${run_dir}/datasets/e2-add-1800"
    mkdir -p "${submission_dir}"
    cp "${repo_dir}/submissions/diffusion_gidd_uniform/submission.py" \
        "${submission_dir}/submission.py"
    cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" "${manifest_path}"
    sed -i \
        -e "s/^D_MODEL = 256$/D_MODEL = ${width}/" \
        -e "s/^NUM_BLOCKS = 4$/NUM_BLOCKS = ${depth}/" \
        -e "s/^NUM_HEADS = 4$/NUM_HEADS = ${heads}/" \
        -e "s/^LEARNING_RATE = 3e-4$/LEARNING_RATE = ${learning_rate}/" \
        -e 's/^WARMUP_STEPS = 30$/WARMUP_STEPS = 0/' \
        -e "s/^MAX_STEPS = 100_000$/MAX_STEPS = ${step_target}/" \
        -e 's/^LR_MIN_FACTOR = 0.1$/LR_MIN_FACTOR = 1.0/' \
        -e 's/^TRAIN_BATCH_SIZE = 256$/TRAIN_BATCH_SIZE = 512/' \
        "${submission_dir}/submission.py"
    sed -i \
        -e "/\"seeds\": \[/,/\]/{s/74/${seed}/}" \
        -E -e 's/("total_training_time_seconds": )[0-9]+/\1600/' \
        -e "s#\"data_root\": \"data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123\"#\"data_root\": \"${augmented_root}\"#" \
        "${manifest_path}"

    grep -qx "D_MODEL = ${width}" "${submission_dir}/submission.py"
    grep -qx "NUM_BLOCKS = ${depth}" "${submission_dir}/submission.py"
    grep -qx "NUM_HEADS = ${heads}" "${submission_dir}/submission.py"
    grep -qx "LEARNING_RATE = ${learning_rate}" "${submission_dir}/submission.py"
    grep -qx 'WARMUP_STEPS = 0' "${submission_dir}/submission.py"
    grep -qx "MAX_STEPS = ${step_target}" "${submission_dir}/submission.py"
    grep -qx 'LR_MIN_FACTOR = 1.0' "${submission_dir}/submission.py"
    grep -qx 'TRAIN_BATCH_SIZE = 512' "${submission_dir}/submission.py"
    grep -q "      ${seed}" "${manifest_path}"
    grep -q '"total_training_time_seconds": 600' "${manifest_path}"
    grep -Fq "\"data_root\": \"${augmented_root}\"" "${manifest_path}"

    config_file="${run_dir}/configs/runs/${run_id}.env"
    printf '%s\n' \
        "MANIFEST=benchmark/manifests/${run_id}.json" \
        "SUBMISSION=submissions/${run_id}/submission.py" \
        "SWEEP_NAME=e1-p1-mixed-fit-transition" \
        "TASK_ID=e1" \
        "VARIANT=mixed-step-${step_target}-lr-${learning_rate}" \
        "DIFFUSION_ENDPOINT=uniform-p1" \
        "TRAINING_SEED=${seed}" \
        "TRAINING_BUDGET_SECONDS=600" \
        "COMPETITION_BUDGET=false" \
        "EXPECTED_CANVAS_LENGTH=4" \
        "BASE_E1_TRAIN_SIZE=600" \
        "E2_ADDED_TRAIN_SIZE=1800" \
        "TOTAL_UNIQUE_TRAIN_SIZE=2400" \
        "PHYSICAL_TRAIN_SIZE=2400" \
        "MODEL_SIZE=d${depth}-w${width}" \
        "NUM_BLOCKS=${depth}" \
        "D_MODEL=${width}" \
        "NUM_HEADS=${heads}" \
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
    "${run_dir}/prepare-e1-cross-task-augmentation.py"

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
