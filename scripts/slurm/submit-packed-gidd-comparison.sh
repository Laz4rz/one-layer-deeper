#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-m3-packed-gidd-comparison-$(date -u +%Y%m%d-%H%M%S)}"
eval_name="${run_name}-eval"
run_dir="${run_root}/${run_name}"
eval_dir="${run_root}/${eval_name}"
comparison_config="${COMPARISON_CONFIG:-${script_dir}/configs/m3-packed-construction-comparison.tsv}"
manifest_source="${repo_dir}/benchmark/manifests/h100_medium_m3.json"
seed=17

for required in \
    "${venv_dir}/bin/python" \
    "${comparison_config}" \
    "${manifest_source}"; do
    if [[ ! -e "${required}" ]]; then
        echo "Missing required input: ${required}" >&2
        exit 1
    fi
done
if [[ -e "${run_dir}" || -e "${eval_dir}" ]]; then
    echo "Run or evaluation directory already exists" >&2
    exit 1
fi
if [[ "$(awk -F'\t' 'NR > 1 && NF {count++} END {print count + 0}' "${comparison_config}")" -ne 4 ]]; then
    echo "Expected four comparison cells" >&2
    exit 1
fi

mkdir -p \
    "${run_dir}"/{benchmark/manifests,checkpoints,configs/runs,inputs,logs/runs,results,status/runs,submissions,wandb} \
    "${eval_dir}"/{configs,inputs,logs/runs,results,status/runs,wandb}

for script in \
    packed-gidd-comparison.sbatch \
    run-packed-gidd-comparison-worker.sh \
    log-result-to-wandb.py; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
for script in \
    packed-gidd-comparison-eval.sbatch \
    run-packed-gidd-comparison-eval-worker.sh \
    proper-eval-checkpoint.py \
    log-proper-eval-to-wandb.py; do
    cp "${script_dir}/${script}" "${eval_dir}/"
done
cp "${comparison_config}" "${run_dir}/configs/"
cp -a "${repo_dir}/benchmark" "${run_dir}/inputs/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

run_list="${run_dir}/configs/run-list.txt"
while IFS=$'\t' read -r endpoint variant depth width heads batch_size learning_rate; do
    if [[ "${endpoint}" == "endpoint" ]]; then
        continue
    fi
    case "${endpoint}" in
        p0)
            source_submission="${repo_dir}/submissions/diffusion_gidd/submission.py"
            diffusion_endpoint="masked-p0"
            time_conditioning=0
            ;;
        p1)
            source_submission="${repo_dir}/submissions/diffusion_gidd_uniform/submission.py"
            diffusion_endpoint="uniform-p1"
            time_conditioning=1
            ;;
        *)
            echo "Unknown endpoint: ${endpoint}" >&2
            exit 1
            ;;
    esac

    run_id="${endpoint}-${variant}-m3-packed-seed${seed}"
    submission_dir="${run_dir}/submissions/${run_id}"
    manifest_path="${run_dir}/benchmark/manifests/${run_id}.json"
    mkdir -p "${submission_dir}"
    cp "${source_submission}" "${submission_dir}/submission.py"
    cp "${manifest_source}" "${manifest_path}"
    sed -i \
        -e "s/^D_MODEL = 256$/D_MODEL = ${width}/" \
        -e "s/^NUM_BLOCKS = 4$/NUM_BLOCKS = ${depth}/" \
        -e "s/^NUM_HEADS = 4$/NUM_HEADS = ${heads}/" \
        -e "s/^LEARNING_RATE = 3e-4$/LEARNING_RATE = ${learning_rate}/" \
        -e "s/^WARMUP_STEPS = 30$/WARMUP_STEPS = 0/" \
        -e "s/^LR_MIN_FACTOR = 0.1$/LR_MIN_FACTOR = 1.0/" \
        -e "s/^TRAIN_BATCH_SIZE = 256$/TRAIN_BATCH_SIZE = ${batch_size}/" \
        -e "s/^EVAL_BATCH_SIZE = 256$/EVAL_BATCH_SIZE = ${batch_size}/" \
        -e "s/^        self.canvas_length = 4$/        self.canvas_length = 6/" \
        "${submission_dir}/submission.py"
    sed -i "/\"seeds\": \[/,/]/{s/74/${seed}/}" "${manifest_path}"

    grep -qx "D_MODEL = ${width}" "${submission_dir}/submission.py"
    grep -qx "NUM_BLOCKS = ${depth}" "${submission_dir}/submission.py"
    grep -qx "NUM_HEADS = ${heads}" "${submission_dir}/submission.py"
    grep -qx "LEARNING_RATE = ${learning_rate}" "${submission_dir}/submission.py"
    grep -qx "WARMUP_STEPS = 0" "${submission_dir}/submission.py"
    grep -qx "LR_MIN_FACTOR = 1.0" "${submission_dir}/submission.py"
    grep -qx "TRAIN_BATCH_SIZE = ${batch_size}" "${submission_dir}/submission.py"
    grep -qx "EVAL_BATCH_SIZE = ${batch_size}" "${submission_dir}/submission.py"
    grep -qx "        self.canvas_length = 6" "${submission_dir}/submission.py"
    grep -q "      ${seed}" "${manifest_path}"

    printf '%s\n' \
        "MANIFEST=benchmark/manifests/${run_id}.json" \
        "SUBMISSION=submissions/${run_id}/submission.py" \
        "SWEEP_NAME=m3-packed-gidd-comparison" \
        "TASK_ID=m3" \
        "VARIANT=${variant}" \
        "DIFFUSION_ENDPOINT=${diffusion_endpoint}" \
        "TRAINING_SEED=${seed}" \
        "TRAINING_BUDGET_SECONDS=600" \
        "CONSTRUCTION=condition-immediate-full-suffix" \
        "CONDITION_MAX_LENGTH=15" \
        "ANSWER_SUFFIX_ALLOWANCE=6" \
        "MODEL_LENGTH=21" \
        "LOSS_MASK=answer-plus-eos" \
        "ATTENTION=bidirectional-full-sequence" \
        "MODEL_SIZE=d${depth}-w${width}" \
        "NUM_BLOCKS=${depth}" \
        "D_MODEL=${width}" \
        "NUM_HEADS=${heads}" \
        "LEARNING_RATE=${learning_rate}" \
        "WEIGHT_DECAY=0.03" \
        "MIN_LOSS_WEIGHT=0.1" \
        "TIME_CONDITIONING=${time_conditioning}" \
        "LR_SCHEDULE=constant" \
        "WARMUP_STEPS=0" \
        "LR_MIN_FACTOR=1.0" \
        "PHYSICAL_BATCH_SIZE=${batch_size}" \
        "EFFECTIVE_BATCH_SIZE=${batch_size}" \
        "GRADIENT_ACCUMULATION_STEPS=1" \
        >"${run_dir}/configs/runs/${run_id}.env"
    printf '%s\n' "${run_id}" >>"${run_list}"
done <"${comparison_config}"

find \
    "${run_dir}/benchmark" \
    "${run_dir}/configs" \
    "${run_dir}/inputs" \
    "${run_dir}/submissions" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"
printf '%s\n' "${run_dir}" >"${eval_dir}/source-training-root.txt"

chmod +x \
    "${run_dir}/packed-gidd-comparison.sbatch" \
    "${run_dir}/run-packed-gidd-comparison-worker.sh" \
    "${run_dir}/log-result-to-wandb.py" \
    "${eval_dir}/packed-gidd-comparison-eval.sbatch" \
    "${eval_dir}/run-packed-gidd-comparison-eval-worker.sh" \
    "${eval_dir}/proper-eval-checkpoint.py" \
    "${eval_dir}/log-proper-eval-to-wandb.py"

training_job_id="$(sbatch \
    --parsable \
    --output="${run_dir}/logs/slurm-%j.out" \
    --error="${run_dir}/logs/slurm-%j.err" \
    --export="ALL,RUN_DIR=${run_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/packed-gidd-comparison.sbatch")"
printf '%s\n' "${training_job_id}" >"${run_dir}/slurm-job-id.txt"

eval_job_id="$(sbatch \
    --parsable \
    --dependency="afterok:${training_job_id}" \
    --output="${eval_dir}/logs/slurm-%j.out" \
    --error="${eval_dir}/logs/slurm-%j.err" \
    --export="ALL,RUN_DIR=${eval_dir},TRAINING_DIR=${run_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${eval_dir}/packed-gidd-comparison-eval.sbatch")"
printf '%s\n' "${eval_job_id}" >"${eval_dir}/slurm-job-id.txt"

echo "Submitted training job ${training_job_id}"
echo "Submitted dependent evaluation job ${eval_job_id}"
echo "Training run: ${run_dir}"
echo "Evaluation run: ${eval_dir}"
