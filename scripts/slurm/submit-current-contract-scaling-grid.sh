#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-current-contract-scaling-grid-$(date -u +%Y%m%d-%H%M%S)}"
eval_name="${run_name}-eval"
run_dir="${run_root}/${run_name}"
eval_dir="${run_root}/${eval_name}"
grid_config="${script_dir}/configs/current-contract-scaling-grid.env"

for required in \
    "${venv_dir}/bin/python" \
    "${repo_dir}/benchmark/manifests/h100_easy_e1.json" \
    "${repo_dir}/benchmark/manifests/h100_easy_e3.json" \
    "${repo_dir}/submissions/diffusion_gidd/submission.py" \
    "${repo_dir}/submissions/diffusion_gidd_uniform/submission.py" \
    "${grid_config}"; do
    if [[ ! -e "${required}" ]]; then
        echo "Missing required input: ${required}" >&2
        exit 1
    fi
done
if [[ -e "${run_dir}" || -e "${eval_dir}" ]]; then
    echo "Run or evaluation directory already exists" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "${grid_config}"

architectures=()
for depth in ${DEPTHS}; do
    for width in ${WIDTHS}; do
        architectures+=("${depth}:${width}")
    done
done
for architecture in ${TAIL_ARCHITECTURES}; do
    architectures+=("${architecture}")
done
if [[ "${#architectures[@]}" -ne 17 ]]; then
    echo "Expected seventeen architectures, found ${#architectures[@]}" >&2
    exit 1
fi

mkdir -p \
    "${run_dir}"/{benchmark/manifests,checkpoints,configs/runs,configs/shards,inputs,logs/runs,results,status/runs,submissions,wandb} \
    "${eval_dir}"/{configs,inputs,logs/runs,results,status/runs,wandb}

for script in \
    current-contract-scaling-grid.sbatch \
    run-current-contract-scaling-worker.sh \
    log-result-to-wandb.py; do
    cp "${script_dir}/${script}" "${run_dir}/${script}"
done
for script in \
    current-contract-scaling-grid-eval.sbatch \
    run-current-contract-scaling-eval-worker.sh \
    proper-eval-checkpoint.py \
    log-proper-eval-to-wandb.py; do
    cp "${script_dir}/${script}" "${eval_dir}/${script}"
done
cp "${grid_config}" "${run_dir}/configs/"
cp "${grid_config}" "${eval_dir}/configs/"
cp -a "${repo_dir}/benchmark" "${run_dir}/inputs/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"
printf '%s\n' "${run_dir}" >"${eval_dir}/source-training-root.txt"

for task in ${TASKS}; do
    for seed in ${SEEDS}; do
        manifest_path="${run_dir}/benchmark/manifests/${task}-seed${seed}.json"
        cp "${repo_dir}/benchmark/manifests/h100_easy_${task}.json" \
            "${manifest_path}"
        sed -i "/\"seeds\": \[/,/\]/{s/74/${seed}/}" "${manifest_path}"
        grep -q "      ${seed}" "${manifest_path}"
        grep -q '"total_training_time_seconds": 60' "${manifest_path}"
    done
done

run_list="${run_dir}/configs/run-list.txt"
for task in ${TASKS}; do
    case "${task}" in
        e1)
            canvas_length=4
            condition_model_max_length=13
            ;;
        e3)
            canvas_length=5
            condition_model_max_length=13
            ;;
        *)
            echo "Unsupported task: ${task}" >&2
            exit 1
            ;;
    esac
    for seed in ${SEEDS}; do
        for architecture in "${architectures[@]}"; do
            depth="${architecture%%:*}"
            width="${architecture##*:}"
            heads=$((width / 64))
            lr_index=0
            for learning_rate in ${LEARNING_RATES}; do
                for endpoint in p0 p1; do
                    case "${endpoint}" in
                        p0)
                            source_submission="${repo_dir}/submissions/diffusion_gidd/submission.py"
                            diffusion_endpoint="masked-p0"
                            physical_batch=64
                            ;;
                        p1)
                            source_submission="${repo_dir}/submissions/diffusion_gidd_uniform/submission.py"
                            diffusion_endpoint="uniform-p1"
                            physical_batch=512
                            ;;
                    esac

                    printf -v run_id \
                        '%s-%s-d%d-w%d-lr%02d-s%d' \
                        "${endpoint}" "${task}" "${depth}" "${width}" \
                        "${lr_index}" "${seed}"
                    submission_dir="${run_dir}/submissions/${run_id}"
                    mkdir -p "${submission_dir}"
                    cp "${source_submission}" "${submission_dir}/submission.py"
                    sed -i \
                        -e "s/^D_MODEL = 256$/D_MODEL = ${width}/" \
                        -e "s/^NUM_BLOCKS = 4$/NUM_BLOCKS = ${depth}/" \
                        -e "s/^NUM_HEADS = 4$/NUM_HEADS = ${heads}/" \
                        -e "s/^LEARNING_RATE = 3e-4$/LEARNING_RATE = ${learning_rate}/" \
                        -e 's/^WARMUP_STEPS = 30$/WARMUP_STEPS = 0/' \
                        -e 's/^MAX_STEPS = 100_000$/MAX_STEPS = 100000/' \
                        -e 's/^LR_MIN_FACTOR = 0.1$/LR_MIN_FACTOR = 1.0/' \
                        -e "s/^TRAIN_BATCH_SIZE = 256$/TRAIN_BATCH_SIZE = ${physical_batch}/" \
                        -e "s/^        self.canvas_length = 4$/        self.canvas_length = ${canvas_length}/" \
                        "${submission_dir}/submission.py"
                    if [[ "${endpoint}" == "p0" ]]; then
                        sed -i \
                            's/self.sigma_map(torch.zeros_like(sigma))/self.sigma_map(sigma)/' \
                            "${submission_dir}/submission.py"
                    fi

                    grep -qx "D_MODEL = ${width}" "${submission_dir}/submission.py"
                    grep -qx "NUM_BLOCKS = ${depth}" "${submission_dir}/submission.py"
                    grep -qx "NUM_HEADS = ${heads}" "${submission_dir}/submission.py"
                    grep -qx "LEARNING_RATE = ${learning_rate}" \
                        "${submission_dir}/submission.py"
                    grep -qx 'WARMUP_STEPS = 0' "${submission_dir}/submission.py"
                    grep -qx 'MAX_STEPS = 100000' "${submission_dir}/submission.py"
                    grep -qx 'LR_MIN_FACTOR = 1.0' "${submission_dir}/submission.py"
                    grep -qx "TRAIN_BATCH_SIZE = ${physical_batch}" \
                        "${submission_dir}/submission.py"
                    grep -q 'condition = F.silu(self.sigma_map(sigma))' \
                        "${submission_dir}/submission.py"
                    grep -q 'loss_mask = generation_mask.clone()' \
                        "${submission_dir}/submission.py"
                    grep -q 'logits\[..., :ANSWER_TOKEN_START\] = -torch.inf' \
                        "${submission_dir}/submission.py"
                    if grep -q 'nn.init.zeros_(self.linear' \
                        "${submission_dir}/submission.py"; then
                        echo "Zero output projection in ${run_id}" >&2
                        exit 1
                    fi

                    model_length=$((condition_model_max_length + canvas_length))
                    printf '%s\n' \
                        "MANIFEST=benchmark/manifests/${task}-seed${seed}.json" \
                        "SUBMISSION=submissions/${run_id}/submission.py" \
                        "SWEEP_NAME=current-contract-scaling-grid" \
                        "TASK_ID=${task}" \
                        "DIFFUSION_ENDPOINT=${diffusion_endpoint}" \
                        "TRAINING_SEED=${seed}" \
                        "TRAINING_BUDGET_SECONDS=60" \
                        "COMPETITION_BUDGET=true" \
                        "CONSTRUCTION=condition-immediate-full-suffix" \
                        "LOSS_MASK=full-answer-eos-pad-canvas" \
                        "CLEAN_OUTPUT_SUPPORT=answer-digits-eos-pad" \
                        "ATTENTION=bidirectional-full-sequence" \
                        "OUTPUT_PROJECTION_INIT=pytorch-default" \
                        "CONDITION_MODEL_MAX_LENGTH=${condition_model_max_length}" \
                        "ANSWER_SUFFIX_ALLOWANCE=${canvas_length}" \
                        "MODEL_LENGTH=${model_length}" \
                        "MODEL_SIZE=d${depth}-w${width}" \
                        "NUM_BLOCKS=${depth}" \
                        "D_MODEL=${width}" \
                        "NUM_HEADS=${heads}" \
                        "LEARNING_RATE=${learning_rate}" \
                        "LEARNING_RATE_INDEX=${lr_index}" \
                        "WEIGHT_DECAY=0.03" \
                        "MIN_LOSS_WEIGHT=0.1" \
                        "TIME_CONDITIONING=1" \
                        "LR_SCHEDULE=constant" \
                        "WARMUP_STEPS=0" \
                        "MAX_STEPS=100000" \
                        "LR_MIN_FACTOR=1.0" \
                        "PHYSICAL_BATCH_SIZE=${physical_batch}" \
                        "EFFECTIVE_BATCH_SIZE=${physical_batch}" \
                        "GRADIENT_ACCUMULATION_STEPS=1" \
                        >"${run_dir}/configs/runs/${run_id}.env"
                    printf '%s\n' "${run_id}" >>"${run_list}"
                done
                lr_index=$((lr_index + 1))
            done
        done
    done
done

if [[ "$(wc -l <"${run_list}")" -ne "${EXPECTED_RUNS}" ]]; then
    echo "Expected ${EXPECTED_RUNS} runs" >&2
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
    echo "Expected ${EXPECTED_ARRAY_TASKS} shards, found ${shard_count}" >&2
    exit 1
fi
for shard in "${run_dir}"/configs/shards/array-*.txt; do
    shard_lines="$(wc -l <"${shard}")"
    if [[ "${shard}" == *array-127.txt ]]; then
        expected_lines=4
    else
        expected_lines=8
    fi
    if [[ "${shard_lines}" -ne "${expected_lines}" ]]; then
        echo "Unexpected shard size ${shard_lines}: ${shard}" >&2
        exit 1
    fi
done

find \
    "${run_dir}/benchmark" \
    "${run_dir}/configs" \
    "${run_dir}/inputs" \
    "${run_dir}/submissions" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/current-contract-scaling-grid.sbatch" \
    "${run_dir}/run-current-contract-scaling-worker.sh" \
    "${run_dir}/log-result-to-wandb.py" \
    "${eval_dir}/current-contract-scaling-grid-eval.sbatch" \
    "${eval_dir}/run-current-contract-scaling-eval-worker.sh" \
    "${eval_dir}/proper-eval-checkpoint.py" \
    "${eval_dir}/log-proper-eval-to-wandb.py"

find \
    "${eval_dir}/configs" \
    "${eval_dir}/inputs" \
    "${eval_dir}" -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${eval_dir}/SHA256SUMS"

if [[ "${PREPARE_ONLY:-0}" == "1" ]]; then
    echo "Prepared training root without submission: ${run_dir}"
    echo "Prepared evaluation root without submission: ${eval_dir}"
    exit 0
fi

array_end=$((EXPECTED_ARRAY_TASKS - 1))
training_job_id="$(sbatch \
    --parsable \
    --array="0-${array_end}%${ARRAY_CONCURRENCY}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/current-contract-scaling-grid.sbatch")"
printf '%s\n' "${training_job_id}" >"${run_dir}/slurm-job-id.txt"

evaluation_job_id="$(sbatch \
    --parsable \
    --dependency="afterok:${training_job_id}" \
    --array="0-${array_end}%${ARRAY_CONCURRENCY}" \
    --output="${eval_dir}/logs/slurm-%A_%a.out" \
    --error="${eval_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${eval_dir},TRAINING_DIR=${run_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${eval_dir}/current-contract-scaling-grid-eval.sbatch")"
printf '%s\n' "${evaluation_job_id}" >"${eval_dir}/slurm-job-id.txt"

echo "Submitted training array ${training_job_id}"
echo "Submitted dependent evaluation array ${evaluation_job_id}"
echo "Training root: ${run_dir}"
echo "Evaluation root: ${eval_dir}"
