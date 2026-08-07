#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-output-init-pilot-$(date -u +%Y%m%d-%H%M%S)}"
eval_name="${run_name}-eval"
run_dir="${run_root}/${run_name}"
eval_dir="${run_root}/${eval_name}"
legacy_dir="${LEGACY_DIR:-/fsx/mikolaj/runs/one-layer-deeper/easy-packed-best-20260805-215538-eval}"
run_label="${RUN_LABEL:-random-output}"
sweep_name="${SWEEP_NAME:-output-init-pilot}"
p0_variant="${P0_VARIANT:-random-output-projection}"
p1_variant="${P1_VARIANT:-random-output-projection-answer-support}"
p1_prior_support="${P1_PRIOR_SUPPORT:-answer-digits-eos-pad}"
reference_p1_prior_support="${REFERENCE_P1_PRIOR_SUPPORT:-all-nonmask}"
p1_loss_mask="${P1_LOSS_MASK:-answer-plus-eos}"
reference_p1_loss_mask="${REFERENCE_P1_LOSS_MASK:-answer-plus-eos}"
seeds=(17 31)
tasks=(e1 e3)

for required in \
    "${venv_dir}/bin/python" \
    "${legacy_dir}/results/summary.json"; do
    if [[ ! -e "${required}" ]]; then
        echo "Missing required input: ${required}" >&2
        exit 1
    fi
done
if [[ -e "${run_dir}" || -e "${eval_dir}" ]]; then
    echo "Run or evaluation directory already exists" >&2
    exit 1
fi

mkdir -p \
    "${run_dir}"/{benchmark/manifests,checkpoints,configs/runs,configs/shards,inputs,logs/runs,results,status/runs,submissions,wandb} \
    "${eval_dir}"/{configs,inputs,logs/runs,results,status/runs,wandb}

for script in \
    easy-packed-best.sbatch \
    run-easy-packed-best-worker.sh \
    log-result-to-wandb.py; do
    cp "${script_dir}/${script}" "${run_dir}/${script}"
done
for script in \
    easy-packed-best-eval.sbatch \
    run-easy-packed-best-eval-worker.sh \
    proper-eval-checkpoint.py \
    log-proper-eval-to-wandb.py; do
    cp "${script_dir}/${script}" "${eval_dir}/${script}"
done
cp -a "${repo_dir}/benchmark" "${run_dir}/inputs/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"
cp "${legacy_dir}/results/summary.json" "${eval_dir}/inputs/legacy-summary.json"

run_list="${run_dir}/configs/run-list.txt"
for task in "${tasks[@]}"; do
    case "${task}" in
        e1)
            manifest="benchmark/manifests/h100_easy_e1.json"
            canvas_length=4
            condition_model_max_length=13
            ;;
        e3)
            manifest="benchmark/manifests/h100_easy_e3.json"
            canvas_length=5
            condition_model_max_length=13
            ;;
    esac
    manifest_source="${repo_dir}/${manifest}"
    for seed in "${seeds[@]}"; do
        for endpoint in p0 p1; do
            case "${endpoint}" in
                p0)
                    source_submission="${repo_dir}/submissions/diffusion_gidd/submission.py"
                    diffusion_endpoint="masked-p0"
                    depth=2
                    width=256
                    heads=4
                    physical_batch=64
                    variant="${p0_variant}"
                    prior_support="masked-p0"
                    reference_prior_support="masked-p0"
                    loss_mask="answer-plus-eos"
                    reference_loss_mask="answer-plus-eos"
                    ;;
                p1)
                    source_submission="${repo_dir}/submissions/diffusion_gidd_uniform/submission.py"
                    diffusion_endpoint="uniform-p1"
                    depth=4
                    width=128
                    heads=2
                    physical_batch=512
                    variant="${p1_variant}"
                    prior_support="${p1_prior_support}"
                    reference_prior_support="${reference_p1_prior_support}"
                    loss_mask="${p1_loss_mask}"
                    reference_loss_mask="${reference_p1_loss_mask}"
                    ;;
            esac

            run_id="${endpoint}-${task}-${run_label}-seed${seed}"
            submission_dir="${run_dir}/submissions/${run_id}"
            manifest_path="${run_dir}/benchmark/manifests/${run_id}.json"
            mkdir -p "${submission_dir}"
            cp "${source_submission}" "${submission_dir}/submission.py"
            cp "${manifest_source}" "${manifest_path}"
            sed -i \
                -e "s/^D_MODEL = 256$/D_MODEL = ${width}/" \
                -e "s/^NUM_BLOCKS = 4$/NUM_BLOCKS = ${depth}/" \
                -e "s/^NUM_HEADS = 4$/NUM_HEADS = ${heads}/" \
                -e "s/^LEARNING_RATE = 3e-4$/LEARNING_RATE = 1.291550e-3/" \
                -e "s/^WARMUP_STEPS = 30$/WARMUP_STEPS = 0/" \
                -e "s/^MAX_STEPS = 100_000$/MAX_STEPS = 100000/" \
                -e "s/^LR_MIN_FACTOR = 0.1$/LR_MIN_FACTOR = 1.0/" \
                -e "s/^TRAIN_BATCH_SIZE = 256$/TRAIN_BATCH_SIZE = ${physical_batch}/" \
                -e "s/^        self.canvas_length = 4$/        self.canvas_length = ${canvas_length}/" \
                "${submission_dir}/submission.py"
            if [[ "${endpoint}" == "p0" ]]; then
                sed -i \
                    's/self.sigma_map(torch.zeros_like(sigma))/self.sigma_map(sigma)/' \
                    "${submission_dir}/submission.py"
            else
                grep -q 'pi\[ANSWER_TOKEN_START : self.mask_id\] = 1.0' \
                    "${submission_dir}/submission.py"
                grep -q 'low=ANSWER_TOKEN_START' "${submission_dir}/submission.py"
                if [[ "${loss_mask}" == "full-answer-eos-pad-canvas" ]]; then
                    grep -q 'loss_mask = generation_mask.clone()' \
                        "${submission_dir}/submission.py"
                fi
            fi
            sed -i "/\"seeds\": \[/,/]/{s/74/${seed}/}" "${manifest_path}"

            if grep -q 'nn.init.zeros_(self.linear' "${submission_dir}/submission.py"; then
                echo "Final output projection is still zero initialized: ${run_id}" >&2
                exit 1
            fi
            grep -qx "D_MODEL = ${width}" "${submission_dir}/submission.py"
            grep -qx "NUM_BLOCKS = ${depth}" "${submission_dir}/submission.py"
            grep -qx "NUM_HEADS = ${heads}" "${submission_dir}/submission.py"
            grep -qx "LEARNING_RATE = 1.291550e-3" "${submission_dir}/submission.py"
            grep -qx "TRAIN_BATCH_SIZE = ${physical_batch}" "${submission_dir}/submission.py"
            grep -q 'condition = F.silu(self.sigma_map(sigma))' "${submission_dir}/submission.py"
            grep -q "      ${seed}" "${manifest_path}"
            grep -q '"total_training_time_seconds": 60' "${manifest_path}"

            model_length=$((condition_model_max_length + canvas_length))
            printf '%s\n' \
                "MANIFEST=benchmark/manifests/${run_id}.json" \
                "SUBMISSION=submissions/${run_id}/submission.py" \
                "SWEEP_NAME=${sweep_name}" \
                "TASK_ID=${task}" \
                "VARIANT=${variant}" \
                "DIFFUSION_ENDPOINT=${diffusion_endpoint}" \
                "TRAINING_SEED=${seed}" \
                "TRAINING_BUDGET_SECONDS=60" \
                "COMPETITION_BUDGET=true" \
                "OUTPUT_PROJECTION_INIT=pytorch-default" \
                "REFERENCE_EVALUATION_ROOT=${legacy_dir}" \
                "P1_PRIOR_SUPPORT=${prior_support}" \
                "REFERENCE_P1_PRIOR_SUPPORT=${reference_prior_support}" \
                "CONSTRUCTION=condition-immediate-full-suffix" \
                "CONDITION_MODEL_MAX_LENGTH=${condition_model_max_length}" \
                "ANSWER_SUFFIX_ALLOWANCE=${canvas_length}" \
                "MODEL_LENGTH=${model_length}" \
                "LOSS_MASK=${loss_mask}" \
                "REFERENCE_LOSS_MASK=${reference_loss_mask}" \
                "ATTENTION=bidirectional-full-sequence" \
                "MODEL_SIZE=d${depth}-w${width}" \
                "NUM_BLOCKS=${depth}" \
                "D_MODEL=${width}" \
                "NUM_HEADS=${heads}" \
                "LEARNING_RATE=1.291550e-3" \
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
    done
done

if [[ "$(wc -l <"${run_list}")" -ne 8 ]]; then
    echo "Expected eight pilot runs" >&2
    exit 1
fi
cp "${run_list}" "${run_dir}/configs/shards/array-00.txt"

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
    "${run_dir}/easy-packed-best.sbatch" \
    "${run_dir}/run-easy-packed-best-worker.sh" \
    "${run_dir}/log-result-to-wandb.py" \
    "${eval_dir}/easy-packed-best-eval.sbatch" \
    "${eval_dir}/run-easy-packed-best-eval-worker.sh" \
    "${eval_dir}/proper-eval-checkpoint.py" \
    "${eval_dir}/log-proper-eval-to-wandb.py"

find \
    "${eval_dir}/configs" \
    "${eval_dir}/inputs" \
    "${eval_dir}" -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${eval_dir}/SHA256SUMS"

training_job_id="$(sbatch \
    --parsable \
    --array=0-0 \
    --job-name=old-output-init \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/easy-packed-best.sbatch")"
printf '%s\n' "${training_job_id}" >"${run_dir}/slurm-job-id.txt"

eval_job_id="$(sbatch \
    --parsable \
    --dependency="afterok:${training_job_id}" \
    --array=0-0 \
    --job-name=old-output-eval \
    --output="${eval_dir}/logs/slurm-%A_%a.out" \
    --error="${eval_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${eval_dir},TRAINING_DIR=${run_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${eval_dir}/easy-packed-best-eval.sbatch")"
printf '%s\n' "${eval_job_id}" >"${eval_dir}/slurm-job-id.txt"

echo "Submitted training pilot ${training_job_id}"
echo "Submitted dependent evaluation ${eval_job_id}"
echo "Training run: ${run_dir}"
echo "Evaluation run: ${eval_dir}"
