#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-e1-replicated-screen-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
variant_config="${VARIANT_CONFIG:-${script_dir}/configs/e1-replicated-screen.tsv}"
sweep_name="${SWEEP_NAME:-e1-replicated-screen}"
read -r -a seeds <<<"${SEEDS:-17 31 53 97}"
variant_count="$(awk -F'\t' 'NR > 1 && NF {count++} END {print count + 0}' "${variant_config}")"
expected_runs=$((variant_count * ${#seeds[@]}))
runs_per_array_task="${variant_count}"
expected_array_tasks="${#seeds[@]}"
array_concurrency=4

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ ! -f "${variant_config}" ]]; then
    echo "Missing variant config: ${variant_config}" >&2
    exit 1
fi
if [[ "${variant_count}" -lt 1 || "${variant_count}" -gt 8 ]]; then
    echo "The variant table must contain between one and eight runs per seed" >&2
    exit 1
fi
if [[ "${expected_array_tasks}" -lt 1 || "${expected_array_tasks}" -gt 4 ]]; then
    echo "The seed list must contain between one and four seeds" >&2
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

for script in \
    e1-replicated-screen.sbatch \
    run-e1-replicated-screen-worker.sh \
    log-result-to-wandb.py; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${variant_config}" "${run_dir}/configs/"
cp "${repo_dir}/benchmark/api.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/validation.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

run_list="${run_dir}/configs/run-list.txt"
for seed in "${seeds[@]}"; do
while IFS=$'\t' read -r endpoint variant depth width heads physical_batch effective_batch accumulation learning_rate warmup_steps lr_min_factor weight_decay min_loss_weight time_conditioning max_steps training_budget_seconds; do
    if [[ "${endpoint}" == "endpoint" ]]; then
        continue
    fi
    case "${endpoint}" in
        p0)
            base_submission="${repo_dir}/submissions/diffusion_gidd/submission.py"
            diffusion_endpoint="masked-p0"
            time_conditioning="${time_conditioning:-0}"
            ;;
        p1)
            base_submission="${repo_dir}/submissions/diffusion_gidd_uniform/submission.py"
            diffusion_endpoint="uniform-p1"
            time_conditioning="${time_conditioning:-1}"
            ;;
        *)
            echo "Unknown endpoint: ${endpoint}" >&2
            exit 1
            ;;
    esac
    weight_decay="${weight_decay:-0.03}"
    min_loss_weight="${min_loss_weight:-0.1}"
    max_steps="${max_steps:-100000}"
    training_budget_seconds="${training_budget_seconds:-60}"

        run_id="${endpoint}-${variant}-seed${seed}-e1"
        submission_dir="${run_dir}/submissions/${run_id}"
        manifest_path="${run_dir}/benchmark/manifests/${run_id}.json"
        mkdir -p "${submission_dir}"
        cp "${base_submission}" "${submission_dir}/submission.py"
        cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" "${manifest_path}"
        sed -i \
            -e "s/^D_MODEL = 256$/D_MODEL = ${width}/" \
            -e "s/^NUM_BLOCKS = 4$/NUM_BLOCKS = ${depth}/" \
            -e "s/^NUM_HEADS = 4$/NUM_HEADS = ${heads}/" \
            -e "s/^LEARNING_RATE = 3e-4$/LEARNING_RATE = ${learning_rate}/" \
            -e "s/^WEIGHT_DECAY = 0.03$/WEIGHT_DECAY = ${weight_decay}/" \
            -e "s/^MIN_LOSS_WEIGHT = 0.1$/MIN_LOSS_WEIGHT = ${min_loss_weight}/" \
            -e "s/^WARMUP_STEPS = 30$/WARMUP_STEPS = ${warmup_steps}/" \
            -e "s/^MAX_STEPS = 100_000$/MAX_STEPS = ${max_steps}/" \
            -e "s/^LR_MIN_FACTOR = 0.1$/LR_MIN_FACTOR = ${lr_min_factor}/" \
            -e "s/^TRAIN_BATCH_SIZE = 256$/TRAIN_BATCH_SIZE = ${physical_batch}/" \
            -e "s/^GRADIENT_ACCUMULATION_STEPS = 1$/GRADIENT_ACCUMULATION_STEPS = ${accumulation}/" \
            "${submission_dir}/submission.py"
        if [[ "${diffusion_endpoint}" == "masked-p0" && "${time_conditioning}" == 1 ]]; then
            sed -i \
                's/self.sigma_map(torch.zeros_like(sigma))/self.sigma_map(sigma)/' \
                "${submission_dir}/submission.py"
        elif [[ "${diffusion_endpoint}" == "uniform-p1" && "${time_conditioning}" == 0 ]]; then
            sed -i \
                's/self.sigma_map(sigma)/self.sigma_map(torch.zeros_like(sigma))/' \
                "${submission_dir}/submission.py"
        fi
        sed -i \
            -e "/\"seeds\": \[/,/]/{s/74/${seed}/}" \
            -E -e "s/(\"total_training_time_seconds\": )[0-9]+/\1${training_budget_seconds}/" \
            "${manifest_path}"

        grep -qx "D_MODEL = ${width}" "${submission_dir}/submission.py"
        grep -qx "NUM_BLOCKS = ${depth}" "${submission_dir}/submission.py"
        grep -qx "NUM_HEADS = ${heads}" "${submission_dir}/submission.py"
        grep -qx "LEARNING_RATE = ${learning_rate}" "${submission_dir}/submission.py"
        grep -qx "WEIGHT_DECAY = ${weight_decay}" "${submission_dir}/submission.py"
        grep -qx "MIN_LOSS_WEIGHT = ${min_loss_weight}" "${submission_dir}/submission.py"
        grep -qx "WARMUP_STEPS = ${warmup_steps}" "${submission_dir}/submission.py"
        grep -qx "MAX_STEPS = ${max_steps}" "${submission_dir}/submission.py"
        grep -qx "LR_MIN_FACTOR = ${lr_min_factor}" "${submission_dir}/submission.py"
        grep -qx "TRAIN_BATCH_SIZE = ${physical_batch}" "${submission_dir}/submission.py"
        grep -qx "GRADIENT_ACCUMULATION_STEPS = ${accumulation}" "${submission_dir}/submission.py"
        grep -q "      ${seed}" "${manifest_path}"
        grep -q "\"total_training_time_seconds\": ${training_budget_seconds}" "${manifest_path}"
        if [[ "${time_conditioning}" == 1 ]]; then
            grep -q 'condition = F.silu(self.sigma_map(sigma))' \
                "${submission_dir}/submission.py"
        else
            grep -q 'condition = F.silu(self.sigma_map(torch.zeros_like(sigma)))' \
                "${submission_dir}/submission.py"
        fi

        schedule="constant"
        if [[ "${warmup_steps}" -ne 0 ]]; then
            schedule="warmup${warmup_steps}-cosine"
        fi
        competition_budget=false
        if [[ "${training_budget_seconds}" -eq 60 ]]; then
            competition_budget=true
        fi
        config_file="${run_dir}/configs/runs/${run_id}.env"
        printf '%s\n' \
            "MANIFEST=benchmark/manifests/${run_id}.json" \
            "SUBMISSION=submissions/${run_id}/submission.py" \
            "SWEEP_NAME=${sweep_name}" \
            "VARIANT=${variant}" \
            "DIFFUSION_ENDPOINT=${diffusion_endpoint}" \
            "TRAINING_SEED=${seed}" \
            "TRAINING_BUDGET_SECONDS=${training_budget_seconds}" \
            "COMPETITION_BUDGET=${competition_budget}" \
            "MODEL_SIZE=d${depth}-w${width}" \
            "NUM_BLOCKS=${depth}" \
            "D_MODEL=${width}" \
            "NUM_HEADS=${heads}" \
            "LEARNING_RATE=${learning_rate}" \
            "WEIGHT_DECAY=${weight_decay}" \
            "MIN_LOSS_WEIGHT=${min_loss_weight}" \
            "TIME_CONDITIONING=${time_conditioning}" \
            "LR_SCHEDULE=${schedule}" \
            "WARMUP_STEPS=${warmup_steps}" \
            "MAX_STEPS=${max_steps}" \
            "LR_MIN_FACTOR=${lr_min_factor}" \
            "PHYSICAL_BATCH_SIZE=${physical_batch}" \
            "EFFECTIVE_BATCH_SIZE=${effective_batch}" \
            "GRADIENT_ACCUMULATION_STEPS=${accumulation}" \
            >"${config_file}"
        printf '%s\n' "${run_id}" >>"${run_list}"
done <"${variant_config}"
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
    "${run_dir}/inputs" \
    "${run_dir}/submissions" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/e1-replicated-screen.sbatch" \
    "${run_dir}/run-e1-replicated-screen-worker.sh" \
    "${run_dir}/log-result-to-wandb.py"

array_end=$((expected_array_tasks - 1))
job_id="$(sbatch \
    --parsable \
    --array="0-${array_end}%${array_concurrency}" \
    --output="${run_dir}/logs/slurm-%A_%a.out" \
    --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/e1-replicated-screen.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm array ${job_id} with ${expected_array_tasks} tasks and concurrency ${array_concurrency}"
echo "Run directory: ${run_dir}"
