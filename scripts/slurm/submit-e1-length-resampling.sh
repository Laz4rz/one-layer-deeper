#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-e1-length-resampling-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
source_dataset="${data_workdir}/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
read -r -a seeds <<<"${SEEDS:-17 31 53 97}"
read -r -a endpoints <<<"${ENDPOINTS:-p0 p1}"
read -r -a conditions <<<"${CONDITIONS:-natural mild sqrt balanced}"
physical_train_size=1536
learning_rate=1.291550e-3
variants_per_seed=$((${#endpoints[@]} * ${#conditions[@]}))
expected_runs=$((${#seeds[@]} * variants_per_seed))
if [[ "${#seeds[@]}" -lt 1 || "${#seeds[@]}" -gt 4 || "${variants_per_seed}" -lt 1 || "${variants_per_seed}" -gt 8 ]]; then
    echo "Require one to four seeds and one to eight endpoint/condition cells per seed" >&2
    exit 1
fi

if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi
mkdir -p "${run_dir}"/{benchmark/manifests,checkpoints,configs/runs,configs/shards,inputs/benchmark,inputs,logs/runs,results,status/runs,submissions,wandb}
"${venv_dir}/bin/python" "${script_dir}/prepare-e1-length-resampling.py" \
    --source-root "${source_dataset}" --output-root "${run_dir}/datasets" \
    --physical-size "${physical_train_size}"

for script in e1-length-resampling.sbatch run-e1-replicated-screen-worker.sh log-result-to-wandb.py prepare-e1-length-resampling.py; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${repo_dir}/benchmark/"{api.py,runner.py,validation.py} "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

run_list="${run_dir}/configs/run-list.txt"
for seed in "${seeds[@]}"; do
for endpoint in "${endpoints[@]}"; do
for condition in "${conditions[@]}"; do
    case "${endpoint}" in
        p0)
            base_submission="${repo_dir}/submissions/diffusion_gidd/submission.py"
            diffusion_endpoint=masked-p0
            depth=2; width=256; heads=4; batch=64
            ;;
        p1)
            base_submission="${repo_dir}/submissions/diffusion_gidd_uniform/submission.py"
            diffusion_endpoint=uniform-p1
            depth=4; width=128; heads=2; batch=512
            ;;
    esac
    run_id="${endpoint}-${condition}-seed${seed}-e1"
    submission_dir="${run_dir}/submissions/${run_id}"
    manifest_path="${run_dir}/benchmark/manifests/${run_id}.json"
    dataset_root="${run_dir}/datasets/${condition}"
    mkdir -p "${submission_dir}"
    cp "${base_submission}" "${submission_dir}/submission.py"
    cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" "${manifest_path}"
    sed -i \
        -e "s/^D_MODEL = 256$/D_MODEL = ${width}/" \
        -e "s/^NUM_BLOCKS = 4$/NUM_BLOCKS = ${depth}/" \
        -e "s/^NUM_HEADS = 4$/NUM_HEADS = ${heads}/" \
        -e "s/^LEARNING_RATE = 3e-4$/LEARNING_RATE = ${learning_rate}/" \
        -e 's/^WARMUP_STEPS = 30$/WARMUP_STEPS = 0/' \
        -e 's/^LR_MIN_FACTOR = 0.1$/LR_MIN_FACTOR = 1.0/' \
        -e "s/^TRAIN_BATCH_SIZE = 256$/TRAIN_BATCH_SIZE = ${batch}/" \
        "${submission_dir}/submission.py"
    if [[ "${endpoint}" == p0 ]]; then
        sed -i 's/self.sigma_map(torch.zeros_like(sigma))/self.sigma_map(sigma)/' "${submission_dir}/submission.py"
    fi
    sed -i \
        -e "/\"seeds\": \[/,/]/{s/74/${seed}/}" \
        -e "s#\"data_root\": \"data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123\"#\"data_root\": \"${dataset_root}\"#" \
        "${manifest_path}"
    grep -qx "D_MODEL = ${width}" "${submission_dir}/submission.py"
    grep -qx "NUM_BLOCKS = ${depth}" "${submission_dir}/submission.py"
    grep -qx "TRAIN_BATCH_SIZE = ${batch}" "${submission_dir}/submission.py"
    grep -q 'condition = F.silu(self.sigma_map(sigma))' "${submission_dir}/submission.py"
    grep -Fq "\"data_root\": \"${dataset_root}\"" "${manifest_path}"

    counts="$(jq -r '[.target_length_counts["1"],.target_length_counts["2"],.target_length_counts["3"]]|@tsv' "${dataset_root}/resampling.json")"
    IFS=$'\t' read -r length1_rows length2_rows length3_rows <<<"${counts}"
    printf '%s\n' \
        "MANIFEST=benchmark/manifests/${run_id}.json" \
        "SUBMISSION=submissions/${run_id}/submission.py" \
        "SWEEP_NAME=e1-length-resampling" \
        "VARIANT=${condition}" \
        "LENGTH_RESAMPLING=${condition}" \
        "DIFFUSION_ENDPOINT=${diffusion_endpoint}" \
        "TRAINING_SEED=${seed}" \
        "TRAINING_BUDGET_SECONDS=60" \
        "COMPETITION_BUDGET=true" \
        "PHYSICAL_TRAIN_SIZE=${physical_train_size}" \
        "UNIQUE_TRAIN_SIZE=600" \
        "LENGTH1_PHYSICAL_ROWS=${length1_rows}" \
        "LENGTH2_PHYSICAL_ROWS=${length2_rows}" \
        "LENGTH3_PHYSICAL_ROWS=${length3_rows}" \
        "MODEL_SIZE=d${depth}-w${width}" "NUM_BLOCKS=${depth}" "D_MODEL=${width}" "NUM_HEADS=${heads}" \
        "LEARNING_RATE=${learning_rate}" "WEIGHT_DECAY=0.03" "MIN_LOSS_WEIGHT=0.1" \
        "TIME_CONDITIONING=1" "LR_SCHEDULE=constant" "WARMUP_STEPS=0" \
        "MAX_STEPS=100000" "LR_MIN_FACTOR=1.0" \
        "PHYSICAL_BATCH_SIZE=${batch}" "EFFECTIVE_BATCH_SIZE=${batch}" "GRADIENT_ACCUMULATION_STEPS=1" \
        >"${run_dir}/configs/runs/${run_id}.env"
    printf '%s\n' "${run_id}" >>"${run_list}"
done
done
done

test "$(wc -l <"${run_list}")" -eq "${expected_runs}"
split --lines="${variants_per_seed}" --numeric-suffixes=0 --suffix-length=2 --additional-suffix=.txt "${run_list}" "${run_dir}/configs/shards/array-"
find "${run_dir}"/{benchmark,configs,datasets,inputs,submissions} -type f -print0 | sort -z | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"
chmod +x "${run_dir}/"{e1-length-resampling.sbatch,run-e1-replicated-screen-worker.sh,log-result-to-wandb.py,prepare-e1-length-resampling.py}
array_end=$((${#seeds[@]} - 1))
job_id="$(sbatch --parsable --array="0-${array_end}%4" \
    --output="${run_dir}/logs/slurm-%A_%a.out" --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/e1-length-resampling.sbatch")"
printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm array ${job_id} with four tasks and concurrency four"
echo "Run directory: ${run_dir}"
