#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-e1-p1-support-source-isolation-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
data_base="${data_workdir}/data/generated"
e1_dataset="${data_base}/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
e2_dataset="${data_base}/squaring_mod_new11_easy_bidirectional_fixed_n_899_t124"
e3_dataset="${data_base}/squaring_mod_new11_easy_bidirectional_fixed_t_b1011_t2"
e5_dataset="${data_base}/squaring_mod_new11_easy_bidirectional_variable_b1011_t123"
seeds=(17 31 53 97)
variants=(e3-narrow:1000 e3-narrow:1800 e5-narrow:1000 e5-narrow:1800 broad-quarter-e1:1000 broad-quarter-e1:1800)
learning_rate=4.641589e-4
expected_runs=24

if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi
mkdir -p "${run_dir}"/{benchmark/manifests,checkpoints,configs/runs,configs/shards,inputs/benchmark,inputs,logs/runs,results,status/runs,submissions,wandb}
"${venv_dir}/bin/python" "${script_dir}/prepare-e1-support-source-isolation.py" \
    --e1-root "${e1_dataset}" --e2-root "${e2_dataset}" \
    --e3-root "${e3_dataset}" --e5-root "${e5_dataset}" \
    --output-root "${run_dir}/datasets"

for script in e1-training-time-scaling.sbatch run-e1-replicated-screen-worker.sh log-result-to-wandb.py prepare-e1-support-source-isolation.py; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${repo_dir}/benchmark/"{api.py,runner.py,validation.py} "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

run_list="${run_dir}/configs/run-list.txt"
for seed in "${seeds[@]}"; do
for item in "${variants[@]}"; do
    condition="${item%%:*}"
    step_target="${item##*:}"
    case "${condition}" in
        e3-narrow) dataset_name=e3-narrow-4800; unique_size=2400 ;;
        e5-narrow) dataset_name=e5-narrow-4800; unique_size=2400 ;;
        broad-quarter-e1) dataset_name=broad-quarter-e1-4800; unique_size=4200 ;;
        *) echo "Unknown condition ${condition}" >&2; exit 1 ;;
    esac
    run_id="p1-${condition}-step${step_target}-seed${seed}-e1"
    submission_dir="${run_dir}/submissions/${run_id}"
    manifest_path="${run_dir}/benchmark/manifests/${run_id}.json"
    dataset_root="${run_dir}/datasets/${dataset_name}"
    mkdir -p "${submission_dir}"
    cp "${repo_dir}/submissions/diffusion_gidd_uniform/submission.py" "${submission_dir}/submission.py"
    cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" "${manifest_path}"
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
        -e "/\"seeds\": \[/,/\]/{s/74/${seed}/}" \
        -E -e 's/("total_training_time_seconds": )[0-9]+/\1600/' \
        -e "s#\"data_root\": \"data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123\"#\"data_root\": \"${dataset_root}\"#" \
        "${manifest_path}"
    grep -qx "MAX_STEPS = ${step_target}" "${submission_dir}/submission.py"
    grep -Fq "\"data_root\": \"${dataset_root}\"" "${manifest_path}"

    printf '%s\n' \
        "MANIFEST=benchmark/manifests/${run_id}.json" \
        "SUBMISSION=submissions/${run_id}/submission.py" \
        "SWEEP_NAME=e1-p1-support-source-isolation" \
        "TASK_ID=e1" \
        "VARIANT=${condition}-step-${step_target}" \
        "SUPPORT_CONDITION=${condition}" \
        "DIFFUSION_ENDPOINT=uniform-p1" \
        "TRAINING_SEED=${seed}" \
        "TRAINING_BUDGET_SECONDS=600" \
        "COMPETITION_BUDGET=false" \
        "EXPECTED_CANVAS_LENGTH=4" \
        "TOTAL_UNIQUE_TRAIN_SIZE=${unique_size}" \
        "PHYSICAL_TRAIN_SIZE=4800" \
        "E1_PHYSICAL_ROWS=1200" \
        "E1_PHYSICAL_FRACTION=0.25" \
        "MODEL_SIZE=d4-w128" "NUM_BLOCKS=4" "D_MODEL=128" "NUM_HEADS=2" \
        "LEARNING_RATE=${learning_rate}" "LR_SCHEDULE=constant" "WARMUP_STEPS=0" \
        "MAX_STEPS=${step_target}" "LR_MIN_FACTOR=1.0" \
        "PHYSICAL_BATCH_SIZE=512" "EFFECTIVE_BATCH_SIZE=512" "GRADIENT_ACCUMULATION_STEPS=1" \
        >"${run_dir}/configs/runs/${run_id}.env"
    printf '%s\n' "${run_id}" >>"${run_list}"
done
done

test "$(wc -l <"${run_list}")" -eq "${expected_runs}"
split --lines=6 --numeric-suffixes=0 --suffix-length=2 --additional-suffix=.txt "${run_list}" "${run_dir}/configs/shards/array-"
find "${run_dir}"/{benchmark,configs,datasets,inputs,submissions} -type f -print0 | sort -z | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"
chmod +x "${run_dir}/"{e1-training-time-scaling.sbatch,run-e1-replicated-screen-worker.sh,log-result-to-wandb.py,prepare-e1-support-source-isolation.py}
job_id="$(sbatch --parsable --time=00:15:00 --array='0-3%4' \
    --output="${run_dir}/logs/slurm-%A_%a.out" --error="${run_dir}/logs/slurm-%A_%a.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/e1-training-time-scaling.sbatch")"
printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm array ${job_id} with four tasks and concurrency four"
echo "Run directory: ${run_dir}"
