#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
training_run="${TRAINING_RUN:-${run_root}/p1-arch-batch-lr-grid-e1-20260805-053951}"
paired_eval_run="${PAIRED_EVAL_RUN:-${run_root}/p1-paired-eval-grid-e1-20260805-060015}"
run_name="${1:-p1-paired-saturation-e1-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
sampling_steps="1 2 4 8 16 32 64 128"
sampling_draws=8
sampling_seed=1117403
point_budget_seconds=30

run_ids=(
    p1-d4-w256-bs512-lr07-e1
    p1-d2-w128-bs512-lr08-e1
    p1-d8-w256-bs64-lr05-e1
)
selection_labels=(
    best-strict-overfit
    best-heldout-gidd
    accuracy-loss-pareto
)

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi

mkdir -p \
    "${run_dir}/configs/runs" \
    "${run_dir}/inputs/benchmark" \
    "${run_dir}/inputs/checkpoints" \
    "${run_dir}/inputs/paired-eval" \
    "${run_dir}/inputs/submissions" \
    "${run_dir}/logs" \
    "${run_dir}/results" \
    "${run_dir}/status" \
    "${run_dir}/wandb"

for script in \
    p1-paired-step-sweep.py \
    p1-paired-eval-checkpoint.py \
    accuracy-audit-checkpoint.py \
    proper-eval-checkpoint.py \
    run-p1-paired-saturation-worker.sh \
    p1-paired-saturation-e1.sbatch; do
    cp "${script_dir}/${script}" "${run_dir}/"
done
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" \
    "${run_dir}/inputs/h100_easy_e1.json"
cp "${repo_dir}/benchmark/api.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/benchmark/validation.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

printf '%s\n' "${run_ids[@]}" >"${run_dir}/configs/run-list.txt"
for index in "${!run_ids[@]}"; do
    run_id="${run_ids[${index}]}"
    selection_label="${selection_labels[${index}]}"
    source_config="${training_run}/configs/runs/${run_id}.env"
    source_submission="${training_run}/submissions/${run_id}/submission.py"
    source_checkpoint="${training_run}/checkpoints/${run_id}/seed-74.pt"
    source_paired_eval="${paired_eval_run}/results/${run_id}.json"
    for required in \
        "${source_config}" \
        "${source_submission}" \
        "${source_checkpoint}" \
        "${source_paired_eval}"; do
        if [[ ! -f "${required}" ]]; then
            echo "Missing source artifact: ${required}" >&2
            exit 1
        fi
    done

    mkdir -p "${run_dir}/inputs/submissions/${run_id}"
    cp "${source_config}" "${run_dir}/configs/runs/${run_id}.env"
    cp "${source_submission}" \
        "${run_dir}/inputs/submissions/${run_id}/submission.py"
    cp "${source_checkpoint}" \
        "${run_dir}/inputs/checkpoints/${run_id}-seed-74.pt"
    cp "${source_paired_eval}" \
        "${run_dir}/inputs/paired-eval/${run_id}.json"
    printf '%s\n' \
        "SUBMISSION=inputs/submissions/${run_id}/submission.py" \
        "CHECKPOINT=inputs/checkpoints/${run_id}-seed-74.pt" \
        "SOURCE_PAIRED_EVAL=inputs/paired-eval/${run_id}.json" \
        "SELECTION_LABEL=${selection_label}" \
        "SAMPLING_STEPS=\"${sampling_steps}\"" \
        "SAMPLING_DRAWS=${sampling_draws}" \
        "SAMPLING_SEED=${sampling_seed}" \
        "POINT_BUDGET_SECONDS=${point_budget_seconds}" \
        >>"${run_dir}/configs/runs/${run_id}.env"
done

find \
    "${run_dir}/configs" \
    "${run_dir}/inputs" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/p1-paired-step-sweep.py" \
    "${run_dir}/accuracy-audit-checkpoint.py" \
    "${run_dir}/proper-eval-checkpoint.py" \
    "${run_dir}/run-p1-paired-saturation-worker.sh" \
    "${run_dir}/p1-paired-saturation-e1.sbatch"

job_id="$(sbatch \
    --parsable \
    --output="${run_dir}/logs/slurm-%j.out" \
    --error="${run_dir}/logs/slurm-%j.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir},WANDB_MODE=offline" \
    "${run_dir}/p1-paired-saturation-e1.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm job ${job_id}"
echo "Run directory: ${run_dir}"
