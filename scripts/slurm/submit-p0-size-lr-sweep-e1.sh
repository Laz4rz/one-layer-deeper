#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_name="${1:-p0-size-lr-sweep-e1-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"
matrix="${script_dir}/configs/p0-size-lr-sweep-e1.tsv"

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi

mkdir -p \
    "${run_dir}/benchmark/manifests" \
    "${run_dir}/checkpoints" \
    "${run_dir}/configs" \
    "${run_dir}/inputs/benchmark" \
    "${run_dir}/inputs" \
    "${run_dir}/logs" \
    "${run_dir}/results" \
    "${run_dir}/status" \
    "${run_dir}/submissions" \
    "${run_dir}/wandb"

cp "${script_dir}/p0-size-lr-sweep-e1.sbatch" "${run_dir}/"
cp "${script_dir}/run-baseline-worker.sh" "${run_dir}/"
cp "${script_dir}/log-result-to-wandb.py" "${run_dir}/"
cp "${matrix}" "${run_dir}/configs/"
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" \
    "${run_dir}/benchmark/manifests/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"

run_list="${run_dir}/configs/p0-size-lr-sweep-e1.txt"
while IFS=$'\t' read -r run_id model_size num_blocks d_model num_heads \
    model_parameters learning_rate; do
    if [[ -z "${run_id}" || "${run_id}" == \#* ]]; then
        continue
    fi

    submission_dir="${run_dir}/submissions/${run_id}"
    mkdir -p "${submission_dir}"
    cp "${repo_dir}/submissions/diffusion_gidd/submission.py" \
        "${submission_dir}/submission.py"
    sed -i \
        -e "s/^D_MODEL = 256$/D_MODEL = ${d_model}/" \
        -e "s/^NUM_BLOCKS = 4$/NUM_BLOCKS = ${num_blocks}/" \
        -e "s/^NUM_HEADS = 4$/NUM_HEADS = ${num_heads}/" \
        -e "s/^LEARNING_RATE = 3e-4$/LEARNING_RATE = ${learning_rate}/" \
        -e "s/^WARMUP_STEPS = 30$/WARMUP_STEPS = 0/" \
        -e "s/^LR_MIN_FACTOR = 0.1$/LR_MIN_FACTOR = 1.0/" \
        "${submission_dir}/submission.py"

    grep -qx "D_MODEL = ${d_model}" "${submission_dir}/submission.py"
    grep -qx "NUM_BLOCKS = ${num_blocks}" "${submission_dir}/submission.py"
    grep -qx "NUM_HEADS = ${num_heads}" "${submission_dir}/submission.py"
    grep -qx "LEARNING_RATE = ${learning_rate}" "${submission_dir}/submission.py"
    grep -qx "WARMUP_STEPS = 0" "${submission_dir}/submission.py"
    grep -qx "LR_MIN_FACTOR = 1.0" "${submission_dir}/submission.py"

    config_file="${run_dir}/configs/${run_id}.env"
    printf '%s\n' \
        "MANIFEST=benchmark/manifests/h100_easy_e1.json" \
        "SUBMISSION=submissions/${run_id}/submission.py" \
        "SWEEP_NAME=p0-size-lr-e1" \
        "MODEL_SIZE=${model_size}" \
        "NUM_BLOCKS=${num_blocks}" \
        "D_MODEL=${d_model}" \
        "NUM_HEADS=${num_heads}" \
        "MODEL_PARAMETERS=${model_parameters}" \
        "LEARNING_RATE=${learning_rate}" \
        "LR_SCHEDULE=constant" \
        >"${config_file}"
    printf '%s\n' "${run_id}" >>"${run_list}"
done <"${matrix}"

if [[ "$(wc -l <"${run_list}")" -ne 15 ]]; then
    echo "Expected 15 sweep runs" >&2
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
    "${run_dir}/log-result-to-wandb.py" \
    "${run_dir}/p0-size-lr-sweep-e1.sbatch" \
    "${run_dir}/run-baseline-worker.sh"

job_id="$(sbatch \
    --parsable \
    --output="${run_dir}/logs/slurm-%j.out" \
    --error="${run_dir}/logs/slurm-%j.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir}" \
    "${run_dir}/p0-size-lr-sweep-e1.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm job ${job_id}"
echo "Run directory: ${run_dir}"
