#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
pdiff_dir="${PDIFF_DIR:-/admin/home/mikolaj/src/diff/PDiff}"
run_root="${RUN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_workdir="${DATA_WORKDIR:-/fsx/mikolaj/data/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
source_config="${1:-${script_dir}/configs/masked-sampler-matrix-e1.json}"
run_name="${2:-masked-sampler-matrix-e1-$(date -u +%Y%m%d-%H%M%S)}"
run_dir="${run_root}/${run_name}"

if [[ ! -x "${venv_dir}/bin/python" ]]; then
    echo "Missing prepared environment: ${venv_dir}/bin/python" >&2
    exit 1
fi
if [[ ! -f "${source_config}" ]]; then
    echo "Missing sampler matrix config: ${source_config}" >&2
    exit 1
fi
if [[ -e "${run_dir}" ]]; then
    echo "Run directory already exists: ${run_dir}" >&2
    exit 1
fi

mkdir -p \
    "${run_dir}/benchmark/manifests" \
    "${run_dir}/configs" \
    "${run_dir}/inputs/benchmark" \
    "${run_dir}/inputs/checkpoints" \
    "${run_dir}/inputs/pdiff" \
    "${run_dir}/logs" \
    "${run_dir}/results" \
    "${run_dir}/status" \
    "${run_dir}/submissions" \
    "${run_dir}/wandb"

cp "${script_dir}/masked-sampler-matrix-e1.sbatch" "${run_dir}/"
cp "${script_dir}/masked-sampler-eval.py" "${run_dir}/"
cp "${script_dir}/checkpoint-sampler-worker.sh" "${run_dir}/"
cp "${repo_dir}/benchmark/manifests/h100_easy_e1.json" \
    "${run_dir}/benchmark/manifests/"
cp "${repo_dir}/benchmark/runner.py" "${run_dir}/inputs/benchmark/"
cp "${repo_dir}/docs/experiments/experiment_journal.md" "${run_dir}/inputs/"
cp "${pdiff_dir}/src/discrete_diffusion/sampling/gidd.py" \
    "${run_dir}/inputs/pdiff/gidd.py"
git -C "${pdiff_dir}" rev-parse HEAD >"${run_dir}/inputs/pdiff/base-commit.txt"

while IFS=$'\t' read -r checkpoint_id checkpoint_path submission_path; do
    if [[ ! "${checkpoint_id}" =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
        echo "Unsafe checkpoint id: ${checkpoint_id}" >&2
        exit 1
    fi
    if [[ ! -f "${checkpoint_path}" ]]; then
        echo "Missing checkpoint: ${checkpoint_path}" >&2
        exit 1
    fi
    if [[ ! -f "${submission_path}" ]]; then
        echo "Missing submission: ${submission_path}" >&2
        exit 1
    fi
    mkdir -p "${run_dir}/submissions/${checkpoint_id}"
    cp "${checkpoint_path}" "${run_dir}/inputs/checkpoints/${checkpoint_id}.pt"
    cp "${submission_path}" \
        "${run_dir}/submissions/${checkpoint_id}/submission.py"
done < <(
    jq -r '.checkpoints[] | [.id, .checkpoint, .submission_file] | @tsv' \
        "${source_config}"
)

jq \
    '.manifest = "benchmark/manifests/h100_easy_e1.json"
    | .checkpoints |= map(
        .checkpoint = ("inputs/checkpoints/" + .id + ".pt")
        | .submission_file = ("submissions/" + .id + "/submission.py")
    )' \
    "${source_config}" \
    >"${run_dir}/configs/masked-sampler-matrix-e1.json"

jq -r \
    '.checkpoints[] as $checkpoint
    | $checkpoint.samplers[]
    | [$checkpoint.id, .]
    | @tsv' \
    "${run_dir}/configs/masked-sampler-matrix-e1.json" \
    >"${run_dir}/configs/checkpoint-sampler-work.tsv"

find \
    "${run_dir}/benchmark" \
    "${run_dir}/configs" \
    "${run_dir}/inputs" \
    "${run_dir}/submissions" \
    -type f -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${run_dir}/SHA256SUMS"

chmod +x \
    "${run_dir}/checkpoint-sampler-worker.sh" \
    "${run_dir}/masked-sampler-eval.py" \
    "${run_dir}/masked-sampler-matrix-e1.sbatch"

job_id="$(sbatch \
    --parsable \
    --output="${run_dir}/logs/slurm-%j.out" \
    --error="${run_dir}/logs/slurm-%j.err" \
    --export="ALL,RUN_DIR=${run_dir},REPO_DIR=${repo_dir},VENV_DIR=${venv_dir},DATA_WORKDIR=${data_workdir}" \
    "${run_dir}/masked-sampler-matrix-e1.sbatch")"

printf '%s\n' "${job_id}" >"${run_dir}/slurm-job-id.txt"
echo "Submitted Slurm job ${job_id}"
echo "Run directory: ${run_dir}"
