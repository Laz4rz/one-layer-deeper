#!/usr/bin/env bash
# Prepare/CPU-validate by default. Submission requires two explicit gates.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
data_dir="${DATA_DIR:-/fsx/mikolaj/data/one-layer-deeper/data/generated}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
base_source="${BASE_SOURCE:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-wide-p1-e1-stage0-20260808T063741Z/submissions/stage3/s3-final-l-wk10-s9-r2-nextlat-full-seed541.py}"
source_data="$data_dir/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
run_name="${1:-nextlat-optimizer-p1-wave2-stage0-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"
submit_stage0="${SUBMIT_STAGE0_WAVE2:-0}"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python" >&2; exit 1; }
[[ -f "$data_dir/.one-layer-public-v1.complete" ]] || { echo "missing dataset marker" >&2; exit 1; }
[[ -f "$source_data/train.jsonl" && -f "$source_data/dataset_config.json" ]] || { echo "missing frozen train data" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" && "$(cat "$official_dir/.official-contract-commit")" == "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f" ]] || { echo "wrong official evaluator" >&2; exit 1; }
[[ "$(sha256sum "$base_source" | cut -d' ' -f1)" == "884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f" ]] || { echo "base source hash mismatch" >&2; exit 1; }
torch_record=$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__, torch.version.git_version)')
[[ "$torch_record" == "2.12.1+cu130 7269437d655783a26cba32aa88195b741ff496aa" ]] || { echo "wrong Torch build: $torch_record" >&2; exit 1; }
[[ "$submit_stage0" == 0 || "$submit_stage0" == 1 ]] || { echo "SUBMIT_STAGE0_WAVE2 must be 0 or 1" >&2; exit 1; }
[[ ! -e "$run_root" ]] || { echo "run root exists: $run_root" >&2; exit 1; }

reference_dir="$script_dir/reference/nextlat-optimizer-wave2"
printf '%s  %s\n' \
  3c1a2c2c623cdc48a3bc48f6503f6fb91ea0964b9a0670122f888cdd763c558d "$reference_dir/ademamix-c3d73c09.py" \
  eccb8691b9faa5e64f5160575637c6211ac6edfc00442c12a9013b2637e1bd50 "$reference_dir/adamw-schedule-free-70785b53.py" \
  4f77f67a4cc346f668ac9c9c79e1c9effc1b9709dd77234db93ca7ff164b1906 "$reference_dir/soap-a1e55353.py" \
  67b5d53c8ce003b2b902ac69bce93ca19dbdef986dc5aa34345ea1a6b97ef2ba "$reference_dir/provenance.json" | sha256sum -c -

mkdir -p "$run_root"/{analysis,configs,env/runs,inputs/reference,logs/cuda-preflight,logs/runs,manifests,results/runs,scripts,status/cuda-preflight,status/runs,submissions/stage0,telemetry/gpu}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache" "$run_root/evaluator/data/generated"
runtime_data="$run_root/evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
mkdir -p "$runtime_data"
cp "$source_data/dataset_config.json" "$runtime_data/dataset_config.json"
cp "$source_data/train.jsonl" "$runtime_data/train.jsonl"
head -n 32 "$source_data/train.jsonl" > "$runtime_data/train_probe.jsonl"
cmp -s "$runtime_data/train_probe.jsonl" <(head -n 32 "$runtime_data/train.jsonl") || { echo "train probe construction failed" >&2; exit 1; }
[[ "$(find "$runtime_data" -maxdepth 1 -type f -printf '%f\n' | sort | paste -sd, -)" == "dataset_config.json,train.jsonl,train_probe.jsonl" ]] || { echo "train-only runtime isolation failed" >&2; exit 1; }

cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$base_source" "$run_root/inputs/nextlat-fixed-base.py"
cp "$script_dir/nextlat-optimizer-p1-wave2-implementations.pyfrag" "$run_root/inputs/optimizer-wave2-implementations.pyfrag"
cp "$reference_dir"/* "$run_root/inputs/reference/"
cp "$script_dir/configs/nextlat-optimizer-p1-wave2-stage0.json" "$run_root/configs/prespecification.json"
for file in generate-nextlat-optimizer-p1-wave2-stage0.py validate-nextlat-optimizer-p1-wave2-contracts.py run-nextlat-optimizer-p1-wave2-worker.sh analyze-nextlat-optimizer-p1-wave2-stage0.py nextlat-optimizer-p1-wave2-stage0.sbatch; do
  cp "$script_dir/$file" "$run_root/scripts/$file"
done
chmod +x "$run_root/scripts/"*.py "$run_root/scripts/"*.sh "$run_root/scripts/"*.sbatch

"$venv_dir/bin/python" "$run_root/scripts/generate-nextlat-optimizer-p1-wave2-stage0.py" \
  --run-root "$run_root" --spec "$run_root/configs/prespecification.json" \
  --base-source "$run_root/inputs/nextlat-fixed-base.py" \
  --implementations "$run_root/inputs/optimizer-wave2-implementations.pyfrag" \
  --base-manifest "$run_root/inputs/h100_easy_e1.pinned-official.json" \
  | tee "$run_root/status/generation.json"

PYTHONPATH="$run_root/evaluator" env -u LD_LIBRARY_PATH "$venv_dir/bin/python" \
  "$run_root/scripts/validate-nextlat-optimizer-p1-wave2-contracts.py" check-run-root \
  --run-root "$run_root" --device cpu --output "$run_root/status/cpu-optimizer-contracts.json" \
  | tee "$run_root/logs/cpu-optimizer-contracts.log"

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "repo=$repo_dir"
  echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"
  echo "torch=$torch_record"
  echo "base_source=$base_source"
  echo "base_source_sha256=$(sha256sum "$base_source" | cut -d' ' -f1)"
  echo "source_train_jsonl=$source_data/train.jsonl"
  echo "runtime_data_files=dataset_config.json,train.jsonl,train_probe.jsonl"
  echo "runtime_id_present=false"
  echo "runtime_ood_present=false"
  echo "requested_tasks=32"
  echo "requested_gpus=8"
  echo "requested_seeds=733,739"
  echo "automatic_successor_stages=false"
  echo "submit_stage0_wave2=$submit_stage0"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"
{
  find "$run_root/evaluator" "$run_root/configs" "$run_root/inputs" "$run_root/manifests" "$run_root/scripts" "$run_root/submissions/stage0" -type f -print0
  printf '%s\0' "$run_root/status/cpu-optimizer-contracts.json"
} | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/pre-submit-immutable-verify.txt"

if [[ "$submit_stage0" == 0 ]]; then
  printf 'prepared:not-submitted\n' > "$run_root/status/stage0-wave2.execution-state.txt"
  printf 'not-submitted\n' > "$run_root/status/slurm-job-id.submit.txt"
  echo "Prepared and CPU-validated 32-run train-only optimizer wave; no Slurm job submitted"
  echo "Run root: $run_root"
  exit 0
fi
[[ "${CONFIRM_STAGE0_WAVE2:-}" == "submit-32-train-only-runs-on-8-h100s" ]] || { echo "set CONFIRM_STAGE0_WAVE2=submit-32-train-only-runs-on-8-h100s" >&2; exit 1; }
submit_command=(sbatch --parsable --no-requeue --output="$run_root/logs/slurm-%j.out" --error="$run_root/logs/slurm-%j.err" --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir" "$run_root/scripts/nextlat-optimizer-p1-wave2-stage0.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/submit-command.txt"; printf '\n' >> "$run_root/status/submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/slurm-job-id.submit.txt"
printf 'submitted:%s\n' "$job_id" > "$run_root/status/stage0-wave2.execution-state.txt"
echo "Submitted train-only optimizer wave-2 Stage 0 job $job_id"
echo "Run root: $run_root"
