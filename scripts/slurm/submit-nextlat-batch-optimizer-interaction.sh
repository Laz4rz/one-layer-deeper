#!/usr/bin/env bash
# Prepare and CPU-validate by default; submit only behind two explicit gates.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
venv_dir="${VENV_DIR:-$repo_dir/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
base_source="${BASE_SOURCE:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-wide-p1-e1-stage0-20260808T063741Z/submissions/stage3/s3-final-l-wk10-s9-r2-nextlat-full-seed541.py}"
frozen_data="${FROZEN_DEVELOPMENT_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-optimizer-p1-wave2-stage1-soap-excluded-20260808T131000Z/data/development-id}"
run_name="${1:-nextlat-batch-optimizer-interaction-$(date -u +%Y%m%dT%H%M%SZ)}"; run_root="$run_parent/$run_name"; submit="${SUBMIT_BATCH_OPTIMIZER:-0}"
[[ -x "$venv_dir/bin/python" ]] || { echo missing-Python >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" && "$(cat "$official_dir/.official-contract-commit")" == 8a3c78d6eae4047b07cd8c617c1b311f544a0e9f ]] || { echo wrong-official >&2; exit 1; }
[[ "$(sha256sum "$base_source"|cut -d' ' -f1)" == 884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f ]] || { echo base-hash-mismatch >&2; exit 1; }
torch_record=$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__, torch.version.git_version)')
[[ "$torch_record" == '2.12.1+cu130 7269437d655783a26cba32aa88195b741ff496aa' ]] || { echo "wrong Torch: $torch_record" >&2; exit 1; }
[[ "$submit" == 0 || "$submit" == 1 ]] || exit 1; [[ ! -e "$run_root" ]] || { echo "exists: $run_root" >&2; exit 1; }
mkdir -p "$run_root"/{analysis,checkpoints,configs,data,env/runs,inputs,logs/cuda-preflight,logs/runs,manifests,results/runs,scripts,status/cuda-preflight,status/runs,submissions/batch-optimizer,telemetry/components,telemetry/gpu,telemetry/optimizer,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"; find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +; rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache" "$run_root/evaluator/data/generated"
cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$base_source" "$run_root/inputs/nextlat-fixed-base.py"; cp "$script_dir/nextlat-optimizer-p1-wave2-implementations.pyfrag" "$run_root/inputs/optimizer-implementations.pyfrag"; cp "$script_dir/configs/nextlat-batch-optimizer-interaction.json" "$run_root/configs/prespecification.json"
for file in generate-nextlat-batch-optimizer-interaction.py validate-nextlat-batch-optimizer-interaction-contracts.py run-nextlat-batch-optimizer-interaction-worker.sh run-nextlat-paired-worker.sh nextlat-batch-optimizer-interaction-telemetry.py nextlat_paired_telemetry.py analyze-nextlat-batch-optimizer-interaction.py nextlat-batch-optimizer-interaction.sbatch; do cp "$script_dir/$file" "$run_root/scripts/$file"; done
chmod +x "$run_root/scripts/"*
"$venv_dir/bin/python" "$run_root/scripts/generate-nextlat-batch-optimizer-interaction.py" --run-root "$run_root" --spec "$run_root/configs/prespecification.json" --base-source "$run_root/inputs/nextlat-fixed-base.py" --implementations "$run_root/inputs/optimizer-implementations.pyfrag" --base-manifest "$run_root/inputs/h100_easy_e1.pinned-official.json" --frozen-development-root "$frozen_data" | tee "$run_root/status/generation.json"
PYTHONPATH="$run_root/evaluator" env -u LD_LIBRARY_PATH "$venv_dir/bin/python" "$run_root/scripts/validate-nextlat-batch-optimizer-interaction-contracts.py" check-run-root --run-root "$run_root" --device cpu --output "$run_root/status/cpu-optimizer-contracts.json" | tee "$run_root/logs/cpu-optimizer-contracts.log"
{
 echo "utc=$(date -u +%FT%TZ)"; echo "repo=$repo_dir"; echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"; echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"; echo "torch=$torch_record"; echo "base_source=$base_source"; echo "base_source_sha256=$(sha256sum "$base_source"|cut -d' ' -f1)"; echo "frozen_development_root=$frozen_data"; echo runtime_data_files=dataset_config.json,test.jsonl,train.jsonl; echo runtime_confirmation_present=false; echo runtime_ood_present=false; echo requested_tasks=144; echo requested_pairs=72; echo requested_cells=36; echo requested_gpus=8; echo requested_seeds=881,883; echo requested_batches=32,64,128,256; echo automatic_successor_stages=false; echo "submit_batch_optimizer=$submit"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"
{
 find "$run_root/evaluator" "$run_root/configs" "$run_root/data" "$run_root/inputs" "$run_root/manifests" "$run_root/scripts" "$run_root/submissions" -type f -print0
 printf '%s\0' "$run_root/status/cpu-optimizer-contracts.json"
} | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/pre-submit-immutable-verify.txt"
if [[ "$submit" == 0 ]]; then printf 'prepared:not-submitted\n' > "$run_root/status/batch-optimizer.execution-state.txt"; printf 'not-submitted\n' > "$run_root/status/slurm-job-id.submit.txt"; echo "Prepared 144-run batch/optimizer screen: $run_root"; exit 0; fi
[[ "${CONFIRM_BATCH_OPTIMIZER:-}" == submit-144-development-runs-on-8-h100s ]] || { echo 'set CONFIRM_BATCH_OPTIMIZER=submit-144-development-runs-on-8-h100s' >&2; exit 1; }
command=(sbatch --parsable --no-requeue --output="$run_root/logs/slurm-%j.out" --error="$run_root/logs/slurm-%j.err" --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir" "$run_root/scripts/nextlat-batch-optimizer-interaction.sbatch")
printf '%q ' "${command[@]}" > "$run_root/status/submit-command.txt"; printf '\n' >> "$run_root/status/submit-command.txt"
job_id=$("${command[@]}"); printf '%s\n' "$job_id" > "$run_root/status/slurm-job-id.submit.txt"; printf 'submitted:%s\n' "$job_id" > "$run_root/status/batch-optimizer.execution-state.txt"; echo "Submitted $job_id"; echo "Run root: $run_root"
