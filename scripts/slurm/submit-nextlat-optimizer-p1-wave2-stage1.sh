#!/usr/bin/env bash
# Materialize by default. Submission additionally requires the exact 72-run token.
# This launcher contains no confirmation, OOD, hosted, or successor command.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
base_source="${BASE_SOURCE:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-wide-p1-e1-stage0-20260808T063741Z/submissions/stage3/s3-final-l-wk10-s9-r2-nextlat-full-seed541.py}"
wave2_stage0_root="${WAVE2_STAGE0_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-optimizer-p1-wave2-stage0-20260808T125500Z}"
wave1_stage0_root="${WAVE1_STAGE0_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-minimal-optimizer-p1-e1-stage0-20260808T111004Z-retry1}"
frozen_partition_root="${FROZEN_PARTITION_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-minimal-optimizer-p1-e1-stage1-20260808T113220Z}"
failed_soap_campaign_root="${FAILED_SOAP_CAMPAIGN_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-optimizer-p1-wave2-stage1-20260808T140500Z}"
wave2_summary="$wave2_stage0_root/analysis/stage0-wave2-operational-summary.json"
wave1_summary="$wave1_stage0_root/analysis/stage0-operational-summary.json"
frozen_development_root="$frozen_partition_root/data/development-id"
frozen_partition_attestation="$frozen_partition_root/configs/id-partition-attestation.json"
run_name="${1:-nextlat-optimizer-p1-wave2-stage1-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"
submit_stage="${SUBMIT_STAGE1_WAVE2:-0}"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python: $venv_dir/bin/python" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" ]] || { echo "missing pinned official evaluator" >&2; exit 1; }
[[ "$(cat "$official_dir/.official-contract-commit")" == "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f" ]] || { echo "wrong official evaluator commit" >&2; exit 1; }
[[ "$(sha256sum "$base_source" | cut -d' ' -f1)" == "884cbf62f3174b82faf5393bfefa006d410db97f7fcf5a8bc98f0bac71bbe59f" ]] || { echo "fixed p1 base source hash differs" >&2; exit 1; }
[[ "$(sha256sum "$wave2_summary" | cut -d' ' -f1)" == "0e99d81f513d07df722659fbfb3e5c2494ab569703f886fa9db959b1d3a69fcc" ]] || { echo "wave-2 operational summary hash differs" >&2; exit 1; }
[[ "$(sha256sum "$wave1_summary" | cut -d' ' -f1)" == "0d742eb6c0fb63fd04d2898bb2e1e5b377edaeab627b3bb27b2e5456c7eff5e8" ]] || { echo "A1 operational summary hash differs" >&2; exit 1; }
[[ "$(sha256sum "$frozen_partition_attestation" | cut -d' ' -f1)" == "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7" ]] || { echo "frozen ID partition attestation hash differs" >&2; exit 1; }
[[ "$(sha256sum "$failed_soap_campaign_root/configs/stage1-wave2-graph.json" | cut -d' ' -f1)" == "dc6036647be19828a1e7d4d6e8a2bdcec8a485fbde89390686172f756fd34dbd" ]] || { echo "failed SOAP campaign graph hash differs" >&2; exit 1; }
[[ "$(sha256sum "$failed_soap_campaign_root/configs/stage1-wave2-tasks.tsv" | cut -d' ' -f1)" == "7c19c1f98cf2447aff9c33a18b89a9159c8d898602ffd3212b462353a794a4a3" ]] || { echo "failed SOAP campaign task hash differs" >&2; exit 1; }
[[ "$(sha256sum "$failed_soap_campaign_root/env/immutable-sha256.txt" | cut -d' ' -f1)" == "8fd8e2e8ac509a353adfd5959455b5b272d333c3ee326f363597a68a60d2242c" ]] || { echo "failed SOAP campaign immutable hash differs" >&2; exit 1; }
[[ "$(cat "$failed_soap_campaign_root/status/stage1-wave2.execution-state.txt")" == "failed:1" ]] || { echo "SOAP exclusion campaign is not failed as prespecified" >&2; exit 1; }
[[ ! -e "$failed_soap_campaign_root/analysis/stage1-wave2-paired-selection.json" ]] || { echo "failed SOAP campaign unexpectedly has selection output" >&2; exit 1; }
[[ "$(cat "$wave2_stage0_root/status/stage0-wave2.execution-state.txt")" == "completed:passed" ]] || { echo "wave-2 Stage 0 did not complete" >&2; exit 1; }
[[ "$(cat "$frozen_partition_root/status/stage1.execution-state.txt")" == "completed:passed" ]] || { echo "frozen development predecessor did not complete" >&2; exit 1; }
sha256sum -c "$wave2_stage0_root/env/stage0-wave2-output-sha256.txt" >/dev/null
sha256sum -c "$frozen_partition_root/env/stage1-output-sha256.txt" >/dev/null
[[ "$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')" == "2.12.1+cu130" ]] || { echo "wrong Torch build" >&2; exit 1; }
[[ "$submit_stage" == 0 || "$submit_stage" == 1 ]] || { echo "SUBMIT_STAGE1_WAVE2 must be 0 or 1" >&2; exit 1; }
[[ ! -e "$run_root" ]] || { echo "run root already exists: $run_root" >&2; exit 1; }

mkdir -p "$run_root"/{analysis,checkpoints,configs,data/development-id,env/runs,inputs,logs/cuda-preflight,logs/runs,manifests,results/runs,scripts,status/cuda-preflight,status/runs,submissions/wave2-stage1,telemetry/components,telemetry/gpu,telemetry/optimizer,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache"
rm -f "$run_root/evaluator/data/generated"
cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$base_source" "$run_root/inputs/nextlat-fixed-base.py"
cp "$script_dir/nextlat-optimizer-p1-wave2-implementations.pyfrag" "$run_root/inputs/optimizer-wave2-implementations.pyfrag"
cp "$script_dir/configs/nextlat-optimizer-p1-wave2-stage1.json" "$run_root/configs/prespecification.json"
for file in \
  generate-nextlat-optimizer-p1-wave2-stage1.py \
  validate-nextlat-optimizer-p1-wave2-stage1-contracts.py \
  nextlat-optimizer-p1-wave2-stage1-telemetry.py \
  nextlat_paired_telemetry.py \
  analyze-nextlat-optimizer-p1-wave2-stage1.py \
  run-nextlat-optimizer-p1-wave2-stage1-worker.sh \
  run-nextlat-paired-worker.sh \
  nextlat-optimizer-p1-wave2-stage1.sbatch; do
  cp "$script_dir/$file" "$run_root/scripts/$file"
done
chmod +x "$run_root/scripts/"*.py "$run_root/scripts/"*.sh "$run_root/scripts/"*.sbatch

"$venv_dir/bin/python" "$run_root/scripts/generate-nextlat-optimizer-p1-wave2-stage1.py" \
  --run-root "$run_root" \
  --spec "$run_root/configs/prespecification.json" \
  --base-source "$run_root/inputs/nextlat-fixed-base.py" \
  --implementations "$run_root/inputs/optimizer-wave2-implementations.pyfrag" \
  --base-manifest "$run_root/inputs/h100_easy_e1.pinned-official.json" \
  --wave2-summary "$wave2_summary" \
  --wave1-summary "$wave1_summary" \
  --frozen-development-root "$frozen_development_root" \
  --frozen-partition-attestation "$frozen_partition_attestation" \
  --failed-soap-campaign-root "$failed_soap_campaign_root" \
  | tee "$run_root/status/stage1-wave2-generation.json"

# Import and fully step every treatment/control source in a fresh CPU process.
PYTHONPATH="$run_root/evaluator" env -u LD_LIBRARY_PATH "$venv_dir/bin/python" \
  "$run_root/scripts/validate-nextlat-optimizer-p1-wave2-stage1-contracts.py" \
  check-run-root --run-root "$run_root" --device cpu \
  --output "$run_root/status/cpu-optimizer-contracts.json" \
  | tee "$run_root/logs/cpu-optimizer-contracts.log"

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "repo=$repo_dir"
  echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"
  echo "torch=$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')"
  echo "runtime_data_root=$run_root/data/development-id"
  echo "runtime_data_files=dataset_config.json,test.jsonl,train.jsonl"
  echo "development_examples=100"
  echo "confirmation_files_materialized=0"
  echo "ood_files_materialized=0"
  echo "wave2_stage0_root=$wave2_stage0_root"
  echo "wave1_stage0_root=$wave1_stage0_root"
  echo "frozen_partition_root=$frozen_partition_root"
  echo "failed_soap_campaign_root=$failed_soap_campaign_root"
  echo "failed_soap_campaign_use=operational-exclusion-only"
  echo "partial_failed_campaign_efficacy_analyzed=false"
  echo "requested_tasks=72"
  echo "requested_pairs=36"
  echo "requested_weight_cells=18"
  echo "requested_gpus=8"
  echo "maximum_concurrent_tasks=8"
  echo "requested_seeds=757,761"
  echo "kl_weights=0.01,0.03,0.10"
  echo "maximum_advanced_cells=3"
  echo "automatic_confirmation=false"
  echo "automatic_ood=false"
  echo "hosted_submission=false"
  echo "submit_stage1_wave2=$submit_stage"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"

{
  find "$run_root/evaluator" "$run_root/configs" "$run_root/data/development-id" \
    "$run_root/inputs" "$run_root/manifests" "$run_root/scripts" \
    "$run_root/submissions/wave2-stage1" -type f -print0
  printf '%s\0' "$run_root/status/cpu-optimizer-contracts.json"
} | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/stage1-wave2.pre-submit-immutable-verify.txt"

if [[ "$submit_stage" == 0 ]]; then
  printf 'prepared:not-submitted\n' > "$run_root/status/stage1-wave2.execution-state.txt"
  printf 'not-submitted\n' > "$run_root/status/stage1-wave2.slurm-job-id.submit.txt"
  printf 'not-materialized:not-launched\n' > "$run_root/status/confirmation.execution-state.txt"
  printf 'not-materialized:not-launched\n' > "$run_root/status/ood.execution-state.txt"
  printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
  echo "Prepared and CPU-validated the 72-run paired screen; no Slurm job submitted"
  echo "Run root: $run_root"
  exit 0
fi
[[ "${CONFIRM_STAGE1_WAVE2:-}" == "submit-72-paired-runs-on-8-h100s" ]] || {
  echo "set CONFIRM_STAGE1_WAVE2=submit-72-paired-runs-on-8-h100s to submit" >&2
  exit 1
}

submit_command=(sbatch --parsable --no-requeue
  --output="$run_root/logs/stage1-wave2-slurm-%j.out"
  --error="$run_root/logs/stage1-wave2-slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir"
  "$run_root/scripts/nextlat-optimizer-p1-wave2-stage1.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/stage1-wave2.submit-command.txt"
printf '\n' >> "$run_root/status/stage1-wave2.submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/stage1-wave2.slurm-job-id.submit.txt"
printf 'submitted:%s\n' "$job_id" > "$run_root/status/stage1-wave2.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/confirmation.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/ood.execution-state.txt"
printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
echo "Submitted wave-2 paired optimizer screen job $job_id"
echo "Run root: $run_root"
