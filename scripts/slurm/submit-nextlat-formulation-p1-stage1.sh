#!/usr/bin/env bash
# Materialize and CPU-validate by default; exact token required for Stage-1 launch.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
anchor_root="${ANCHOR_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-a1-objective-routing-p1-stage1-20260808T150000Z}"
anchor_full="${ANCHOR_FULL:-$anchor_root/submissions/objective-routing/m0-baseline-full.py}"
anchor_zero="${ANCHOR_ZERO:-$anchor_root/submissions/objective-routing/m0-baseline-zero.py}"
frozen_partition_root="${FROZEN_PARTITION_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-minimal-optimizer-p1-e1-stage1-20260808T113220Z}"
frozen_development_root="$frozen_partition_root/data/development-id"
frozen_partition_attestation="$frozen_partition_root/configs/id-partition-attestation.json"
run_name="${1:-nextlat-formulation-p1-stage1-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"
submit_stage="${SUBMIT_NEXTLAT_FORMULATION_STAGE1:-0}"
[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" ]] || { echo "missing official evaluator" >&2; exit 1; }
[[ "$(cat "$official_dir/.official-contract-commit")" == "8a3c78d6eae4047b07cd8c617c1b311f544a0e9f" ]] || { echo "official evaluator commit changed" >&2; exit 1; }
[[ "$(sha256sum "$anchor_full" | cut -d' ' -f1)" == "3b86423a391243464ab5346c73b9b0f0d7197db1c3a84eafc86fdeca05528435" ]] || { echo "legacy full anchor changed" >&2; exit 1; }
[[ "$(sha256sum "$anchor_zero" | cut -d' ' -f1)" == "297093ed2db08144c8f131a355f7e7f0675f709f16833cfd420e1e5e0d9ae4e0" ]] || { echo "legacy zero anchor changed" >&2; exit 1; }
[[ "$(cat "$anchor_root/status/objective-routing.execution-state.txt")" == "completed:passed" ]] || { echo "legacy anchor campaign incomplete" >&2; exit 1; }
sha256sum -c "$anchor_root/env/objective-routing-output-sha256.txt" >/dev/null
[[ "$(sha256sum "$frozen_partition_attestation" | cut -d' ' -f1)" == "5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7" ]] || { echo "frozen partition changed" >&2; exit 1; }
[[ "$(cat "$frozen_partition_root/status/stage1.execution-state.txt")" == "completed:passed" ]] || { echo "frozen development predecessor incomplete" >&2; exit 1; }
sha256sum -c "$frozen_partition_root/env/stage1-output-sha256.txt" >/dev/null
[[ "$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')" == "2.12.1+cu130" ]] || { echo "wrong Torch build" >&2; exit 1; }
[[ "$submit_stage" == 0 || "$submit_stage" == 1 ]] || { echo "SUBMIT_NEXTLAT_FORMULATION_STAGE1 must be 0 or 1" >&2; exit 1; }
[[ ! -e "$run_root" ]] || { echo "run root exists: $run_root" >&2; exit 1; }
mkdir -p "$run_root"/{analysis,checkpoints,configs,data/development-id,env/runs,inputs,logs/cuda-preflight,logs/runs,manifests,results/runs,scripts,status/cuda-preflight,status/runs,submissions/formulation,telemetry/components,telemetry/gpu,telemetry/optimizer,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache"
rm -f "$run_root/evaluator/data/generated"
cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$anchor_full" "$run_root/inputs/legacy-m0-full.py"
cp "$anchor_zero" "$run_root/inputs/legacy-m0-zero.py"
cp "$script_dir/configs/nextlat-formulation-p1-stage1.json" "$run_root/configs/prespecification.json"
for file in \
  generate-nextlat-formulation-p1-stage1.py \
  validate-nextlat-formulation-p1-contracts.py \
  nextlat-formulation-p1-stage1-telemetry.py \
  nextlat_formulation_telemetry.py \
  analyze-nextlat-formulation-p1-stage1.py \
  run-nextlat-formulation-p1-stage1-worker.sh \
  nextlat-formulation-p1-stage1.sbatch; do
  cp "$script_dir/$file" "$run_root/scripts/$file"
done
chmod +x "$run_root/scripts/"*.py "$run_root/scripts/"*.sh "$run_root/scripts/"*.sbatch
"$venv_dir/bin/python" "$run_root/scripts/generate-nextlat-formulation-p1-stage1.py" \
  --run-root "$run_root" --spec "$run_root/configs/prespecification.json" \
  --anchor-full "$run_root/inputs/legacy-m0-full.py" --anchor-zero "$run_root/inputs/legacy-m0-zero.py" \
  --base-manifest "$run_root/inputs/h100_easy_e1.pinned-official.json" \
  --frozen-development-root "$frozen_development_root" \
  --frozen-partition-attestation "$frozen_partition_attestation" \
  | tee "$run_root/status/formulation-generation.json"
PYTHONPATH="$run_root/evaluator" env -u LD_LIBRARY_PATH "$venv_dir/bin/python" \
  "$run_root/scripts/validate-nextlat-formulation-p1-contracts.py" check-run-root \
  --run-root "$run_root" --device cpu --output "$run_root/status/cpu-formulation-contracts.json" \
  | tee "$run_root/logs/cpu-formulation-contracts.log"
{
  echo "utc=$(date -u +%FT%TZ)"; echo "repo=$repo_dir"; echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"
  echo "torch=$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__)')"
  echo "optimizer=A1_fused_adamw"; echo "learning_rate=0.0006"; echo "betas=0.9,0.98"; echo "weight_decay=0.03"
  echo "runtime_data_root=$run_root/data/development-id"; echo "runtime_data_files=dataset_config.json,test.jsonl,train.jsonl"
  echo "development_examples=100"; echo "confirmation_files_materialized=0"; echo "ood_files_materialized=0"
  echo "requested_tasks=74"; echo "requested_pairs=37"; echo "requested_oa_cells=36"; echo "requested_gpus=8"
  echo "requested_seed=821"; echo "cpu_preflight_sources=74"; echo "cuda_preflight_sources=74"; echo "cuda_preflight_order=sequential"
  echo "latent_weight=0.1"; echo "decoder_weights=0.03,0.10"; echo "temperatures=1,2"; echo "ramp=linear_1_250"
  echo "maximum_advanced_formulations=6"; echo "maximum_selected_per_head_loss_pairing_level=3"; echo "legacy_anchor_eligible=false"
  echo "stage2_materialized=false"; echo "muon_materialized=false"; echo "confirmation_materialized=false"; echo "ood_materialized=false"; echo "hosted_submission=false"
  echo "submit_nextlat_formulation_stage1=$submit_stage"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"
{
  find "$run_root/evaluator" "$run_root/configs" "$run_root/data/development-id" "$run_root/inputs" \
    "$run_root/manifests" "$run_root/scripts" "$run_root/submissions/formulation" -type f -print0
  printf '%s\0' "$run_root/status/cpu-formulation-contracts.json"
  find "$run_root/status/.cpu-formulation-contracts.json.sources" -type f -print0
} | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/formulation.pre-submit-immutable-verify.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/stage2.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/muon.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/confirmation.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/ood.execution-state.txt"
printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
if [[ "$submit_stage" == 0 ]]; then
  printf 'prepared:not-submitted\n' > "$run_root/status/formulation.execution-state.txt"
  printf 'not-submitted\n' > "$run_root/status/formulation.slurm-job-id.submit.txt"
  echo "Prepared and CPU-validated all 74 standalone sources; no job submitted"
  echo "Run root: $run_root"; exit 0
fi
[[ "${CONFIRM_NEXTLAT_FORMULATION_STAGE1:-}" == "submit-74-paired-stage1-runs-seed821-on-8-h100s" ]] || { echo "exact Stage-1 confirmation token required" >&2; exit 1; }
submit_command=(sbatch --parsable --no-requeue \
  --output="$run_root/logs/formulation-slurm-%j.out" \
  --error="$run_root/logs/formulation-slurm-%j.err" \
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir" \
  "$run_root/scripts/nextlat-formulation-p1-stage1.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/formulation.submit-command.txt"; printf '\n' >> "$run_root/status/formulation.submit-command.txt"
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/formulation.slurm-job-id.submit.txt"
printf 'submitted:%s\n' "$job_id" > "$run_root/status/formulation.execution-state.txt"
echo "Submitted formulation Stage 1 job $job_id"; echo "Run root: $run_root"
