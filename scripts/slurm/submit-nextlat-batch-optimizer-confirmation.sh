#!/usr/bin/env bash
# Prepare and CPU-validate by default; submit only behind the exact eight-run gate.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_parent="${RUN_PARENT:-/fsx/mikolaj/runs/one-layer-deeper}"
venv_dir="${VENV_DIR:-$repo_dir/.venv}"
official_dir="${OFFICIAL_DIR:-/tmp/one-layer-deeper-official-8a3c78d6eae4047b07cd8c617c1b311f544a0e9f}"
predecessor_root="${BATCH_OPTIMIZER_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-batch-optimizer-interaction-dryrun-20260808T-final}"
frozen_partition_root="${FROZEN_PARTITION_ROOT:-/fsx/mikolaj/runs/one-layer-deeper/nextlat-minimal-optimizer-p1-e1-stage1-20260808T113220Z}"
source_data_root="${SOURCE_DATA_ROOT:-/fsx/mikolaj/data/one-layer-deeper/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123}"
run_name="${1:-nextlat-batch-optimizer-confirmation-$(date -u +%Y%m%dT%H%M%SZ)}"
run_root="$run_parent/$run_name"
submit="${SUBMIT_BATCH_OPTIMIZER_CONFIRMATION:-0}"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python: $venv_dir/bin/python" >&2; exit 1; }
[[ -f "$official_dir/.official-contract-commit" && "$(cat "$official_dir/.official-contract-commit")" == 8a3c78d6eae4047b07cd8c617c1b311f544a0e9f ]] || { echo wrong-official >&2; exit 1; }
[[ "$(cat "$predecessor_root/status/batch-optimizer.final-execution-state.txt")" == completed:passed-after-lifecycle-aware-analysis ]] || { echo predecessor-not-passed >&2; exit 1; }
[[ "$(cat "$predecessor_root/status/batch-optimizer.final-overall.exit-code")" == 0 ]] || { echo predecessor-nonzero >&2; exit 1; }
declare -A predecessor_hashes=(
  [analysis/batch-optimizer-selection.json]=6fc8054e45c0878bf06f9d293aec8eb0b9ef2b4662952d0289fa275b1c1b19f6
  [analysis/batch-optimizer-lifecycle-resolution.json]=4dd2bb71590f6c9ddec562c13357076fb1f04a714d090e36234bdee04722cd2c
  [configs/batch-optimizer-graph.json]=3e49c42d1f24e7a96f7d48dc2a1b1a5bf4d1c1eaf437542c269194e266e599fc
  [configs/batch-optimizer-tasks.tsv]=f0670d5c1955eb2824f7a344e5c8421c1a257f5b59e777034128af858bbb8117
  [env/immutable-sha256.txt]=3405612aafc790b7114b0323121f652bcdfba0ad5ecd35a93031634dcfb7481b
  [env/batch-optimizer-resolved-output-sha256.txt]=17257c68871bceb2ab284ecd329721798f293d3f84fe26bef9d3954aec67743c
  [submissions/batch-optimizer/u-b128-lr06-full.py]=d40f14807b35d823c88a882f83969830aaac3befad8ab345eca117e43040cd13
  [submissions/batch-optimizer/u-b128-lr06-zero.py]=b9cd88d66af2c3ff566788ec6b4d198ab819d4adf95747ad98b114b158b55753
)
for relative in "${!predecessor_hashes[@]}"; do
  [[ "$(sha256sum "$predecessor_root/$relative" | cut -d' ' -f1)" == "${predecessor_hashes[$relative]}" ]] || { echo "predecessor hash differs: $relative" >&2; exit 1; }
done
sha256sum -c "$predecessor_root/env/immutable-sha256.txt" >/dev/null
sha256sum -c "$predecessor_root/env/batch-optimizer-resolved-output-sha256.txt" >/dev/null
[[ "$(sha256sum "$frozen_partition_root/configs/id-partition-attestation.json" | cut -d' ' -f1)" == 5c12d8506d051fa8decc83c10d0910608690c82254845945bcdf2994896013b7 ]] || { echo partition-attestation-changed >&2; exit 1; }
[[ "$(sha256sum "$frozen_partition_root/partitions/confirmation-id.jsonl" | cut -d' ' -f1)" == 89649df26784a6573e3992707d7eab1f9f1f2ec249e6f6ece19681fe34fba609 ]] || { echo confirmation-data-changed >&2; exit 1; }
[[ "$(sha256sum "$source_data_root/train.jsonl" | cut -d' ' -f1)" == d64fae6d2077b40db4dd962624dfa9575a072e8fa4950470aeeff081b0cd3146 ]] || { echo training-data-changed >&2; exit 1; }
torch_record=$(env -u LD_LIBRARY_PATH "$venv_dir/bin/python" -c 'import torch; print(torch.__version__, torch.version.git_version)')
[[ "$torch_record" == '2.12.1+cu130 7269437d655783a26cba32aa88195b741ff496aa' ]] || { echo "wrong Torch: $torch_record" >&2; exit 1; }
[[ "$submit" == 0 || "$submit" == 1 ]] || { echo submit-must-be-zero-or-one >&2; exit 1; }
[[ ! -e "$run_root" ]] || { echo "exists: $run_root" >&2; exit 1; }

mkdir -p "$run_root"/{analysis,checkpoints,configs,data/confirmation-id,env/runs,inputs,logs/cuda-preflight,logs/runs,manifests,results/runs,scripts,status/cuda-preflight,status/runs,submissions/confirmation,telemetry/components,telemetry/gpu,telemetry/optimizer,telemetry/runs}
cp -a "$official_dir/." "$run_root/evaluator/"
find "$run_root/evaluator" -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf "$run_root/evaluator/.git" "$run_root/evaluator/.pytest_cache" "$run_root/evaluator/data/generated"
cp "$run_root/evaluator/benchmark/manifests/h100_easy_e1.json" "$run_root/inputs/h100_easy_e1.pinned-official.json"
cp "$script_dir/configs/nextlat-batch-optimizer-confirmation.json" "$run_root/configs/prespecification.json"
for file in \
  generate-nextlat-batch-optimizer-confirmation.py \
  validate-nextlat-batch-optimizer-confirmation-contracts.py \
  nextlat-batch-optimizer-confirmation-telemetry.py \
  nextlat_paired_telemetry.py \
  analyze-nextlat-batch-optimizer-confirmation.py \
  materialize-nextlat-batch-optimizer-final-replication.py \
  run-nextlat-batch-optimizer-confirmation-worker.sh \
  run-nextlat-paired-worker.sh \
  nextlat-batch-optimizer-confirmation.sbatch; do
  cp "$script_dir/$file" "$run_root/scripts/$file"
done
chmod +x "$run_root/scripts/"*

"$venv_dir/bin/python" "$run_root/scripts/generate-nextlat-batch-optimizer-confirmation.py" \
  --run-root "$run_root" \
  --spec "$run_root/configs/prespecification.json" \
  --predecessor-root "$predecessor_root" \
  --frozen-partition-root "$frozen_partition_root" \
  --source-data-root "$source_data_root" \
  --base-manifest "$run_root/inputs/h100_easy_e1.pinned-official.json" \
  | tee "$run_root/status/confirmation-generation.json"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$run_root/evaluator" env -u LD_LIBRARY_PATH "$venv_dir/bin/python" \
  "$run_root/scripts/validate-nextlat-batch-optimizer-confirmation-contracts.py" check-run-root \
  --run-root "$run_root" --device cpu --output "$run_root/status/cpu-optimizer-contracts.json" \
  | tee "$run_root/logs/cpu-optimizer-contracts.log"

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "repo=$repo_dir"
  echo "repo_head=$(git -C "$repo_dir" rev-parse HEAD)"
  echo "official_commit=$(cat "$run_root/evaluator/.official-contract-commit")"
  echo "torch=$torch_record"
  echo "predecessor_root=$predecessor_root"
  echo "runtime_data_root=$run_root/data/confirmation-id"
  echo runtime_data_files=dataset_config.json,test.jsonl,train.jsonl
  echo train_examples=600
  echo confirmation_examples=50
  echo development_examples_present=0
  echo development_metrics_copied=0
  echo ood_examples_present=0
  echo requested_cell=U-b128-lr06
  echo requested_optimizer=native_muon
  echo requested_batch_size=128
  echo requested_learning_rate=0.0006
  echo requested_kl_weight=0.1
  echo requested_seeds=887,907,911,919
  echo requested_tasks=8
  echo requested_pairs=4
  echo requested_gpus=8
  echo final_replication_seeds=929,937,941,947,953,967
  echo final_replication_materialize_only_if_passed=true
  echo final_replication_launch=false
  echo ood_launch=false
  echo hosted_submission=false
  echo "submit_batch_optimizer_confirmation=$submit"
} > "$run_root/env/setup.txt"
git -C "$repo_dir" status --short > "$run_root/env/local-worktree-status.txt"
{
  find "$run_root/evaluator" "$run_root/configs" "$run_root/data/confirmation-id" \
    "$run_root/inputs" "$run_root/manifests" "$run_root/scripts" \
    "$run_root/submissions/confirmation" -type f -print0
  printf '%s\0' "$run_root/status/cpu-optimizer-contracts.json"
} | sort -z | xargs -0 sha256sum > "$run_root/env/immutable-sha256.txt"
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/confirmation.pre-submit-immutable-verify.txt"

if [[ "$submit" == 0 ]]; then
  printf 'prepared:not-submitted\n' > "$run_root/status/confirmation.execution-state.txt"
  printf 'not-submitted\n' > "$run_root/status/confirmation.slurm-job-id.submit.txt"
  printf 'pending-confirmation:not-materialized\n' > "$run_root/status/final-replication.execution-state.txt"
  printf 'not-materialized:not-launched\n' > "$run_root/status/ood.execution-state.txt"
  printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
  echo "Prepared eight-run confirmation: $run_root"
  exit 0
fi
[[ "${CONFIRM_BATCH_OPTIMIZER_CONFIRMATION:-}" == submit-8-confirmation-runs-on-8-h100s ]] || { echo 'set CONFIRM_BATCH_OPTIMIZER_CONFIRMATION=submit-8-confirmation-runs-on-8-h100s' >&2; exit 1; }
command=(sbatch --parsable --no-requeue
  --output="$run_root/logs/confirmation-slurm-%j.out"
  --error="$run_root/logs/confirmation-slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir"
  "$run_root/scripts/nextlat-batch-optimizer-confirmation.sbatch")
printf '%q ' "${command[@]}" > "$run_root/status/confirmation.submit-command.txt"
printf '\n' >> "$run_root/status/confirmation.submit-command.txt"
job_id=$("${command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/confirmation.slurm-job-id.submit.txt"
printf 'submitted:%s\n' "$job_id" > "$run_root/status/confirmation.execution-state.txt"
printf 'pending-confirmation:not-materialized\n' > "$run_root/status/final-replication.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$run_root/status/ood.execution-state.txt"
printf 'not-created:not-launched\n' > "$run_root/status/hosted.execution-state.txt"
echo "Submitted confirmation job $job_id"
echo "Run root: $run_root"
