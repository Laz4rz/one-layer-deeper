#!/usr/bin/env bash
#SBATCH --job-name=nextlat-inference-use-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=01:30:00
#SBATCH --no-requeue

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"
RUN_ROOT="$(realpath "$RUN_ROOT")"
exec > >(tee "$RUN_ROOT/logs/batch.log") 2>&1
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/slurm-job-id.txt"
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/immutable-verify-before.txt"
sha256sum -c "$RUN_ROOT/env/external-input-sha256.txt" > "$RUN_ROOT/status/external-input-verify-before.txt"

mapfile -t checkpoint_ids < <(tail -n +2 "$RUN_ROOT/configs/tasks.tsv" | cut -f1)
[[ "${#checkpoint_ids[@]}" == 8 ]] || { echo "campaign requires exactly eight workers" >&2; exit 1; }
[[ "$(printf '%s\n' "${checkpoint_ids[@]}" | sort -u | wc -l)" == 8 ]] || {
  echo "campaign checkpoint IDs are not unique" >&2
  exit 1
}
PYTHONPATH="$RUN_ROOT/evaluator" env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" \
  "$RUN_ROOT/scripts/nextlat-inference-use-worker.py" --self-test \
  > "$RUN_ROOT/status/worker-self-test.txt"
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/execution-state.txt"

declare -A active=()
finished=""
phase_rc=0
for checkpoint_id in "${checkpoint_ids[@]}"; do
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 \
    "$RUN_ROOT/scripts/run-nextlat-inference-use-worker.sh" "$checkpoint_id" &
  active[$!]=$checkpoint_id
done
while (( ${#active[@]} > 0 )); do
  set +e
  wait -n -p finished
  rc=$?
  set -e
  (( rc == 0 )) || phase_rc=1
  unset 'active[$finished]'
done
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/workers.exit-code"
if (( phase_rc != 0 )); then
  printf '1\n' > "$RUN_ROOT/status/overall.exit-code"
  printf 'failed:workers\n' > "$RUN_ROOT/status/execution-state.txt"
  echo "worker failure: fail-closed analysis and all successors forbidden" >&2
  exit 1
fi

# Re-attest retained checkpoints/manifests after all reads and before analysis.
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/immutable-verify-after-workers.txt"
sha256sum -c "$RUN_ROOT/env/external-input-sha256.txt" > "$RUN_ROOT/status/external-input-verify-after-workers.txt"
set +e
PYTHONPATH="$RUN_ROOT/evaluator" env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" \
  "$RUN_ROOT/scripts/analyze-nextlat-inference-use.py" --run-root "$RUN_ROOT" \
  | tee "$RUN_ROOT/logs/analysis.log"
analysis_rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/analysis.exit-code"
if (( analysis_rc != 0 )); then
  printf '1\n' > "$RUN_ROOT/status/overall.exit-code"
  printf 'failed:analysis\n' > "$RUN_ROOT/status/execution-state.txt"
  echo "strict development analysis failed closed" >&2
  exit 1
fi

selection_status=$(env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["status"])' \
  "$RUN_ROOT/results/development-selection.json")
[[ "$selection_status" == selected || "$selection_status" == no_candidate ]] || {
  echo "invalid successful selection status $selection_status" >&2
  exit 1
}
printf '0\n' > "$RUN_ROOT/status/overall.exit-code"
printf 'completed:%s\n' "$selection_status" > "$RUN_ROOT/status/execution-state.txt"
printf 'forbidden:not-authorized\n' > "$RUN_ROOT/status/confirmation-state.txt"
printf 'forbidden:not-authorized\n' > "$RUN_ROOT/status/ood-state.txt"
printf 'not-materialized\n' > "$RUN_ROOT/status/official-source-state.txt"

# Hash every closed output; live Slurm/batch streams are deliberately excluded.
find "$RUN_ROOT/results" "$RUN_ROOT/status" "$RUN_ROOT/env" "$RUN_ROOT/logs/workers" \
  -type f \
  ! -path "$RUN_ROOT/status/output-immutable-verify.txt" \
  ! -path "$RUN_ROOT/env/output-sha256.txt" \
  -print0 | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/output-sha256.txt" > "$RUN_ROOT/status/output-immutable-verify.txt"
echo "NextLat inference-use development campaign completed status=$selection_status; confirmation/OOD/source materialization remain forbidden"
