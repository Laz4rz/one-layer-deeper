#!/usr/bin/env bash
#SBATCH --job-name=nextlat-wide-p1-phase
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:45:00

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"
: "${STAGE:?STAGE required}"
[[ "$STAGE" =~ ^[123]$ ]] || { echo "STAGE must be 1, 2, or 3" >&2; exit 1; }
if [[ -n "${PHASE_SCRIPT_DIR-}" ]]; then
  phase_script_dir="$(realpath "$PHASE_SCRIPT_DIR")"
else
  # BASH_SOURCE points into Slurm's spool when an sbatch file is submitted, so
  # sibling worker paths require an explicit immutable phase directory.
  phase_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
[[ -f "$phase_script_dir/run-nextlat-wide-p1-worker.sh" ]] || {
  echo "phase worker is missing from $phase_script_dir" >&2
  exit 1
}
export TELEMETRY_SCRIPT="$phase_script_dir/nextlat-wide-p1-telemetry.py"

exec > >(tee "$RUN_ROOT/logs/stage${STAGE}-batch.log") 2>&1
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage${STAGE}.slurm-job-id.txt"
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/stage${STAGE}.base-immutable-verify.txt"
sha256sum -c "$RUN_ROOT/env/stage${STAGE}-materialized-sha256.txt" > "$RUN_ROOT/status/stage${STAGE}.materialized-immutable-verify.txt"
previous=$((STAGE - 1))
if (( previous == 0 )); then
  predecessor_output_manifest="$RUN_ROOT/env/stage0-output-sha256.txt"
else
  predecessor_output_manifest="$RUN_ROOT/env/stage${previous}-output-sha256.txt"
fi
sha256sum -c "$predecessor_output_manifest" > "$RUN_ROOT/status/stage${STAGE}.pre-execution-predecessor-output-verify.txt"
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" \
  "$phase_script_dir/generate-nextlat-wide-p1-e1.py" verify-successor \
  --run-root "$RUN_ROOT" --stage "$STAGE" \
  > "$RUN_ROOT/status/stage${STAGE}.pre-execution-lifecycle-lineage.json"
if [[ -n "${PHASE_TOOLING_MANIFEST-}" ]]; then
  sha256sum -c "$PHASE_TOOLING_MANIFEST" > "$RUN_ROOT/status/stage${STAGE}.phase-tooling-immutable-verify.txt"
fi

task_file="$RUN_ROOT/configs/stage${STAGE}-tasks.tsv"
mapfile -t run_ids < <(tail -n +2 "$task_file" | cut -f1)
case "$STAGE" in
  1) [[ "${#run_ids[@]}" == 144 ]] || { echo "Stage 1 requires 144 tasks" >&2; exit 1; } ;;
  2) (( ${#run_ids[@]} >= 4 && ${#run_ids[@]} <= 96 && ${#run_ids[@]} % 4 == 0 )) || { echo "Stage 2 task count invalid" >&2; exit 1; } ;;
  3) [[ "${#run_ids[@]}" == 8 ]] || { echo "Stage 3 requires 8 tasks" >&2; exit 1; } ;;
esac

RUN_ROOT="$RUN_ROOT" TASK_FILE="$task_file" PYTHONPATH="$RUN_ROOT/evaluator" \
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - <<'PY'
import ast
import csv
import os
from pathlib import Path

from benchmark.validation import lint_submission_source

root = Path(os.environ["RUN_ROOT"])
with Path(os.environ["TASK_FILE"]).open(newline="") as handle:
    tasks = list(csv.DictReader(handle, delimiter="\t"))
for source in sorted({root / task["source"] for task in tasks}):
    ast.parse(source.read_text(), filename=str(source))
    lint_submission_source(source)
print(f"validated {len(tasks)} task rows and {len({task['source'] for task in tasks})} standalone sources")
PY
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage${STAGE}.execution-state.txt"

declare -A active=()
phase_rc=0
finished=""
for run_id in "${run_ids[@]}"; do
  while (( ${#active[@]} >= 8 )); do
    set +e
    wait -n -p finished
    rc=$?
    set -e
    (( rc == 0 )) || phase_rc=1
    unset 'active[$finished]'
  done
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 \
    "$phase_script_dir/run-nextlat-wide-p1-worker.sh" "$task_file" "$run_id" &
  active[$!]=$run_id
done
while (( ${#active[@]} > 0 )); do
  set +e
  wait -n -p finished
  rc=$?
  set -e
  (( rc == 0 )) || phase_rc=1
  unset 'active[$finished]'
done
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/stage${STAGE}.workers.exit-code"
if (( phase_rc != 0 )); then
  printf '1\n' > "$RUN_ROOT/status/stage${STAGE}.overall.exit-code"
  printf 'failed:workers\n' > "$RUN_ROOT/status/stage${STAGE}.execution-state.txt"
  echo "Stage $STAGE workers failed; analysis and every successor aborted" >&2
  exit 1
fi

set +e
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" \
  "$phase_script_dir/analyze-nextlat-wide-p1-stage.py" \
  --run-root "$RUN_ROOT" --stage "$STAGE" \
  | tee "$RUN_ROOT/logs/stage${STAGE}-analysis.log"
analysis_rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/stage${STAGE}.analysis.exit-code"
if (( analysis_rc != 0 )); then
  printf '1\n' > "$RUN_ROOT/status/stage${STAGE}.overall.exit-code"
  printf 'failed:analysis\n' > "$RUN_ROOT/status/stage${STAGE}.execution-state.txt"
  echo "Stage $STAGE fail-closed analysis failed; every successor is forbidden" >&2
  exit 1
fi

selection="$RUN_ROOT/results/stage${STAGE}-selection.json"
selection_status=$(env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$selection")
if [[ "$STAGE" != 3 && "$selection_status" == selected ]]; then
  next_stage=$((STAGE + 1))
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" \
    "$phase_script_dir/generate-nextlat-wide-p1-e1.py" "materialize-stage${next_stage}" \
    --run-root "$RUN_ROOT" --spec "$RUN_ROOT/configs/prespecification.json" \
    --base-source "$RUN_ROOT/inputs/nextlat-base.py" --selection "$selection" \
    | tee "$RUN_ROOT/logs/stage${next_stage}-materialization-only.log"
  sha256sum -c "$RUN_ROOT/env/stage${next_stage}-materialized-sha256.txt" \
    > "$RUN_ROOT/status/stage${next_stage}.materialized-immutable-verify.txt"
  printf 'not-launched\n' > "$RUN_ROOT/status/stage${next_stage}.execution-state.txt"
fi

printf 'completed:%s\n' "$selection_status" > "$RUN_ROOT/status/stage${STAGE}.execution-state.txt"
printf '0\n' > "$RUN_ROOT/status/stage${STAGE}.overall.exit-code"
echo "Wide-p1 Stage $STAGE finished status=$selection_status; no successor job was launched"

# Batch/stdout logs are still open until Slurm tears down the job. Exclude only
# those live streams; every listed output is closed and immutable at this point.
find "$RUN_ROOT/results" "$RUN_ROOT/telemetry" "$RUN_ROOT/checkpoints" "$RUN_ROOT/logs" "$RUN_ROOT/status" \
  -type f \
  ! -path "$RUN_ROOT/logs/stage${STAGE}-batch.log" \
  ! -path "$RUN_ROOT/logs/stage${STAGE}-slurm-*.out" \
  ! -path "$RUN_ROOT/logs/stage${STAGE}-slurm-*.err" \
  -print0 | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/stage${STAGE}-output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/stage${STAGE}-output-sha256.txt" \
  > "$RUN_ROOT/status/stage${STAGE}.output-immutable-verify.txt"
