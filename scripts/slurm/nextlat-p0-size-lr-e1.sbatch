#!/usr/bin/env bash
#SBATCH --job-name=nextlat-p0-size-lr-e1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:30:00

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"

exec > >(tee "$RUN_ROOT/logs/batch.log") 2>&1
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/slurm-job-id.txt"
{
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "slurm_job_gpus=${SLURM_JOB_GPUS-}"
  echo "inherited_ld_library_path=${LD_LIBRARY_PATH-}"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" --version
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - <<'PY'
import json, platform, torch
print(json.dumps({
    "platform": platform.platform(), "torch": torch.__version__,
    "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
}, sort_keys=True))
PY
} | tee "$RUN_ROOT/env/runtime.txt"

# Refuse to run if any predeclared source, config, script, or evaluator byte changed.
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/immutable-verify.txt"

run_queue() {
  local task_file=$1
  local phase=$2
  local -a ids=()
  mapfile -t ids < <(tail -n +2 "$task_file" | cut -f1)
  local phase_rc=0
  local finished=""
  declare -A active=()

  for run_id in "${ids[@]}"; do
    while (( ${#active[@]} >= 8 )); do
      set +e
      wait -n -p finished
      rc=$?
      set -e
      (( rc == 0 )) || phase_rc=1
      unset 'active[$finished]'
    done
    srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 \
      "$RUN_ROOT/scripts/run-nextlat-size-lr-worker.sh" "$task_file" "$run_id" &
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
  printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/${phase}.workers.exit-code"
  return "$phase_rc"
}

if ! run_queue "$RUN_ROOT/configs/screen-tasks.tsv" screen; then
  printf '1\n' > "$RUN_ROOT/status/overall.exit-code"
  echo "screen workers failed; selection and replication aborted" >&2
  exit 1
fi

set +e
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/analyze-nextlat-p0-size-lr-e1.py" \
  --run-root "$RUN_ROOT" --stage select | tee "$RUN_ROOT/logs/selection.log"
selection_rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$selection_rc" > "$RUN_ROOT/status/selection.exit-code"
if (( selection_rc != 0 )); then
  printf '1\n' > "$RUN_ROOT/status/overall.exit-code"
  exit 1
fi

if ! run_queue "$RUN_ROOT/results/replication-tasks.tsv" replication; then
  printf '1\n' > "$RUN_ROOT/status/overall.exit-code"
  echo "replication workers failed; final analysis aborted" >&2
  exit 1
fi

set +e
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/analyze-nextlat-p0-size-lr-e1.py" \
  --run-root "$RUN_ROOT" --stage final | tee "$RUN_ROOT/logs/analysis.log"
analysis_rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/analysis.exit-code"

find "$RUN_ROOT/results" "$RUN_ROOT/telemetry" "$RUN_ROOT/checkpoints" "$RUN_ROOT/logs" "$RUN_ROOT/status" \
  -type f -print0 | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/output-sha256.txt"
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/overall.exit-code"
echo "p0 NextLat size/LR E1 campaign finished analysis_rc=$analysis_rc"
exit "$analysis_rc"
