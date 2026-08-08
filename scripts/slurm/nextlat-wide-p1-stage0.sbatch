#!/usr/bin/env bash
#SBATCH --job-name=nextlat-wide-p1-s0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:20:00

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"

exec > >(tee "$RUN_ROOT/logs/batch.log") 2>&1
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/slurm-job-id.txt"
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage0.execution-state.txt"
{
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "slurm_job_gpus=${SLURM_JOB_GPUS-}"
  echo "stage=0"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" --version
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - <<'PY'
import json
import platform
import torch

print(json.dumps({
    "platform": platform.platform(),
    "torch": torch.__version__,
    "cuda_build": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
}, sort_keys=True))
PY
} | tee "$RUN_ROOT/env/runtime.txt"

sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/immutable-verify.txt"

task_file="$RUN_ROOT/configs/stage0-tasks.tsv"
mapfile -t run_ids < <(tail -n +2 "$task_file" | cut -f1)
[[ "${#run_ids[@]}" == 16 ]] || {
  echo "Stage 0 requires exactly 16 tasks, found ${#run_ids[@]}" >&2
  exit 1
}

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
    "$RUN_ROOT/scripts/run-nextlat-wide-p1-worker.sh" "$task_file" "$run_id" &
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
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/stage0.workers.exit-code"
if (( phase_rc != 0 )); then
  printf '1\n' > "$RUN_ROOT/status/overall.exit-code"
  printf 'failed:workers\n' > "$RUN_ROOT/status/stage0.execution-state.txt"
  echo "Stage 0 workers failed; analysis, horizon freeze, and every successor stage aborted" >&2
  exit 1
fi

set +e
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" \
  "$RUN_ROOT/scripts/analyze-nextlat-wide-p1-stage0.py" --run-root "$RUN_ROOT" \
  | tee "$RUN_ROOT/logs/stage0-analysis.log"
analysis_rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/stage0.analysis.exit-code"
if (( analysis_rc != 0 )); then
  printf '1\n' > "$RUN_ROOT/status/overall.exit-code"
  printf 'failed:analysis\n' > "$RUN_ROOT/status/stage0.execution-state.txt"
  echo "Stage 0 gates failed; horizons not accepted and Stage 1 is forbidden" >&2
  exit 1
fi

set +e
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" \
  "$RUN_ROOT/scripts/generate-nextlat-wide-p1-e1.py" materialize-stage1 \
  --run-root "$RUN_ROOT" --spec "$RUN_ROOT/configs/prespecification.json" \
  --base-source "$RUN_ROOT/inputs/nextlat-base.py" \
  | tee "$RUN_ROOT/logs/stage1-materialization-only.log"
materialization_rc=${PIPESTATUS[0]}
set -e
if (( materialization_rc != 0 )); then
  printf '1\n' > "$RUN_ROOT/status/overall.exit-code"
  printf 'failed:materialization\n' > "$RUN_ROOT/status/stage0.execution-state.txt"
  echo "Stage 1 materialization failed; Stage 1 is forbidden" >&2
  exit 1
fi
sha256sum -c "$RUN_ROOT/env/stage1-materialized-sha256.txt" \
  > "$RUN_ROOT/status/stage1.materialized-immutable-verify.txt"
printf 'not-launched\n' > "$RUN_ROOT/status/stage1.execution-state.txt"
printf 'completed:passed\n' > "$RUN_ROOT/status/stage0.execution-state.txt"
printf '0\n' > "$RUN_ROOT/status/overall.exit-code"

# The batch and Slurm stdout/stderr streams remain open until job teardown.
find "$RUN_ROOT/results" "$RUN_ROOT/telemetry" "$RUN_ROOT/checkpoints" "$RUN_ROOT/logs" "$RUN_ROOT/status" \
  -type f \
  ! -path "$RUN_ROOT/logs/batch.log" \
  ! -path "$RUN_ROOT/logs/slurm-*.out" \
  ! -path "$RUN_ROOT/logs/slurm-*.err" \
  -print0 | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/stage0-output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/stage0-output-sha256.txt" \
  > "$RUN_ROOT/status/stage0.output-immutable-verify.txt"
echo "Wide-p1 NextLat Stage 0 passed; Stage 1 was materialized but not launched"
