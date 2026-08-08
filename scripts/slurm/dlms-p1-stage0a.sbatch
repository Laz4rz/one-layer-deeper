#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#SBATCH --job-name=dlms-p1-stage0a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:30:00
#SBATCH --no-requeue

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"

exec > >(tee "$RUN_ROOT/logs/batch.log") 2>&1
completed=0
on_exit() {
  local exit_code=$?
  if (( completed == 0 )); then
    (( exit_code != 0 )) || exit_code=1
    printf '%s\n' "$exit_code" > "$RUN_ROOT/status/overall.exit-code"
    printf 'failed:%s\n' "$exit_code" > "$RUN_ROOT/status/stage0a.execution-state.txt"
  fi
}
trap on_exit EXIT
[[ "${SLURM_RESTART_COUNT-0}" == 0 ]] || { echo "automatic replay/requeue is forbidden" >&2; exit 1; }
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/slurm-job-id.txt"
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage0a.execution-state.txt"

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "slurm_restart_count=${SLURM_RESTART_COUNT-0}"
  echo "requested_gpus=8"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" --version
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - <<'PY'
import json, torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
    raise RuntimeError("Stage 0A requires exactly eight visible CUDA GPUs")
names = [torch.cuda.get_device_name(index) for index in range(8)]
if any("H100" not in name for name in names):
    raise RuntimeError(f"Stage 0A requires eight H100 GPUs, observed {names}")
if torch.__version__ != "2.12.1+cu130":
    raise RuntimeError(f"wrong Torch build: {torch.__version__}")
print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "devices": names}, sort_keys=True))
PY
} | tee "$RUN_ROOT/env/runtime.txt"
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/allocation-immutable-verify.txt"

env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator:$RUN_ROOT/scripts" \
  "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import csv, json, sys
from collections import Counter
from pathlib import Path
from dlms_p1_campaign import validate_train_only_root
root = Path(sys.argv[1])
with (root / "configs/stage0a-tasks.tsv").open(newline="") as handle:
    tasks = list(csv.DictReader(handle, delimiter="\t"))
if len(tasks) != 16 or len({task["run_id"] for task in tasks}) != 16:
    raise ValueError("Stage 0A task count changed")
if Counter(task["method"] for task in tasks) != Counter({"plain": 8, "loopholing": 8}):
    raise ValueError("Stage 0A method balance changed")
preflight = json.loads((root / "status/stage0a-cpu-contracts.json").read_text())
if not (preflight.get("status") == "passed" and preflight.get("launch_eligible") is True and preflight.get("configuration_count") == 8):
    raise ValueError("CPU contracts are not launch eligible")
validate_train_only_root(root / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123")
PY

# Isolated one-step CUDA coverage for all eight standalone Stage-0A sources.
mkdir -p "$RUN_ROOT/status/cuda-preflight" "$RUN_ROOT/logs/cuda-preflight"
mapfile -t configs < <(tail -n +2 "$RUN_ROOT/configs/stage0a-tasks.tsv" | cut -f3 | sort -u)
[[ "${#configs[@]}" == 8 ]] || { echo "CUDA preflight source count changed" >&2; exit 1; }
declare -a pids=()
for config in "${configs[@]}"; do
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --gpus-per-task=1 \
    env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator:$RUN_ROOT/scripts" \
    "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/validate-dlms-p1-campaign.py" check-source \
    --run-root "$RUN_ROOT" --task-file "$RUN_ROOT/configs/stage0a-tasks.tsv" \
    --config-id "$config" --device cuda \
    --output "$RUN_ROOT/status/cuda-preflight/${config}.json" \
    > "$RUN_ROOT/logs/cuda-preflight/${config}.log" 2>&1 &
  pids+=("$!")
done
preflight_rc=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then preflight_rc=1; fi; done
printf '%s\n' "$preflight_rc" > "$RUN_ROOT/status/cuda-preflight.exit-code"
(( preflight_rc == 0 )) || { echo "CUDA preflight failed; timed training was not started" >&2; exit 1; }

# Two waves of eight isolated one-GPU official 60-second runs.
task_file="$RUN_ROOT/configs/stage0a-tasks.tsv"
mapfile -t run_ids < <(tail -n +2 "$task_file" | cut -f1)
declare -A active=()
phase_rc=0
finished=""
for run_id in "${run_ids[@]}"; do
  while (( ${#active[@]} >= 8 )); do
    set +e; wait -n -p finished; wait_rc=$?; set -e
    (( wait_rc == 0 )) || phase_rc=1
    unset 'active[$finished]'
  done
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 \
    "$RUN_ROOT/scripts/run-dlms-p1-worker.sh" "$task_file" "$run_id" &
  active[$!]=$run_id
done
while (( ${#active[@]} > 0 )); do
  set +e; wait -n -p finished; wait_rc=$?; set -e
  (( wait_rc == 0 )) || phase_rc=1
  unset 'active[$finished]'
done
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/stage0a.workers.exit-code"
(( phase_rc == 0 )) || { echo "one or more Stage-0A workers failed" >&2; exit 1; }

# Analyze only train/probe telemetry, freeze horizons, then materialize the inert
# 96-task Stage 0B graph. No sbatch command for Stage 0B exists in this lifecycle.
env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/scripts" \
  "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/analyze-dlms-p1-stage0a.py" \
  --run-root "$RUN_ROOT" \
  --output "$RUN_ROOT/analysis/stage0a-operational-summary.json" \
  --horizons-output "$RUN_ROOT/configs/stage0a-frozen-horizons.json" \
  > "$RUN_ROOT/logs/stage0a-analysis.log"
env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/scripts" \
  "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/generate-dlms-p1-campaign.py" \
  --run-root "$RUN_ROOT" --spec "$RUN_ROOT/configs/prespecification.json" \
  --phase stage0b --horizons "$RUN_ROOT/configs/stage0a-frozen-horizons.json" \
  > "$RUN_ROOT/logs/stage0b-materialization.log"

# FSX data are already snapshotted in the run root. CPU one-step contracts for
# all 48 Stage-0B sources are preflight, not campaign training runs.
env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator:$RUN_ROOT/scripts" \
  "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/validate-dlms-p1-campaign.py" check-root \
  --run-root "$RUN_ROOT" --task-file "$RUN_ROOT/configs/stage0b-tasks.tsv" \
  --device cpu --jobs 8 --output "$RUN_ROOT/status/stage0b-cpu-contracts.json" \
  > "$RUN_ROOT/logs/stage0b-cpu-contracts.log"
[[ "$(cat "$RUN_ROOT/status/stage0b.execution-state.txt")" == "materialized:not-submitted" ]] || {
  echo "Stage 0B lifecycle state differs" >&2
  exit 1
}

printf '0\n' > "$RUN_ROOT/status/overall.exit-code"
printf 'completed:passed-stage0b-materialized-not-submitted\n' > "$RUN_ROOT/status/stage0a.execution-state.txt"
find "$RUN_ROOT/results" "$RUN_ROOT/telemetry" "$RUN_ROOT/status/runs" \
  "$RUN_ROOT/status/cuda-preflight" "$RUN_ROOT/analysis" \
  "$RUN_ROOT/configs/stage0a-frozen-horizons.json" \
  "$RUN_ROOT/configs/stage0b-tasks.tsv" "$RUN_ROOT/configs/stage0b-graph.json" \
  "$RUN_ROOT/status/stage0b-cpu-contracts.json" \
  "$RUN_ROOT/status/overall.exit-code" "$RUN_ROOT/status/stage0a.execution-state.txt" \
  "$RUN_ROOT/status/stage0b.execution-state.txt" -type f -print0 \
  | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/stage0a-and-materialized-stage0b-output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/stage0a-and-materialized-stage0b-output-sha256.txt" \
  > "$RUN_ROOT/status/stage0a-and-materialized-stage0b-output-verify.txt"
completed=1
echo "DLMS p1 Stage 0A passed; Stage 0B was materialized and CPU-validated but not submitted"
