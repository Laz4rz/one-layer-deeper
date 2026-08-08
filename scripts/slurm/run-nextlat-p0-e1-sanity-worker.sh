#!/usr/bin/env bash
set -euo pipefail

run_id=${1:?run id required}
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"
task_file="$RUN_ROOT/configs/tasks.tsv"
line=$(awk -F '\t' -v id="$run_id" 'NR > 1 && $2 == id {print; found=1; exit} END {if (!found) exit 2}' "$task_file")
IFS=$'\t' read -r slot task_run_id mode variant source_rel <<< "$line"
[[ "$task_run_id" == "$run_id" ]]
submission="$RUN_ROOT/$source_rel"
manifest="$RUN_ROOT/manifests/h100_easy_e1-seed74.json"
[[ -f "$submission" && -f "$manifest" ]]

log="$RUN_ROOT/logs/runs/${run_id}.log"
monitor="$RUN_ROOT/telemetry/gpu/${run_id}.csv"
status="$RUN_ROOT/status/runs/${run_id}.exit-code"
result="$RUN_ROOT/results/runs/${run_id}.official.json"
env_file="$RUN_ROOT/env/runs/${run_id}.txt"

write_status() {
  local value=$1
  local temporary="${status}.tmp.$$"
  printf '%s\n' "$value" > "$temporary"
  mv -f "$temporary" "$status"
}
rm -f "$status"

export PATH="$VENV_DIR/bin:$PATH"
export PYTHONPATH="$RUN_ROOT/evaluator"
export PYTHONUNBUFFERED=1
unset LD_LIBRARY_PATH
export HF_HOME=/fsx/mikolaj/cache/huggingface
export JOB_SCRATCH="/scratch/$USER/${SLURM_JOB_ID}/${run_id}"
export XDG_CACHE_HOME="$JOB_SCRATCH/xdg"
export TRITON_CACHE_DIR="$JOB_SCRATCH/triton"
export TORCHINDUCTOR_CACHE_DIR="$JOB_SCRATCH/torchinductor"
export TMPDIR="$JOB_SCRATCH/tmp"
mkdir -p "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR"

{
  echo "run_id=$run_id"
  echo "mode=$mode"
  echo "variant=$variant"
  echo "slot=$slot"
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES-}"
  sha256sum "$task_file" "$submission" "$manifest" "$RUN_ROOT/evaluator/benchmark/runner.py"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  python --version
  python - <<'PY'
import json, platform, torch
print(json.dumps({
    "platform": platform.platform(), "torch": torch.__version__,
    "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
    "cuda_device_count": torch.cuda.device_count(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}, sort_keys=True))
PY
} > "$env_file" 2>&1

cd "$RUN_ROOT/evaluator"
if [[ "$mode" == official ]]; then
  command=(python -m benchmark.runner
    --manifest "$manifest"
    --submission-file "$submission"
    --include-structured-metrics)
elif [[ "$mode" == telemetry ]]; then
  command=(python "$RUN_ROOT/scripts/nextlat-size-lr-telemetry.py"
    --manifest "$manifest"
    --submission-file "$submission"
    --run-id "$run_id"
    --role sanity
    --variant "$variant"
    --seed 74
    --component-trace "$RUN_ROOT/telemetry/components/${run_id}.jsonl"
    --telemetry-result "$RUN_ROOT/telemetry/runs/${run_id}.json"
    --checkpoint "$RUN_ROOT/checkpoints/${run_id}.pt"
    --trace-every 25)
else
  echo "unknown mode: $mode" >&2
  exit 2
fi

log_pipe="$JOB_SCRATCH/runner-output.fifo"
rm -f "$log_pipe"
mkfifo "$log_pipe"
tee "$log" < "$log_pipe" &
tee_pid=$!
set +e
"${command[@]}" > "$log_pipe" 2>&1 &
runner_pid=$!
set -e
printf 'poll_epoch,pid,gpu_uuid,process_memory_mib,gpu_index,gpu_memory_used_mib,gpu_util_percent,power_watts\n' > "$monitor"
(
  set +e
  gpu_uuid=""
  while kill -0 "$runner_pid" 2>/dev/null; do
    epoch=$(date +%s.%N)
    app_line=$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null \
      | awk -F, -v target="$runner_pid" '{p=$1; gsub(/[[:space:]]/,"",p); if (p == target) {print; exit}}')
    app_mem=""
    if [[ -n "$app_line" ]]; then
      IFS=, read -r app_pid app_uuid app_mem <<< "$app_line"
      app_uuid=${app_uuid//[[:space:]]/}; app_mem=${app_mem//[[:space:]]/}; gpu_uuid=$app_uuid
    fi
    gpu_index=""; gpu_mem=""; gpu_util=""; gpu_power=""
    if [[ -n "$gpu_uuid" ]]; then
      gpu_line=$(nvidia-smi -i "$gpu_uuid" --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1)
      if [[ -n "$gpu_line" ]]; then
        IFS=, read -r gpu_index gpu_mem gpu_util gpu_power <<< "$gpu_line"
        gpu_index=${gpu_index//[[:space:]]/}; gpu_mem=${gpu_mem//[[:space:]]/}
        gpu_util=${gpu_util//[[:space:]]/}; gpu_power=${gpu_power//[[:space:]]/}
      fi
    fi
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$epoch" "$runner_pid" "$gpu_uuid" "$app_mem" "$gpu_index" "$gpu_mem" "$gpu_util" "$gpu_power" >> "$monitor"
    sleep 0.25
  done
) &
monitor_pid=$!
set +e
wait "$runner_pid"
rc=$?
set -e
wait "$monitor_pid" || true
set +e
wait "$tee_pid"
tee_rc=$?
set -e
rm -f "$log_pipe"
if (( rc == 0 && tee_rc != 0 )); then
  rc=$tee_rc
fi
if (( rc == 0 )); then
  result_tmp="${result}.tmp.$$"
  set +e
  result_count=$(grep -c '^RESULT_JSON=' "$log")
  post_rc=0
  [[ "$result_count" == 1 ]] || post_rc=1
  if (( post_rc == 0 )); then
    sed -n 's/^RESULT_JSON=//p' "$log" > "$result_tmp"
    python - "$result_tmp" <<'PY'
import json
from pathlib import Path
import sys

json.loads(Path(sys.argv[1]).read_text())
PY
    post_rc=$?
  fi
  if (( post_rc == 0 )) && [[ "$mode" == telemetry ]]; then
    python - "$result_tmp" \
      "$RUN_ROOT/telemetry/runs/${run_id}.json" \
      "$RUN_ROOT/telemetry/components/${run_id}.jsonl" \
      "$RUN_ROOT/checkpoints/${run_id}.pt" <<'PY'
import json
from pathlib import Path
import sys

official_path, telemetry_path, trace_path, checkpoint_path = map(Path, sys.argv[1:])
official = json.loads(official_path.read_text())
telemetry = json.loads(telemetry_path.read_text())
if telemetry.get("official_result") != official:
    raise ValueError("telemetry and emitted official result differ")
lines = [line for line in trace_path.read_text().splitlines() if line.strip()]
if not lines:
    raise ValueError("component trace is empty")
for line in lines:
    json.loads(line)
if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
    raise ValueError("checkpoint is missing or empty")
PY
    post_rc=$?
  fi
  set -e
  if (( post_rc == 0 )); then
    mv -f "$result_tmp" "$result"
  else
    rm -f "$result_tmp"
    rc=1
  fi
fi
write_status "$rc"
exit "$rc"
