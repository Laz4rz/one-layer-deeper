#!/usr/bin/env bash
set -euo pipefail

campaign=${1:?campaign required}
task_file=${2:?task TSV required}
run_id=${3:?run ID required}
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"

line=$(awk -F '\t' -v id="$run_id" 'NR > 1 && $1 == id {print; found=1; exit} END {if (!found) exit 2}' "$task_file")
cell_id= source_id= batch_size= kl_weight= beta3= alpha= optimizer_warmup=
precondition_frequency= max_preconditioner_dim= beta2_decay= momentum_decay=
case "$campaign" in
  optimizer-stage1|optimizer-stage2)
    IFS=$'\t' read -r task_run_id config_id family optimizer_kind seed variant pair_id learning_rate beta1 beta2 weight_decay ns_steps source_rel manifest_rel grid_order <<< "$line"
    if [[ "$campaign" == optimizer-stage1 ]]; then
      role=paired-efficacy
      telemetry_name=nextlat-optimizer-p1-stage1-telemetry.py
      stage=1
    else
      role=paired-confirmation
      telemetry_name=nextlat-optimizer-p1-stage2-telemetry.py
      stage=2
    fi
    ;;
  wave2-stage1|wave2-stage2)
    IFS=$'\t' read -r task_run_id cell_id source_id config_id family optimizer_kind seed variant pair_id kl_weight learning_rate beta1 beta2 weight_decay beta3 alpha optimizer_warmup ns_steps precondition_frequency max_preconditioner_dim beta2_decay momentum_decay source_rel manifest_rel grid_order <<< "$line"
    if [[ "$campaign" == wave2-stage1 ]]; then
      role=wave2-paired-efficacy
      telemetry_name=nextlat-optimizer-p1-wave2-stage1-telemetry.py
    else
      role=wave2-paired-confirmation
      telemetry_name=nextlat-optimizer-p1-wave2-stage2-telemetry.py
    fi
    stage=$campaign
    ;;
  batch-interaction|batch-confirmation)
    IFS=$'\t' read -r task_run_id cell_id source_id config_id family optimizer_kind batch_size seed variant pair_id kl_weight learning_rate beta1 beta2 weight_decay beta3 alpha optimizer_warmup ns_steps precondition_frequency max_preconditioner_dim beta2_decay momentum_decay source_rel manifest_rel grid_order <<< "$line"
    if [[ "$campaign" == batch-interaction ]]; then
      role=batch-optimizer-interaction-development
      telemetry_name=nextlat-batch-optimizer-interaction-telemetry.py
    else
      role=batch-optimizer-confirmation
      telemetry_name=nextlat-batch-optimizer-confirmation-telemetry.py
    fi
    stage=$campaign
    ;;
  *) echo "unknown paired campaign: $campaign" >&2; exit 2 ;;
esac
telemetry_script="${TELEMETRY_SCRIPT:-$RUN_ROOT/scripts/$telemetry_name}"
[[ "$task_run_id" == "$run_id" ]]
source_file="$RUN_ROOT/$source_rel"
manifest_file="$RUN_ROOT/$manifest_rel"
[[ -f "$source_file" && -f "$manifest_file" ]]

[[ -f "$telemetry_script" ]]

log="$RUN_ROOT/logs/runs/${run_id}.log"
monitor="$RUN_ROOT/telemetry/gpu/${run_id}.csv"
monitor_status="$RUN_ROOT/telemetry/gpu/${run_id}.status.json"
status="$RUN_ROOT/status/runs/${run_id}.exit-code"
official_result="$RUN_ROOT/results/runs/${run_id}.official.json"
telemetry_result="$RUN_ROOT/telemetry/runs/${run_id}.json"
component_trace="$RUN_ROOT/telemetry/components/${run_id}.jsonl"
optimizer_trace="$RUN_ROOT/telemetry/optimizer/${run_id}.jsonl"
checkpoint="$RUN_ROOT/checkpoints/${run_id}.pt"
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
# Cluster CUDA paths can shadow the cuDNN bundled with the prepared Torch build.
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
  echo "stage=$stage"
  echo "campaign=$campaign"
  echo "role=$role"
  echo "cell_id=$cell_id"
  echo "source_id=$source_id"
  echo "config_id=$config_id"
  echo "family=$family"
  echo "optimizer_kind=$optimizer_kind"
  echo "pair_id=$pair_id"
  echo "batch_size=$batch_size"
  echo "seed=$seed"
  echo "variant=$variant"
  echo "kl_weight=$kl_weight"
  echo "learning_rate=$learning_rate"
  echo "betas=$beta1,$beta2"
  echo "weight_decay=$weight_decay"
  echo "beta3=$beta3"
  echo "alpha=$alpha"
  echo "optimizer_warmup=$optimizer_warmup"
  echo "ns_steps=$ns_steps"
  echo "precondition_frequency=$precondition_frequency"
  echo "max_preconditioner_dim=$max_preconditioner_dim"
  echo "beta2_decay=$beta2_decay"
  echo "momentum_decay=$momentum_decay"
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES-}"
  echo "task_file=$task_file"
  printf '%s' "$line" | sha256sum | sed 's/  -$/  task-line/'
  sha256sum "$task_file" "$source_file" "$manifest_file" \
    "$RUN_ROOT/evaluator/benchmark/runner.py" "$telemetry_script"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  python --version
  python - <<'PY'
import json
import platform

import torch

print(json.dumps({
    "platform": platform.platform(),
    "torch": torch.__version__,
    "cuda_build": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "cuda_device_count": torch.cuda.device_count(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}, sort_keys=True))
PY
} > "$env_file" 2>&1

cd "$RUN_ROOT/evaluator"
command=(python "$telemetry_script"
  --manifest "$manifest_file"
  --submission-file "$source_file"
  --run-id "$run_id"
  --role "$role"
  --variant "$variant"
  --seed "$seed"
  --component-trace "$component_trace"
  --optimizer-trace "$optimizer_trace"
  --telemetry-result "$telemetry_result"
  --checkpoint "$checkpoint"
  --trace-every 25)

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
  set -euo pipefail
  gpu_uuid=""
  while kill -0 "$runner_pid" 2>/dev/null; do
    epoch=$(date +%s.%N)
    app_line=$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null \
      | awk -F, -v target="$runner_pid" '{p=$1; gsub(/[[:space:]]/,"",p); if (p == target) {print; exit}}')
    app_mem=""
    if [[ -n "$app_line" ]]; then
      IFS=, read -r app_pid app_uuid app_mem <<< "$app_line"
      app_uuid=${app_uuid//[[:space:]]/}
      app_mem=${app_mem//[[:space:]]/}
      gpu_uuid=$app_uuid
    fi
    gpu_index=""; gpu_mem=""; gpu_util=""; gpu_power=""
    if [[ -n "$gpu_uuid" ]]; then
      gpu_line=$(nvidia-smi -i "$gpu_uuid" --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1)
      if [[ -n "$gpu_line" ]]; then
        IFS=, read -r gpu_index gpu_mem gpu_util gpu_power <<< "$gpu_line"
        gpu_index=${gpu_index//[[:space:]]/}
        gpu_mem=${gpu_mem//[[:space:]]/}
        gpu_util=${gpu_util//[[:space:]]/}
        gpu_power=${gpu_power//[[:space:]]/}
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
set +e
wait "$monitor_pid"
monitor_rc=$?
set -e
set +e
wait "$tee_pid"
tee_rc=$?
set -e
rm -f "$log_pipe"

set +e
python - "$monitor" "$monitor_status" "$run_id" "$monitor_rc" <<'PY'
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

monitor_path, status_path = map(Path, sys.argv[1:3])
run_id = sys.argv[3]
monitor_exit_code = int(sys.argv[4])
columns = [
    "poll_epoch",
    "pid",
    "gpu_uuid",
    "process_memory_mib",
    "gpu_index",
    "gpu_memory_used_mib",
    "gpu_util_percent",
    "power_watts",
]
errors = []
rows = []
try:
    with monitor_path.open(newline="") as handle:
        content = list(csv.reader(handle))
    if not content or content[0] != columns:
        errors.append("columns")
    else:
        rows = content[1:]
        if not rows:
            errors.append("no-samples")
        for index, row in enumerate(rows, start=1):
            if len(row) != len(columns):
                errors.append(f"row-{index}-width")
                continue
            try:
                epoch = float(row[0])
                pid = int(row[1])
                numeric = [float(value) for value in row[3:] if value]
            except ValueError:
                errors.append(f"row-{index}-type")
                continue
            if (
                not math.isfinite(epoch)
                or epoch <= 0
                or pid <= 0
                or not all(math.isfinite(value) for value in numeric)
            ):
                errors.append(f"row-{index}-value")
except OSError as error:
    errors.append(f"csv:{type(error).__name__}")
if monitor_exit_code != 0:
    errors.append("monitor-process")
digest = hashlib.sha256(monitor_path.read_bytes()).hexdigest() if monitor_path.is_file() else None
payload = {
    "schema_version": 1,
    "run_id": run_id,
    "classification": "gating",
    "monitor_exit_code": monitor_exit_code,
    "validation_status": "passed" if not errors else "failed",
    "csv_sha256": digest,
    "sample_rows": len(rows),
    "columns": columns,
}
temporary = status_path.with_name(f".{status_path.name}.tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
temporary.replace(status_path)
if errors:
    raise SystemExit("GPU monitor validation failed: " + ",".join(errors))
PY
monitor_validation_rc=$?
set -e
if (( rc == 0 && tee_rc != 0 )); then
  rc=$tee_rc
fi
if (( rc == 0 && monitor_validation_rc != 0 )); then
  rc=$monitor_validation_rc
fi

if (( rc == 0 )); then
  result_tmp="${official_result}.tmp.$$"
  set +e
  result_count=$(grep -c '^RESULT_JSON=' "$log")
  post_rc=0
  [[ "$result_count" == 1 ]] || post_rc=1
  if (( post_rc == 0 )); then
    sed -n 's/^RESULT_JSON=//p' "$log" > "$result_tmp"
    python - "$result_tmp" "$telemetry_result" "$component_trace" "$optimizer_trace" "$checkpoint" <<'PY'
import json
from pathlib import Path
import sys

official_path, telemetry_path, trace_path, optimizer_path, checkpoint_path = map(Path, sys.argv[1:])
official = json.loads(official_path.read_text())
telemetry = json.loads(telemetry_path.read_text())
if telemetry.get("official_result") != official:
    raise ValueError("telemetry and emitted official result differ")
lines = [line for line in trace_path.read_text().splitlines() if line.strip()]
if not lines:
    raise ValueError("component trace is empty")
for line in lines:
    json.loads(line)
optimizer_lines = [line for line in optimizer_path.read_text().splitlines() if line.strip()]
if not optimizer_lines:
    raise ValueError("optimizer trace is empty")
for line in optimizer_lines:
    json.loads(line)
if telemetry.get("component_trace_sha256") is None or telemetry.get("optimizer_trace_sha256") is None:
    raise ValueError("telemetry trace hashes are missing")
if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
    raise ValueError("checkpoint is missing or empty")
PY
    post_rc=$?
  fi
  set -e
  if (( post_rc == 0 )); then
    mv -f "$result_tmp" "$official_result"
  else
    rm -f "$result_tmp"
    rc=1
  fi
fi

write_status "$rc"
exit "$rc"
