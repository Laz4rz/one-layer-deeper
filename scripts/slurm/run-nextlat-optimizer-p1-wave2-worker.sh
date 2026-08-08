#!/usr/bin/env bash
set -euo pipefail

task_file=${1:?task TSV required}
run_id=${2:?run ID required}
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"
line=$(awk -F '\t' -v id="$run_id" 'NR > 1 && $1 == id {print; found=1; exit} END {if (!found) exit 2}' "$task_file")
IFS=$'\t' read -r task_run_id config_id family optimizer_kind seed learning_rate beta1 beta2 weight_decay ns_steps source_rel manifest_rel grid_order <<< "$line"
[[ "$task_run_id" == "$run_id" ]]
source_file="$RUN_ROOT/$source_rel"
manifest_file="$RUN_ROOT/$manifest_rel"
[[ -f "$source_file" && -f "$manifest_file" ]]

log="$RUN_ROOT/logs/runs/${run_id}.log"
status="$RUN_ROOT/status/runs/${run_id}.exit-code"
result="$RUN_ROOT/results/runs/${run_id}.official.json"
env_file="$RUN_ROOT/env/runs/${run_id}.txt"
monitor="$RUN_ROOT/telemetry/gpu/${run_id}.csv"
monitor_status="$RUN_ROOT/telemetry/gpu/${run_id}.status.json"
mkdir -p "$(dirname "$log")" "$(dirname "$status")" "$(dirname "$result")" "$(dirname "$env_file")" "$(dirname "$monitor")"
rm -f "$status" "$result" "$monitor" "$monitor_status"
rc=1
write_status() {
  local temporary="${status}.tmp.$$"
  printf '%s\n' "$rc" > "$temporary"
  mv -f "$temporary" "$status"
}
trap write_status EXIT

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
  echo "stage=second-wave-stage0-train-only"
  echo "config_id=$config_id"
  echo "family=$family"
  echo "optimizer_kind=$optimizer_kind"
  echo "seed=$seed"
  echo "learning_rate=$learning_rate"
  echo "betas=$beta1,$beta2"
  echo "weight_decay=$weight_decay"
  echo "ns_steps=$ns_steps"
  echo "grid_order=$grid_order"
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES-}"
  printf '%s' "$line" | sha256sum | sed 's/  -$/  task-line/'
  sha256sum "$task_file" "$source_file" "$manifest_file" "$RUN_ROOT/evaluator/benchmark/runner.py"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  python --version
  python - <<'PY'
import json
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("isolated worker requires exactly one visible GPU")
print(json.dumps({"torch": torch.__version__, "torch_git": torch.version.git_version, "cuda_build": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}, sort_keys=True))
PY
} > "$env_file" 2>&1

cd "$RUN_ROOT/evaluator"
log_pipe="$JOB_SCRATCH/runner-output.fifo"
mkfifo "$log_pipe"
tee "$log" < "$log_pipe" &
tee_pid=$!
set +e
python -m benchmark.runner --manifest "$manifest_file" --submission-file "$source_file" --include-structured-metrics > "$log_pipe" 2>&1 &
runner_pid=$!
set -e

printf 'poll_epoch,pid,gpu_uuid,process_memory_mib,gpu_index,gpu_memory_used_mib,gpu_util_percent,power_watts\n' > "$monitor"
(
  set -euo pipefail
  gpu_uuid=""
  while kill -0 "$runner_pid" 2>/dev/null; do
    epoch=$(date +%s.%N)
    app_line=$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null | awk -F, -v target="$runner_pid" '{p=$1; gsub(/[[:space:]]/,"",p); if (p == target) {print; exit}}')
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
        gpu_index=${gpu_index//[[:space:]]/}; gpu_mem=${gpu_mem//[[:space:]]/}; gpu_util=${gpu_util//[[:space:]]/}; gpu_power=${gpu_power//[[:space:]]/}
      fi
    fi
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$epoch" "$runner_pid" "$gpu_uuid" "$app_mem" "$gpu_index" "$gpu_mem" "$gpu_util" "$gpu_power" >> "$monitor"
    sleep 0.25
  done
) &
monitor_pid=$!

set +e
wait "$runner_pid"; runner_rc=$?
wait "$monitor_pid"; monitor_rc=$?
wait "$tee_pid"; tee_rc=$?
set -e
rm -f "$log_pipe"
rc=$runner_rc
(( rc != 0 || tee_rc == 0 )) || rc=$tee_rc

set +e
python - "$monitor" "$monitor_status" "$run_id" "$monitor_rc" <<'PY'
import csv, hashlib, json, math, sys
from pathlib import Path
csv_path, output = map(Path, sys.argv[1:3])
run_id, monitor_rc = sys.argv[3], int(sys.argv[4])
columns = ["poll_epoch","pid","gpu_uuid","process_memory_mib","gpu_index","gpu_memory_used_mib","gpu_util_percent","power_watts"]
errors=[]
try:
    with csv_path.open(newline="") as handle: content=list(csv.reader(handle))
except OSError as error:
    content=[]; errors.append(type(error).__name__)
rows=content[1:] if content else []
if not content or content[0] != columns: errors.append("columns")
if not rows: errors.append("no-samples")
process_values=[]
for index,row in enumerate(rows):
    if len(row) != len(columns): errors.append(f"width-{index}"); continue
    try:
        values=[float(value) for value in row[3:] if value]
        if row[3]: process_values.append(float(row[3]))
        if float(row[0]) <= 0 or int(row[1]) <= 0 or not all(math.isfinite(value) for value in values): raise ValueError
    except ValueError: errors.append(f"value-{index}")
if not process_values: errors.append("no-process-memory")
if monitor_rc: errors.append("monitor-process")
payload={
    "schema_version":1,"run_id":run_id,"classification":"gating","monitor_exit_code":monitor_rc,
    "validation_status":"passed" if not errors else "failed","errors":errors,
    "csv_sha256":hashlib.sha256(csv_path.read_bytes()).hexdigest() if csv_path.is_file() else None,
    "sample_rows":len(rows),"process_memory_sample_rows":len(process_values),
    "peak_process_memory_mib":max(process_values) if process_values else None,"columns":columns,
}
temporary=output.with_name(f".{output.name}.tmp")
temporary.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+"\n")
temporary.replace(output)
if errors: raise SystemExit("GPU monitor validation failed: "+",".join(errors))
PY
monitor_validation_rc=$?
set -e
(( rc != 0 || monitor_validation_rc == 0 )) || rc=$monitor_validation_rc

if (( rc == 0 )); then
  result_count=$(grep -c '^RESULT_JSON=' "$log" || true)
  if [[ "$result_count" != 1 ]]; then
    echo "expected exactly one RESULT_JSON line, found $result_count" >&2
    rc=1
  else
    temporary="${result}.tmp.$$"
    sed -n 's/^RESULT_JSON=//p' "$log" > "$temporary"
    set +e
    python - "$temporary" "$seed" "$optimizer_kind" <<'PY'
import json, math, sys
from pathlib import Path
path=Path(sys.argv[1]); expected_seed=int(sys.argv[2]); kind=sys.argv[3]
expected_state={
 "fused_adamw":31_000_159,"ademamix":46_500_156,"schedule_free_adamw":31_000_104,
 "bounded_soap":31_000_104,"device_safe_adafactor":82_108,
 "capturable_nadam":31_000_214,"native_muon":15_550_020,
}[kind]
result=json.loads(path.read_text())
if len(result.get("seeds",[])) != 1: raise ValueError("official result seed coverage changed")
seed=result["seeds"][0]
if int(seed["seed"]) != expected_seed: raise ValueError("official result seed changed")
if int(seed["completed_training_steps"]) < 2: raise ValueError("fewer than two updates")
seconds=float(seed["training_seconds"])
if not math.isfinite(seconds) or not 59.5 <= seconds <= 61.5: raise ValueError(f"training budget differs: {seconds}")
if int(seed["optimizer_state_elements_after_first_step"]) != expected_state: raise ValueError("official optimizer state count differs")
if not math.isfinite(float(seed["final_train_loss"])): raise ValueError("non-finite final train loss")
if set(seed.get("evaluation",{})) != {"train_probe"}: raise ValueError("runtime evaluation was not train-probe-only")
metrics=result.get("structured_metrics",[])
train=[item for item in metrics if item.get("type")=="train"]
if not train or int(train[0]["step"]) != 1 or int(train[-1]["step"]) != int(seed["completed_training_steps"]): raise ValueError("structured train trajectory coverage differs")
if any(not math.isfinite(float(item["loss"])) for item in train): raise ValueError("non-finite train trajectory")
if any(item.get("type")=="evaluation" and item.get("split") != "train_probe" for item in metrics): raise ValueError("ID/OOD evaluation appeared")
PY
    post_rc=$?
    set -e
    if (( post_rc == 0 )); then mv -f "$temporary" "$result"; else rm -f "$temporary"; rc=1; fi
  fi
fi
exit "$rc"
