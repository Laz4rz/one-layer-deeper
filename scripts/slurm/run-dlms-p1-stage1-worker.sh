#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

task_file=${1:?task TSV required}
run_id=${2:?run ID required}
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"

status="$RUN_ROOT/status/runs/${run_id}.exit-code"
mkdir -p "$(dirname "$status")"
rm -f "$status"
rc=1
write_status() {
  local temporary="${status}.tmp.$$"
  printf '%s\n' "$rc" > "$temporary"
  mv -f "$temporary" "$status"
}
trap write_status EXIT

eval "$("$VENV_DIR/bin/python" - "$task_file" "$run_id" <<'PY'
import csv, shlex, sys
with open(sys.argv[1], newline="") as handle:
    rows = [row for row in csv.DictReader(handle, delimiter="\t") if row["run_id"] == sys.argv[2]]
if len(rows) != 1:
    raise ValueError("worker requires exactly one matching task")
for key, value in rows[0].items():
    print(f"task_{key}={shlex.quote(value)}")
PY
)"
[[ "$task_run_id" == "$run_id" && "$task_stage" == "stage1" ]]
[[ "$task_role" == "broad-development-architecture-system-comparison" ]]
source_file="$RUN_ROOT/$task_source"
manifest_file="$RUN_ROOT/$task_manifest"
[[ -f "$source_file" && -f "$manifest_file" ]]
[[ "$(sha256sum "$source_file" | cut -d' ' -f1)" == "$task_source_sha256" ]]

log="$RUN_ROOT/logs/runs/${run_id}.log"
env_file="$RUN_ROOT/env/runs/${run_id}.txt"
official_result="$RUN_ROOT/results/runs/${run_id}.official.json"
telemetry_result="$RUN_ROOT/telemetry/runs/${run_id}.json"
component_trace="$RUN_ROOT/telemetry/components/${run_id}.jsonl"
optimizer_trace="$RUN_ROOT/telemetry/optimizer/${run_id}.jsonl"
monitor="$RUN_ROOT/telemetry/gpu/${run_id}.csv"
monitor_status="$RUN_ROOT/telemetry/gpu/${run_id}.status.json"
mkdir -p "$(dirname "$log")" "$(dirname "$env_file")" "$(dirname "$official_result")" \
  "$(dirname "$telemetry_result")" "$(dirname "$component_trace")" \
  "$(dirname "$optimizer_trace")" "$(dirname "$monitor")"
rm -f "$official_result" "$telemetry_result" "$component_trace" "$optimizer_trace" "$monitor" "$monitor_status"

export PATH="$VENV_DIR/bin:$PATH"
export PYTHONPATH="$RUN_ROOT/evaluator:$RUN_ROOT/scripts"
export PYTHONUNBUFFERED=1
unset LD_LIBRARY_PATH
short_id=$(printf '%s' "$run_id" | sha256sum | cut -c1-12)
export JOB_SCRATCH="/scratch/$USER/${SLURM_JOB_ID}/${short_id}"
export XDG_CACHE_HOME="$JOB_SCRATCH/xdg"
export TRITON_CACHE_DIR="$JOB_SCRATCH/triton"
export TORCHINDUCTOR_CACHE_DIR="$JOB_SCRATCH/torchinductor"
export TMPDIR="$JOB_SCRATCH/tmp"
export HF_HOME="$JOB_SCRATCH/huggingface"
mkdir -p "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR" "$HF_HOME"

{
  echo "run_id=$run_id"
  echo "stage=stage1-development"
  echo "method=$task_method"
  echo "role=$task_role"
  echo "config_id=$task_config_id"
  echo "pair_id=$task_pair_id"
  echo "seed=$task_seed"
  echo "depth=$task_depth"
  echo "width=$task_width"
  echo "heads=$task_heads"
  echo "batch_size=$task_batch_size"
  echo "source_sha256=$task_source_sha256"
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES-}"
  sha256sum "$task_file" "$source_file" "$manifest_file" \
    "$RUN_ROOT/scripts/dlms_p1_stage1_telemetry.py" "$RUN_ROOT/evaluator/benchmark/runner.py"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  python --version
  python - <<'PY'
import json, torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("worker requires exactly one visible CUDA GPU")
if "H100" not in torch.cuda.get_device_name(0):
    raise RuntimeError("worker requires an H100")
if torch.__version__ != "2.12.1+cu130":
    raise RuntimeError(f"wrong Torch build: {torch.__version__}")
print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}, sort_keys=True))
PY
} > "$env_file" 2>&1

cd "$RUN_ROOT/evaluator"
command=(python "$RUN_ROOT/scripts/dlms_p1_stage1_telemetry.py"
  --manifest "$manifest_file"
  --submission-file "$source_file"
  --run-id "$run_id"
  --method "$task_method"
  --seed "$task_seed"
  --batch-size "$task_batch_size"
  --expected-source-sha256 "$task_source_sha256"
  --official-result "$official_result"
  --telemetry-result "$telemetry_result"
  --component-trace "$component_trace"
  --optimizer-trace "$optimizer_trace"
  --trace-every 25)

set +e
"${command[@]}" > >(tee "$log") 2>&1 &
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
      IFS=, read -r _ app_uuid app_mem <<< "$app_line"
      gpu_uuid=${app_uuid//[[:space:]]/}; app_mem=${app_mem//[[:space:]]/}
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
wait "$runner_pid"; runner_rc=$?
wait "$monitor_pid"; monitor_rc=$?
set -e

set +e
python - "$monitor" "$monitor_status" "$run_id" "$monitor_rc" <<'PY'
import csv, hashlib, json, math, sys
from pathlib import Path
source, target = map(Path, sys.argv[1:3])
rows = list(csv.DictReader(source.open(newline="")))
valid = []
for row in rows:
    try:
        memory = float(row["process_memory_mib"]); epoch = float(row["poll_epoch"])
    except (TypeError, ValueError):
        continue
    if math.isfinite(memory) and memory > 0 and math.isfinite(epoch):
        valid.append((memory, row))
payload = {
    "schema_version": 1,
    "status": "passed" if int(sys.argv[4]) == 0 and len(valid) >= 2 else "failed",
    "run_id": sys.argv[3],
    "monitor_exit_code": int(sys.argv[4]),
    "sample_count": len(rows),
    "valid_samples": len(valid),
    "peak_process_memory_mib": max((item[0] for item in valid), default=0),
    "gpu_uuids": sorted({item[1]["gpu_uuid"] for item in valid}),
    "csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
}
temporary = target.with_name("." + target.name + ".tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
temporary.replace(target)
if payload["status"] != "passed":
    raise SystemExit(1)
PY
monitor_parse_rc=$?
set -e
if (( runner_rc != 0 || monitor_parse_rc != 0 )); then
  rc=$(( runner_rc != 0 ? runner_rc : monitor_parse_rc ))
  exit "$rc"
fi
[[ -s "$official_result" && -s "$telemetry_result" && -s "$component_trace" && -s "$optimizer_trace" ]]
python - "$official_result" "$telemetry_result" "$task_seed" "$task_batch_size" <<'PY'
import json, math, sys
from pathlib import Path
official, telemetry = (json.loads(Path(value).read_text()) for value in sys.argv[1:3])
seed = official["seeds"][0]
if int(seed["seed"]) != int(sys.argv[3]) or int(seed["training_batch_size"]) != int(sys.argv[4]):
    raise ValueError("result identity differs")
if int(seed["completed_training_steps"]) < 50:
    raise ValueError("operational minimum of 50 complete updates was not met")
if not 59.5 <= float(seed["training_seconds"]) <= 61.5:
    raise ValueError("official wall-clock accounting differs")
if not math.isfinite(float(seed["final_train_loss"])):
    raise ValueError("final train loss is not finite")
if set(seed.get("evaluation", {})) != {"test"} or int(seed["evaluation"]["test"]["example_count"]) != 100:
    raise ValueError("development-only official evaluation differs")
if telemetry["optimizer_state_roundtrip"]["status"] != "passed":
    raise ValueError("optimizer roundtrip failed")
if len(telemetry.get("posthoc_inference_diagnostics", [])) != 6:
    raise ValueError("post-hoc diagnostic coverage differs")
if telemetry.get("data_policy", {}).get("confirmation_present") is not False or telemetry.get("data_policy", {}).get("ood_present") is not False:
    raise ValueError("forbidden data appeared")
PY
rc=0
