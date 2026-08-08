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
mkdir -p "$(dirname "$log")" "$(dirname "$status")" "$(dirname "$result")" "$(dirname "$env_file")"
rm -f "$status" "$result"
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
  sha256sum "$task_file" "$source_file" "$manifest_file" \
    "$RUN_ROOT/evaluator/benchmark/runner.py"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  python --version
  python - <<'PY'
import json
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("each isolated worker requires exactly one visible CUDA GPU")
print(json.dumps({
    "torch": torch.__version__,
    "cuda_build": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
}, sort_keys=True))
PY
} > "$env_file" 2>&1

cd "$RUN_ROOT/evaluator"
set +e
python -m benchmark.runner \
  --manifest "$manifest_file" \
  --submission-file "$source_file" \
  --include-structured-metrics \
  2>&1 | tee "$log"
runner_rc=${PIPESTATUS[0]}
set -e
if (( runner_rc != 0 )); then
  rc=$runner_rc
  exit "$rc"
fi

result_count=$(grep -c '^RESULT_JSON=' "$log" || true)
[[ "$result_count" == 1 ]] || {
  echo "expected exactly one RESULT_JSON line, found $result_count" >&2
  exit 1
}
temporary="${result}.tmp.$$"
sed -n 's/^RESULT_JSON=//p' "$log" > "$temporary"
python - "$temporary" "$seed" "$optimizer_kind" <<'PY'
import json
import math
from pathlib import Path
import sys

path = Path(sys.argv[1])
expected_seed = int(sys.argv[2])
kind = sys.argv[3]
expected_state = {
    "fused_adamw": 31_000_159,
    "muon": 15_550_020,
    "lion": 15_500_052,
    "radam": 31_000_159,
}[kind]
result = json.loads(path.read_text())
if len(result.get("seeds", [])) != 1:
    raise ValueError("official result must contain exactly one seed")
seed = result["seeds"][0]
if int(seed["seed"]) != expected_seed:
    raise ValueError("official result seed differs")
if int(seed["completed_training_steps"]) < 2:
    raise ValueError("fewer than two training steps completed")
seconds = float(seed["training_seconds"])
if not math.isfinite(seconds) or not 59.5 <= seconds <= 61.5:
    raise ValueError(f"training budget differs: {seconds}")
if int(seed["optimizer_state_elements_after_first_step"]) != expected_state:
    raise ValueError("official optimizer state count differs")
if not math.isfinite(float(seed["final_train_loss"])):
    raise ValueError("training loss is non-finite")
if set(seed.get("evaluation", {})) != {"train_probe"}:
    raise ValueError("runtime evaluation was not train-probe-only")
metrics = result.get("structured_metrics", [])
if any(
    item.get("type") == "evaluation" and item.get("split") != "train_probe"
    for item in metrics
):
    raise ValueError("ID/OOD evaluation appeared")
PY
mv -f "$temporary" "$result"
rc=0
