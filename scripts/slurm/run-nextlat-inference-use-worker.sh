#!/usr/bin/env bash
set -euo pipefail

checkpoint_id=${1:?checkpoint id required}
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"

status="$RUN_ROOT/status/workers/${checkpoint_id}.exit-code"
result="$RUN_ROOT/results/workers/${checkpoint_id}.json"
log="$RUN_ROOT/logs/workers/${checkpoint_id}.log"
env_file="$RUN_ROOT/env/${checkpoint_id}.txt"
[[ ! -e "$status" && ! -e "$result" ]] || {
  echo "refusing to overwrite worker state for $checkpoint_id" >&2
  exit 1
}

export PATH="$VENV_DIR/bin:$PATH"
export PYTHONPATH="$RUN_ROOT/evaluator"
export PYTHONUNBUFFERED=1
unset LD_LIBRARY_PATH
export JOB_SCRATCH="/scratch/$USER/${SLURM_JOB_ID}/${checkpoint_id}"
export XDG_CACHE_HOME="$JOB_SCRATCH/xdg"
export TRITON_CACHE_DIR="$JOB_SCRATCH/triton"
export TORCHINDUCTOR_CACHE_DIR="$JOB_SCRATCH/torchinductor"
export TMPDIR="$JOB_SCRATCH/tmp"
mkdir -p "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR"

{
  echo "checkpoint_id=$checkpoint_id"
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES-}"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  python --version
  python - <<'PY'
import json
import torch
print(json.dumps({
    "torch": torch.__version__,
    "cuda_build": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "cuda_device_count": torch.cuda.device_count(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}, sort_keys=True))
PY
} > "$env_file" 2>&1

set +e
python "$RUN_ROOT/scripts/nextlat-inference-use-worker.py" \
  --run-root "$RUN_ROOT" --checkpoint-id "$checkpoint_id" --output "$result" \
  > >(tee "$log") 2>&1
rc=$?
set -e
temporary="${status}.tmp.$$"
printf '%s\n' "$rc" > "$temporary"
mv -f "$temporary" "$status"
exit "$rc"
