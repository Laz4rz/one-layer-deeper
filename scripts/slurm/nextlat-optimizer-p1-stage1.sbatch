#!/usr/bin/env bash
#SBATCH --job-name=nextlat-opt-p1-s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:20:00
#SBATCH --no-requeue

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"

exec > >(tee "$RUN_ROOT/logs/stage1-batch.log") 2>&1
completed=0
on_exit() {
  local exit_code=$?
  if (( completed == 0 )); then
    printf '%s\n' "$exit_code" > "$RUN_ROOT/status/stage1.overall.exit-code"
    printf 'failed:%s\n' "$exit_code" > "$RUN_ROOT/status/stage1.execution-state.txt"
    printf 'forbidden:stage1-failed\n' > "$RUN_ROOT/status/stage2.execution-state.txt"
  fi
}
trap on_exit EXIT

[[ "${SLURM_RESTART_COUNT-0}" == 0 ]] || {
  echo "automatic replay/requeue is forbidden" >&2
  exit 1
}
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage1.slurm-job-id.txt"
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage1.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/stage2.execution-state.txt"
printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "slurm_restart_count=${SLURM_RESTART_COUNT-0}"
  echo "requested_gpus=8"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" --version
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - <<'PY'
import json
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
    raise RuntimeError("Stage 1 requires exactly eight visible CUDA GPUs")
names = [torch.cuda.get_device_name(index) for index in range(8)]
if any("H100" not in name for name in names):
    raise RuntimeError(f"Stage 1 requires eight H100 GPUs, observed {names}")
print(json.dumps({
    "torch": torch.__version__, "cuda_build": torch.version.cuda,
    "device_count": torch.cuda.device_count(), "devices": names,
}, sort_keys=True))
PY
} | tee "$RUN_ROOT/env/stage1-runtime.txt"

sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" \
  > "$RUN_ROOT/status/stage1.immutable-verify.txt"

env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" \
  "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import ast
import csv
import json
from collections import Counter
from pathlib import Path
import sys
from benchmark.validation import lint_submission_source
root = Path(sys.argv[1])
with (root / "configs/stage1-tasks.tsv").open(newline="") as handle:
    tasks = list(csv.DictReader(handle, delimiter="\t"))
if len(tasks) != 16 or len({task["run_id"] for task in tasks}) != 16:
    raise ValueError("Stage 1 requires exactly 16 unique tasks")
if Counter(task["config_id"] for task in tasks) != Counter({"A1": 4, "M1": 4, "L1": 4, "R0": 4}):
    raise ValueError("Stage-1 representative coverage changed")
if Counter(int(task["seed"]) for task in tasks) != Counter({613: 8, 617: 8}):
    raise ValueError("Stage-1 seed coverage changed")
if Counter((task["config_id"], int(task["seed"]), task["variant"]) for task in tasks) != Counter({
    (config, seed, variant): 1
    for config in ("A1", "M1", "L1", "R0")
    for seed in (613, 617)
    for variant in ("nextlat-full", "nextlat-zero")
}):
    raise ValueError("Stage-1 exact paired coverage changed")
for source in sorted({root / task["source"] for task in tasks}):
    ast.parse(source.read_text(), filename=str(source))
    lint_submission_source(source)
partition = json.loads((root / "configs/id-partition-attestation.json").read_text())
data_root = Path(partition["runtime_data_root"])
if sorted(path.name for path in data_root.iterdir()) != ["dataset_config.json", "test.jsonl", "train.jsonl"]:
    raise ValueError("runtime data root exposes confirmation or non-ID data")
if sum(1 for _ in (data_root / "test.jsonl").open()) != 100:
    raise ValueError("runtime development ID partition is not exactly 100 examples")
if Path(root / "partitions/confirmation-id.jsonl") in [Path(json.loads((root / task["manifest"]).read_text())["data"]["data_root"]) for task in tasks]:
    raise ValueError("confirmation partition was exposed by a manifest")
preflight = json.loads((root / "status/cpu-optimizer-contracts.json").read_text())
if not (
    preflight.get("status") == "passed" and preflight.get("launch_eligible") is True
    and preflight.get("device") == "cpu" and preflight.get("required_configuration_count") == 4
    and preflight.get("required_source_count") == 8
    and preflight.get("passed_configuration_count") == 8
    and preflight.get("failed_configuration_count") == 0
):
    raise ValueError("frozen CPU paired-source preflight is not launch eligible")
PY

# Fail closed before timed training unless every full/zero source performs one
# complete official-coverage optimizer step on an isolated actual CUDA device.
mkdir -p "$RUN_ROOT/status/cuda-preflight" "$RUN_ROOT/logs/cuda-preflight"
declare -a preflight_pids=()
while IFS=$'\t' read -r config_id optimizer_kind variant source_rel; do
  short=${variant#nextlat-}
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 \
    --mem=48G --gpus-per-task=1 \
    env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" \
    "$VENV_DIR/bin/python" \
    "$RUN_ROOT/scripts/validate-nextlat-optimizer-p1-contracts.py" check-source \
    --source "$RUN_ROOT/$source_rel" \
    --expected-config "$config_id" \
    --expected-kind "$optimizer_kind" \
    --device cuda \
    --output "$RUN_ROOT/status/cuda-preflight/${config_id}-${short}.json" \
    > "$RUN_ROOT/logs/cuda-preflight/${config_id}-${short}.log" 2>&1 &
  preflight_pids+=("$!")
done < <(awk -F '\t' 'NR > 1 && !seen[$2 FS $6]++ {print $2 "\t" $4 "\t" $6 "\t" $13}' \
  "$RUN_ROOT/configs/stage1-tasks.tsv")
[[ "${#preflight_pids[@]}" == 8 ]] || {
  echo "CUDA preflight requires exactly eight isolated paired sources" >&2
  exit 1
}
preflight_rc=0
for pid in "${preflight_pids[@]}"; do
  if ! wait "$pid"; then preflight_rc=1; fi
done
printf '%s\n' "$preflight_rc" > "$RUN_ROOT/status/cuda-preflight.exit-code"
(( preflight_rc == 0 )) || {
  echo "CUDA paired-source preflight failed; no timed training was started" >&2
  exit 1
}

export TELEMETRY_SCRIPT="$RUN_ROOT/scripts/nextlat-optimizer-p1-stage1-telemetry.py"
task_file="$RUN_ROOT/configs/stage1-tasks.tsv"
mapfile -t run_ids < <(tail -n +2 "$task_file" | cut -f1)
declare -A active=()
phase_rc=0
finished=""
for run_id in "${run_ids[@]}"; do
  while (( ${#active[@]} >= 8 )); do
    set +e
    wait -n -p finished
    wait_rc=$?
    set -e
    (( wait_rc == 0 )) || phase_rc=1
    unset 'active[$finished]'
  done
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 \
    --mem=64G --gpus-per-task=1 \
    "$RUN_ROOT/scripts/run-nextlat-optimizer-p1-stage1-worker.sh" "$task_file" "$run_id" &
  active[$!]=$run_id
done
while (( ${#active[@]} > 0 )); do
  set +e
  wait -n -p finished
  wait_rc=$?
  set -e
  (( wait_rc == 0 )) || phase_rc=1
  unset 'active[$finished]'
done
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/stage1.workers.exit-code"
(( phase_rc == 0 )) || {
  echo "one or more Stage-1 workers failed; analysis and every successor are forbidden" >&2
  exit 1
}

set +e
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" \
  "$RUN_ROOT/scripts/analyze-nextlat-optimizer-p1-stage1.py" --run-root "$RUN_ROOT" \
  | tee "$RUN_ROOT/logs/stage1-analysis.log"
analysis_rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/stage1.analysis.exit-code"
(( analysis_rc == 0 )) || {
  echo "fail-closed paired analysis failed; every successor is forbidden" >&2
  exit 1
}

printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/stage2.execution-state.txt"
printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"
printf '0\n' > "$RUN_ROOT/status/stage1.overall.exit-code"
printf 'completed:passed\n' > "$RUN_ROOT/status/stage1.execution-state.txt"
find "$RUN_ROOT/analysis" "$RUN_ROOT/results" "$RUN_ROOT/telemetry" \
  "$RUN_ROOT/checkpoints" "$RUN_ROOT/logs/runs" "$RUN_ROOT/status/runs" \
  "$RUN_ROOT/status/cuda-preflight" -type f -print0 \
  | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/stage1-output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/stage1-output-sha256.txt" \
  > "$RUN_ROOT/status/stage1-output-verify.txt"
completed=1
echo "Optimizer p1 paired Stage 1 completed; Stage 2 and hosted submission were not launched"
