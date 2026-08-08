#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#SBATCH --job-name=dlms-p1-stage1-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:45:00
#SBATCH --no-requeue

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"

exec > >(tee "$RUN_ROOT/logs/stage1-development-batch.log") 2>&1
completed=0
on_exit() {
  local exit_code=$?
  if (( completed == 0 )); then
    (( exit_code != 0 )) || exit_code=1
    printf '%s\n' "$exit_code" > "$RUN_ROOT/status/stage1-development.overall.exit-code"
    printf 'failed:%s\n' "$exit_code" > "$RUN_ROOT/status/stage1-development.execution-state.txt"
  fi
}
trap on_exit EXIT

[[ "${SLURM_RESTART_COUNT-0}" == 0 ]] || { echo "automatic replay/requeue is forbidden" >&2; exit 1; }
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage1-development.slurm-job-id.txt"
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage1-development.execution-state.txt"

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
    raise RuntimeError("Stage 1 requires exactly eight visible CUDA GPUs")
names = [torch.cuda.get_device_name(index) for index in range(8)]
if any("H100" not in name for name in names):
    raise RuntimeError(f"Stage 1 requires eight H100 GPUs, observed {names}")
if torch.__version__ != "2.12.1+cu130":
    raise RuntimeError(f"wrong Torch build: {torch.__version__}")
print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "devices": names}, sort_keys=True))
PY
} | tee "$RUN_ROOT/env/stage1-development-runtime.txt"
sha256sum -c "$RUN_ROOT/env/stage0b-and-materialized-stage1-output-sha256.txt" > "$RUN_ROOT/status/stage1-development-predecessor-output-verify.txt"
sha256sum -c "$RUN_ROOT/env/stage1-development-immutable-sha256.txt" > "$RUN_ROOT/status/stage1-development-allocation-immutable-verify.txt"

env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator:$RUN_ROOT/scripts" \
  "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import csv, json, sys
from collections import Counter
from pathlib import Path
from dlms_p1_campaign import sha256
root = Path(sys.argv[1])
task_path = root / "configs/stage1-development-tasks.tsv"
with task_path.open(newline="") as handle:
    tasks = list(csv.DictReader(handle, delimiter="\t"))
if len(tasks) != 96 or len({task["run_id"] for task in tasks}) != 96:
    raise ValueError("Stage 1 requires exactly 96 unique tasks")
if Counter(task["method"] for task in tasks) != Counter({"plain": 48, "loopholing": 48}):
    raise ValueError("Stage-1 method coverage changed")
if Counter(int(task["seed"]) for task in tasks) != Counter({1031: 48, 1033: 48}):
    raise ValueError("Stage-1 seed coverage changed")
if len({task["config_id"] for task in tasks}) != 48 or len({task["pair_id"] for task in tasks}) != 48:
    raise ValueError("Stage-1 standalone source/pair coverage changed")
graph = json.loads((root / "configs/stage1-development-launch-graph.json").read_text())
materialized_tasks = root / "configs/stage1-tasks.tsv"
materialized_graph = root / "configs/stage1-graph.json"
if not (graph.get("status") == "prepared-not-submitted" and graph.get("launch_task_file_sha256") == sha256(task_path)
        and graph.get("materialized_task_file_sha256") == sha256(materialized_tasks)
        and graph.get("materialized_graph_sha256") == sha256(materialized_graph)
        and graph.get("automatic_confirmation") is False and graph.get("automatic_ood") is False
        and graph.get("automatic_hosted") is False and graph.get("automatic_successor") is False):
    raise ValueError("Stage-1 launch graph is not launch eligible")
preflight = json.loads((root / "status/stage1-development-cpu-contracts.json").read_text())
if not (preflight.get("status") == "passed" and preflight.get("launch_eligible") is True
        and preflight.get("device") == "cpu" and preflight.get("configuration_count") == 48
        and preflight.get("passed_configuration_count") == 48 and preflight.get("failed_configuration_count") == 0
        and preflight.get("task_file_sha256") == sha256(task_path)):
    raise ValueError("Stage-1 CPU contracts are not launch eligible")
data = root / "data/stage1-development-id"
files = sorted(path.name for path in data.iterdir() if path.is_file())
if files != ["dataset_config.json", "test.jsonl", "train.jsonl"]:
    raise ValueError("Stage-1 data projection exposes confirmation or OOD")
if sum(1 for _ in (data / "train.jsonl").open()) != 600 or sum(1 for _ in (data / "test.jsonl").open()) != 100:
    raise ValueError("Stage-1 train/development counts changed")
if any((root / "status/runs" / f"{task['run_id']}.exit-code").exists() for task in tasks):
    raise ValueError("Stage 1 has pre-existing worker lifecycle artifacts")
PY

# Every one of the 48 standalone sources completes an isolated CUDA optimizer
# step and exact state roundtrip before any timed process starts.
mkdir -p "$RUN_ROOT/status/stage1-development-cuda-preflight" "$RUN_ROOT/logs/stage1-development-cuda-preflight"
mapfile -t configs < <(tail -n +2 "$RUN_ROOT/configs/stage1-development-tasks.tsv" | cut -f3 | sort -u)
[[ "${#configs[@]}" == 48 ]] || { echo "Stage-1 CUDA preflight source count changed" >&2; exit 1; }
declare -A preflight_active=()
preflight_rc=0
finished=""
for config in "${configs[@]}"; do
  while (( ${#preflight_active[@]} >= 8 )); do
    set +e; wait -n -p finished; wait_rc=$?; set -e
    (( wait_rc == 0 )) || preflight_rc=1
    unset 'preflight_active[$finished]'
  done
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --gpus-per-task=1 \
    env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator:$RUN_ROOT/scripts" \
    "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/validate-dlms-p1-campaign.py" check-source \
    --run-root "$RUN_ROOT" --task-file "$RUN_ROOT/configs/stage1-development-tasks.tsv" \
    --config-id "$config" --device cuda \
    --output "$RUN_ROOT/status/stage1-development-cuda-preflight/${config}.json" \
    > "$RUN_ROOT/logs/stage1-development-cuda-preflight/${config}.log" 2>&1 &
  preflight_active[$!]=$config
done
while (( ${#preflight_active[@]} > 0 )); do
  set +e; wait -n -p finished; wait_rc=$?; set -e
  (( wait_rc == 0 )) || preflight_rc=1
  unset 'preflight_active[$finished]'
done
printf '%s\n' "$preflight_rc" > "$RUN_ROOT/status/stage1-development-cuda-preflight.exit-code"
(( preflight_rc == 0 )) || { echo "Stage-1 CUDA preflight failed; timed training was not started" >&2; exit 1; }

# Twelve waves of at most eight isolated official 60-second H100 runs.
task_file="$RUN_ROOT/configs/stage1-development-tasks.tsv"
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
    "$RUN_ROOT/scripts/run-dlms-p1-stage1-worker.sh" "$task_file" "$run_id" &
  active[$!]=$run_id
done
while (( ${#active[@]} > 0 )); do
  set +e; wait -n -p finished; wait_rc=$?; set -e
  (( wait_rc == 0 )) || phase_rc=1
  unset 'active[$finished]'
done
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/stage1-development.workers.exit-code"
(( phase_rc == 0 )) || { echo "one or more Stage-1 workers failed; analysis and successors are forbidden" >&2; exit 1; }

set +e
env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/scripts" \
  "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/analyze-dlms-p1-stage1-development.py" \
  --run-root "$RUN_ROOT" --policy "$RUN_ROOT/configs/stage1-development-policy.json" \
  --output "$RUN_ROOT/analysis/stage1-development-summary.json" \
  > "$RUN_ROOT/logs/stage1-development-analysis.log" 2>&1
analysis_rc=$?
set -e
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/stage1-development.analysis.exit-code"
(( analysis_rc == 0 )) || { echo "fail-closed Stage-1 analysis failed; all successors are forbidden" >&2; exit 1; }

# This allocation has no command for a PAD/rate successor, confirmation, OOD,
# or hosted submission. Finalize explicit lifecycle markers from the audited
# selection result, without launching anything.
advanced_cells=$(env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - "$RUN_ROOT/analysis/stage1-development-summary.json" <<'PY'
import json, sys
summary = json.load(open(sys.argv[1], encoding="utf-8"))
advanced = int(summary.get("selection", {}).get("advanced_cell_count", -1))
if summary.get("status") != "passed" or advanced not in (0, 1):
    raise ValueError("Stage-1 analysis is not lifecycle-finalizable")
print(advanced)
PY
)
if [[ "$advanced_cells" == 0 ]]; then
  pad_rate_state='not-warranted:not-materialized:not-launched'
  final_state='completed:passed-no-cell-advanced'
else
  pad_rate_state='warranted:not-materialized:not-launched'
  final_state='completed:passed-one-cell-advanced-no-successor-launched'
fi
printf '%s\n' "$pad_rate_state" > "$RUN_ROOT/status/stage1-pad-rate-followup.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/confirmation.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/ood.execution-state.txt"
printf 'not-submitted\n' > "$RUN_ROOT/status/hosted.execution-state.txt"
printf '0\n' > "$RUN_ROOT/status/stage1-development.overall.exit-code"
printf '%s\n' "$final_state" > "$RUN_ROOT/status/stage1-development.execution-state.txt"

{
  find "$RUN_ROOT/results/runs" "$RUN_ROOT/logs/runs" "$RUN_ROOT/env/runs" \
    "$RUN_ROOT/status/runs" "$RUN_ROOT/telemetry/runs" "$RUN_ROOT/telemetry/components" \
    "$RUN_ROOT/telemetry/optimizer" "$RUN_ROOT/telemetry/gpu" -type f -name 's1-*' -print0
  find "$RUN_ROOT/status/stage1-development-cuda-preflight" "$RUN_ROOT/logs/stage1-development-cuda-preflight" -type f -print0
  find "$RUN_ROOT/analysis" -maxdepth 1 -type f -name 'stage1-development-*' -print0
  find "$RUN_ROOT/status" -maxdepth 1 -type f \( -name 'stage1-development-cuda-preflight.exit-code' -o -name 'stage1-development.workers.exit-code' -o -name 'stage1-development.analysis.exit-code' -o -name 'stage1-development.overall.exit-code' -o -name 'stage1-development.execution-state.txt' -o -name 'stage1-pad-rate-followup.execution-state.txt' -o -name 'confirmation.execution-state.txt' -o -name 'ood.execution-state.txt' -o -name 'hosted.execution-state.txt' \) -print0
} | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/stage1-development-output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/stage1-development-output-sha256.txt" > "$RUN_ROOT/status/stage1-development-output-verify.txt"
completed=1
echo "DLMS p1 Stage-1 development comparison passed; no successor was launched"
