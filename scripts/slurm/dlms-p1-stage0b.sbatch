#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#SBATCH --job-name=dlms-p1-stage0b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:35:00
#SBATCH --no-requeue

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"

exec > >(tee "$RUN_ROOT/logs/stage0b-batch.log") 2>&1
completed=0
on_exit() {
  local exit_code=$?
  if (( completed == 0 )); then
    (( exit_code != 0 )) || exit_code=1
    printf '%s\n' "$exit_code" > "$RUN_ROOT/status/stage0b.overall.exit-code"
    printf 'failed:%s\n' "$exit_code" > "$RUN_ROOT/status/stage0b.execution-state.txt"
    if [[ -e "$RUN_ROOT/status/stage1.execution-state.txt" ]]; then
      printf 'materialized:invalidated-by-stage0b-failure:not-submitted\n' > "$RUN_ROOT/status/stage1.execution-state.txt"
    fi
  fi
}
trap on_exit EXIT

[[ "${SLURM_RESTART_COUNT-0}" == 0 ]] || { echo "automatic replay/requeue is forbidden" >&2; exit 1; }
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage0b.slurm-job-id.txt"
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage0b.execution-state.txt"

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
    raise RuntimeError("Stage 0B requires exactly eight visible CUDA GPUs")
names = [torch.cuda.get_device_name(index) for index in range(8)]
if any("H100" not in name for name in names):
    raise RuntimeError(f"Stage 0B requires eight H100 GPUs, observed {names}")
if torch.__version__ != "2.12.1+cu130":
    raise RuntimeError(f"wrong Torch build: {torch.__version__}")
print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "devices": names}, sort_keys=True))
PY
} | tee "$RUN_ROOT/env/stage0b-runtime.txt"
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/stage0b-inherited-immutable-verify.txt"
sha256sum -c "$RUN_ROOT/env/stage0b-immutable-sha256.txt" > "$RUN_ROOT/status/stage0b-allocation-immutable-verify.txt"
sha256sum -c "$RUN_ROOT/env/stage0b-post-repair-baseline-sha256.txt" > "$RUN_ROOT/status/stage0b-predecessor-output-verify.txt"

env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator:$RUN_ROOT/scripts" \
  "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import csv, json, sys
from collections import Counter
from pathlib import Path
from dlms_p1_campaign import METHODS, BATCHES, STAGE0B_SEEDS, sha256, validate_train_only_root
root = Path(sys.argv[1])
task_path = root / "configs/stage0b-tasks.tsv"
with task_path.open(newline="") as handle:
    tasks = list(csv.DictReader(handle, delimiter="\t"))
if len(tasks) != 96 or len({task["run_id"] for task in tasks}) != 96:
    raise ValueError("Stage 0B requires exactly 96 unique tasks")
if Counter(task["method"] for task in tasks) != Counter({"plain": 48, "loopholing": 48}):
    raise ValueError("Stage 0B method coverage changed")
if Counter(int(task["seed"]) for task in tasks) != Counter({1019: 48, 1021: 48}):
    raise ValueError("Stage 0B seed coverage changed")
if Counter(int(task["batch_size"]) for task in tasks) != Counter({64: 32, 128: 32, 256: 32}):
    raise ValueError("Stage 0B batch coverage changed")
if len({task["config_id"] for task in tasks}) != 48:
    raise ValueError("Stage 0B requires 48 standalone source configurations")
graph = json.loads((root / "configs/stage0b-graph.json").read_text())
if not (graph.get("status") == "materialized-not-submitted" and graph.get("task_file_sha256") == sha256(task_path)
        and graph.get("training_runs") == 96 and graph.get("unique_sources") == 48
        and graph.get("automatic_submission") is False):
    raise ValueError("Stage 0B graph is not launch eligible")
preflight = json.loads((root / "status/stage0b-cpu-contracts.json").read_text())
if not (preflight.get("status") == "passed" and preflight.get("launch_eligible") is True
        and preflight.get("device") == "cpu" and preflight.get("configuration_count") == 48
        and preflight.get("passed_configuration_count") == 48 and preflight.get("failed_configuration_count") == 0
        and preflight.get("task_file_sha256") == sha256(task_path)):
    raise ValueError("Stage 0B CPU contracts are not launch eligible")
policy = json.loads((root / "configs/stage0b-selection-policy.json").read_text())
if policy.get("data_policy") != {"physical_files": ["dataset_config.json", "train.jsonl", "train_probe.jsonl"],
                                  "development_loaded": False, "confirmation_loaded": False, "ood_loaded": False}:
    raise ValueError("Stage 0B train-only policy changed")
validate_train_only_root(root / "evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123")
if any((root / "status/runs" / f"{task['run_id']}.exit-code").exists() for task in tasks):
    raise ValueError("Stage 0B has pre-existing worker lifecycle artifacts")
PY

# Every one of the 48 standalone sources must pass a complete isolated CUDA
# optimizer step before the first timed training process is started.
mkdir -p "$RUN_ROOT/status/stage0b-cuda-preflight" "$RUN_ROOT/logs/stage0b-cuda-preflight"
mapfile -t configs < <(tail -n +2 "$RUN_ROOT/configs/stage0b-tasks.tsv" | cut -f3 | sort -u)
[[ "${#configs[@]}" == 48 ]] || { echo "Stage 0B CUDA preflight source count changed" >&2; exit 1; }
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
    --run-root "$RUN_ROOT" --task-file "$RUN_ROOT/configs/stage0b-tasks.tsv" \
    --config-id "$config" --device cuda \
    --output "$RUN_ROOT/status/stage0b-cuda-preflight/${config}.json" \
    > "$RUN_ROOT/logs/stage0b-cuda-preflight/${config}.log" 2>&1 &
  preflight_active[$!]=$config
done
while (( ${#preflight_active[@]} > 0 )); do
  set +e; wait -n -p finished; wait_rc=$?; set -e
  (( wait_rc == 0 )) || preflight_rc=1
  unset 'preflight_active[$finished]'
done
printf '%s\n' "$preflight_rc" > "$RUN_ROOT/status/stage0b-cuda-preflight.exit-code"
(( preflight_rc == 0 )) || { echo "Stage 0B CUDA preflight failed; timed training was not started" >&2; exit 1; }

# Twelve waves of at most eight isolated one-H100 official 60-second runs.
task_file="$RUN_ROOT/configs/stage0b-tasks.tsv"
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
    "$RUN_ROOT/scripts/run-dlms-p1-stage0b-worker.sh" "$task_file" "$run_id" &
  active[$!]=$run_id
done
while (( ${#active[@]} > 0 )); do
  set +e; wait -n -p finished; wait_rc=$?; set -e
  (( wait_rc == 0 )) || phase_rc=1
  unset 'active[$finished]'
done
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/stage0b.workers.exit-code"
(( phase_rc == 0 )) || { echo "one or more Stage 0B workers failed; analysis and Stage 1 are forbidden" >&2; exit 1; }

set +e
env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/scripts" \
  "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/analyze-dlms-p1-stage0b.py" \
  --run-root "$RUN_ROOT" --policy "$RUN_ROOT/configs/stage0b-selection-policy.json" \
  --output "$RUN_ROOT/analysis/stage0b-train-only-summary.json" \
  --selection-output "$RUN_ROOT/configs/stage0b-selected-systems.json" \
  > "$RUN_ROOT/logs/stage0b-analysis.log" 2>&1
analysis_rc=$?
set -e
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/stage0b.analysis.exit-code"
(( analysis_rc == 0 )) || { echo "fail-closed Stage 0B analysis failed; Stage 1 is forbidden" >&2; exit 1; }

env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/scripts" \
  "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/materialize-dlms-p1-stage1.py" \
  --run-root "$RUN_ROOT" --selection "$RUN_ROOT/configs/stage0b-selected-systems.json" \
  --policy "$RUN_ROOT/configs/stage0b-selection-policy.json" \
  > "$RUN_ROOT/logs/stage1-materialization.log"

# Stage 1 remains inert. Materialization itself AST-parses every transformed
# source and binds all source/task/graph hashes; no Stage-1 CUDA contract,
# worker, srun, sbatch, or training process is issued here.
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
graph = json.loads((root / "configs/stage1-graph.json").read_text())
if not (
    graph.get("status") == "materialized-not-submitted"
    and graph.get("automatic_submission") is False
    and graph.get("development_present") is False
    and graph.get("confirmation_present") is False
    and graph.get("ood_present") is False
    and int(graph.get("training_runs", 0)) <= 96
    and int(graph.get("unique_sources", 0)) <= 48
):
    raise ValueError("Stage 1 materialization graph failed")
PY
printf 'materialized:not-submitted\n' > "$RUN_ROOT/status/stage1.execution-state.txt"
printf '0\n' > "$RUN_ROOT/status/stage0b.overall.exit-code"
printf 'completed:passed-stage1-materialized-not-submitted\n' > "$RUN_ROOT/status/stage0b.execution-state.txt"

{
  find "$RUN_ROOT/results/runs" "$RUN_ROOT/logs/runs" "$RUN_ROOT/env/runs" \
    "$RUN_ROOT/status/runs" "$RUN_ROOT/telemetry/runs" "$RUN_ROOT/telemetry/components" \
    "$RUN_ROOT/telemetry/optimizer" "$RUN_ROOT/telemetry/gpu" -type f -name '0b-*' -print0
  find "$RUN_ROOT/status/stage0b-cuda-preflight" "$RUN_ROOT/logs/stage0b-cuda-preflight" -type f -print0
  find "$RUN_ROOT/analysis" -maxdepth 1 -type f -name 'stage0b-*' -print0
  find "$RUN_ROOT/configs" -maxdepth 1 -type f \( -name 'stage0b-selected-systems.json' -o -name 'stage1-*' \) -print0
  find "$RUN_ROOT/configs/source-attestations" -type f -name 'stage1-*' -print0
  find "$RUN_ROOT/submissions/stage1" "$RUN_ROOT/manifests" -type f \( -path '*/submissions/stage1/*' -o -name 'stage1-*' \) -print0
  find "$RUN_ROOT/status" -maxdepth 1 -type f \( -name 'stage0b-cuda-preflight.exit-code' -o -name 'stage0b.workers.exit-code' -o -name 'stage0b.analysis.exit-code' -o -name 'stage0b.overall.exit-code' -o -name 'stage0b.execution-state.txt' -o -name 'stage1*' \) -print0
  find "$RUN_ROOT/logs" -maxdepth 1 -type f \( -name 'stage0b-analysis.log' -o -name 'stage1-*' \) -print0
} | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/stage0b-and-materialized-stage1-output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/stage0b-and-materialized-stage1-output-sha256.txt" \
  > "$RUN_ROOT/status/stage0b-and-materialized-stage1-output-verify.txt"
completed=1
echo "DLMS p1 Stage 0B passed; selected-system Stage 1 was materialized but not submitted"
