#!/usr/bin/env bash
#SBATCH --job-name=nextlat-bo-confirm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:25:00
#SBATCH --no-requeue

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"
exec > >(tee "$RUN_ROOT/logs/confirmation-batch.log") 2>&1
completed=0
on_exit() {
  local exit_code=$?
  if (( completed == 0 )); then
    printf '%s\n' "$exit_code" > "$RUN_ROOT/status/confirmation.overall.exit-code"
    printf 'failed:%s\n' "$exit_code" > "$RUN_ROOT/status/confirmation.execution-state.txt"
    printf 'forbidden:confirmation-execution-failed\n' > "$RUN_ROOT/status/final-replication.execution-state.txt"
    printf 'forbidden:confirmation-execution-failed\n' > "$RUN_ROOT/status/ood.execution-state.txt"
  fi
}
trap on_exit EXIT

[[ "${SLURM_RESTART_COUNT-0}" == 0 ]] || { echo 'automatic replay/requeue forbidden' >&2; exit 1; }
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/confirmation.slurm-job-id.txt"
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/confirmation.execution-state.txt"
printf 'pending-confirmation:not-materialized\n' > "$RUN_ROOT/status/final-replication.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/ood.execution-state.txt"
printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"
[[ ! -e "$RUN_ROOT/final-replication" ]] || { echo 'final replication exists before confirmation' >&2; exit 1; }

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "slurm_restart_count=${SLURM_RESTART_COUNT-0}"
  echo requested_gpus=8
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - <<'PY'
import json, torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
    raise RuntimeError("confirmation requires exactly eight visible CUDA GPUs")
names = [torch.cuda.get_device_name(index) for index in range(8)]
if any("H100" not in name for name in names):
    raise RuntimeError(f"confirmation requires eight H100 GPUs: {names}")
print(json.dumps({"torch": torch.__version__, "cuda_build": torch.version.cuda,
                  "device_count": 8, "devices": names}, sort_keys=True))
PY
} | tee "$RUN_ROOT/env/confirmation-runtime.txt"
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/confirmation.immutable-verify.txt"

env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import ast, csv, json, sys
from collections import Counter
from pathlib import Path
from benchmark.validation import lint_submission_source
root = Path(sys.argv[1])
task_path = root / "configs/batch-optimizer-confirmation-tasks.tsv"
with task_path.open(newline="") as handle:
    tasks = list(csv.DictReader(handle, delimiter="\t"))
expected = Counter((seed, variant) for seed in (887, 907, 911, 919)
                   for variant in ("nextlat-full", "nextlat-zero"))
if len(tasks) != 8 or len({task["run_id"] for task in tasks}) != 8:
    raise ValueError("requires exactly eight unique confirmation tasks")
if Counter((int(task["seed"]), task["variant"]) for task in tasks) != expected:
    raise ValueError("fresh confirmation seed/full-zero coverage changed")
if any(task["config_id"] != "U-b128-lr06" or int(task["batch_size"]) != 128
       or float(task["learning_rate"]) != 0.0006 for task in tasks):
    raise ValueError("sole advancing cell identity changed")
sources = sorted({root / task["source"] for task in tasks})
if len(sources) != 2:
    raise ValueError("requires exactly two standalone paired sources")
for source in sources:
    ast.parse(source.read_text(), filename=str(source))
    lint_submission_source(source)
partition = json.loads((root / "configs/confirmation-partition-attestation.json").read_text())
data = Path(partition["runtime_data_root"])
if sorted(path.name for path in data.iterdir()) != ["dataset_config.json", "test.jsonl", "train.jsonl"]:
    raise ValueError("runtime data exposes development, OOD, or unexpected data")
if sum(1 for _ in (data / "train.jsonl").open()) != 600 or sum(1 for _ in (data / "test.jsonl").open()) != 50:
    raise ValueError("frozen train/confirmation coverage changed")
if partition.get("development_examples_present") != 0 or partition.get("ood_examples_present") != 0:
    raise ValueError("development or OOD examples are present")
for task in tasks:
    if Path(json.loads((root / task["manifest"]).read_text())["data"]["data_root"]) != data:
        raise ValueError("manifest does not use confirmation-only data")
cpu = json.loads((root / "status/cpu-optimizer-contracts.json").read_text())
if not (cpu.get("status") == "passed" and cpu.get("launch_eligible") is True
        and cpu.get("required_configuration_count") == 1
        and cpu.get("required_source_count") == 2
        and cpu.get("passed_source_count") == 2 and cpu.get("failed_source_count") == 0):
    raise ValueError("CPU paired-source contracts are not launch eligible")
PY

mkdir -p "$RUN_ROOT/status/cuda-preflight" "$RUN_ROOT/logs/cuda-preflight"
declare -a preflight_pids=()
while IFS=$'\t' read -r source_id config_id kind batch lr source_rel; do
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --gpus-per-task=1 \
    env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" "$VENV_DIR/bin/python" \
    "$RUN_ROOT/scripts/validate-nextlat-batch-optimizer-confirmation-contracts.py" check-source \
    --source "$RUN_ROOT/$source_rel" --expected-config "$config_id" --expected-kind "$kind" \
    --expected-batch "$batch" --expected-lr "$lr" --device cuda \
    --output "$RUN_ROOT/status/cuda-preflight/${source_id}.json" \
    > "$RUN_ROOT/logs/cuda-preflight/${source_id}.log" 2>&1 &
  preflight_pids+=("$!")
done < <(awk -F '\t' 'NR>1 && !seen[$3]++ {print $3 "\t" $4 "\t" $6 "\t" $7 "\t" $12 "\t" $24}' "$RUN_ROOT/configs/batch-optimizer-confirmation-tasks.tsv")
[[ ${#preflight_pids[@]} == 2 ]] || { echo 'CUDA preflight requires exactly two sources' >&2; exit 1; }
preflight_rc=0
for pid in "${preflight_pids[@]}"; do if ! wait "$pid"; then preflight_rc=1; fi; done
printf '%s\n' "$preflight_rc" > "$RUN_ROOT/status/cuda-preflight.exit-code"
(( preflight_rc == 0 )) || { echo 'CUDA source preflight failed; no timed run started' >&2; exit 1; }

export TELEMETRY_SCRIPT="$RUN_ROOT/scripts/nextlat-batch-optimizer-confirmation-telemetry.py"
task_file="$RUN_ROOT/configs/batch-optimizer-confirmation-tasks.tsv"
mapfile -t run_ids < <(tail -n +2 "$task_file" | cut -f1)
declare -A active=()
phase_rc=0
finished=''
for run_id in "${run_ids[@]}"; do
  while (( ${#active[@]} >= 8 )); do
    set +e; wait -n -p finished; wait_rc=$?; set -e
    (( wait_rc == 0 )) || phase_rc=1
    unset 'active[$finished]'
  done
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 \
    "$RUN_ROOT/scripts/run-nextlat-batch-optimizer-confirmation-worker.sh" "$task_file" "$run_id" &
  active[$!]=$run_id
done
while (( ${#active[@]} > 0 )); do
  set +e; wait -n -p finished; wait_rc=$?; set -e
  (( wait_rc == 0 )) || phase_rc=1
  unset 'active[$finished]'
done
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/confirmation.workers.exit-code"
(( phase_rc == 0 )) || { echo 'worker failure; analysis and replication forbidden' >&2; exit 1; }

set +e
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" \
  "$RUN_ROOT/scripts/analyze-nextlat-batch-optimizer-confirmation.py" --run-root "$RUN_ROOT" \
  | tee "$RUN_ROOT/logs/confirmation-analysis.log"
analysis_rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/confirmation.analysis.exit-code"
(( analysis_rc == 0 )) || { echo 'fail-closed confirmation analysis failed' >&2; exit 1; }
confirmation_status=$(env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - "$RUN_ROOT/analysis/batch-optimizer-confirmation.json" <<'PY'
import json, sys
value = json.load(open(sys.argv[1]))
if value["confirmation_status"] not in ("passed", "stopped-failed-gates"):
    raise ValueError("unknown confirmation status")
print(value["confirmation_status"])
PY
)

if [[ "$confirmation_status" == passed ]]; then
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" \
    "$RUN_ROOT/scripts/materialize-nextlat-batch-optimizer-final-replication.py" \
    --confirmation-root "$RUN_ROOT" | tee "$RUN_ROOT/logs/final-replication-materialization.log"
  [[ "$(cat "$RUN_ROOT/final-replication/status/execution-state.txt")" == 'materialized:not-launched' ]]
  [[ "$(cat "$RUN_ROOT/final-replication/status/slurm-job-id.txt")" == 'not-submitted' ]]
  sha256sum -c "$RUN_ROOT/final-replication/env/immutable-sha256.txt" \
    > "$RUN_ROOT/status/final-replication-immutable-verify.txt"
  printf 'materialized:not-launched\n' > "$RUN_ROOT/status/final-replication.execution-state.txt"
else
  [[ ! -e "$RUN_ROOT/final-replication" ]] || { echo 'failed confirmation materialized replication' >&2; exit 1; }
  printf 'not-materialized:confirmation-failed-gates\n' > "$RUN_ROOT/status/final-replication.execution-state.txt"
fi
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/ood.execution-state.txt"
printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"
printf '0\n' > "$RUN_ROOT/status/confirmation.overall.exit-code"
printf 'completed:%s\n' "$confirmation_status" > "$RUN_ROOT/status/confirmation.execution-state.txt"
{
  find "$RUN_ROOT/analysis" "$RUN_ROOT/results" "$RUN_ROOT/telemetry" "$RUN_ROOT/checkpoints" \
    "$RUN_ROOT/logs/runs" "$RUN_ROOT/status/runs" "$RUN_ROOT/status/cuda-preflight" -type f -print0
  [[ ! -d "$RUN_ROOT/final-replication" ]] || find "$RUN_ROOT/final-replication" -type f -print0
} | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/confirmation-resolved-output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/confirmation-resolved-output-sha256.txt" \
  > "$RUN_ROOT/status/confirmation-resolved-output-verify.txt"
completed=1
echo "Confirmation completed: $confirmation_status; final replication state: $(cat "$RUN_ROOT/status/final-replication.execution-state.txt"); no replication, OOD, or hosted job launched"
