#!/usr/bin/env bash
#SBATCH --job-name=nextlat-route-s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:30:00
#SBATCH --no-requeue

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"
exec > >(tee "$RUN_ROOT/logs/objective-routing-batch.log") 2>&1
completed=0
on_exit() {
  local rc=$?
  if (( completed == 0 )); then
    printf '%s\n' "$rc" > "$RUN_ROOT/status/objective-routing.overall.exit-code"
    printf 'failed:%s\n' "$rc" > "$RUN_ROOT/status/objective-routing.execution-state.txt"
    printf 'forbidden:objective-routing-screen-failed\n' > "$RUN_ROOT/status/confirmation.execution-state.txt"
    printf 'forbidden:objective-routing-screen-failed\n' > "$RUN_ROOT/status/ood.execution-state.txt"
  fi
}
trap on_exit EXIT
[[ "${SLURM_RESTART_COUNT-0}" == 0 ]] || { echo "automatic replay/requeue forbidden" >&2; exit 1; }
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/objective-routing.slurm-job-id.txt"
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/objective-routing.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/confirmation.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/ood.execution-state.txt"
printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"
{
  echo "utc=$(date -u +%FT%TZ)"; echo "hostname=$(hostname)"; echo "slurm_job_id=$SLURM_JOB_ID"
  echo "slurm_restart_count=${SLURM_RESTART_COUNT-0}"; echo "requested_gpus=8"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - <<'PY'
import json, torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
    raise RuntimeError("objective-routing screen requires exactly eight visible GPUs")
names = [torch.cuda.get_device_name(i) for i in range(8)]
if any("H100" not in name for name in names):
    raise RuntimeError(f"requires eight H100s, got {names}")
print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "devices": names}, sort_keys=True))
PY
} | tee "$RUN_ROOT/env/objective-routing-runtime.txt"
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/objective-routing.immutable-verify.txt"

env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import ast, csv, json, sys
from collections import Counter
from pathlib import Path
from benchmark.validation import lint_submission_source
root = Path(sys.argv[1])
with (root / "configs/objective-routing-tasks.tsv").open(newline="") as handle:
    tasks = list(csv.DictReader(handle, delimiter="\t"))
expected = Counter({(f"M{i}", seed, variant): 1 for i in range(7) for seed in (809,811) for variant in ("nextlat-full","nextlat-zero")})
if len(tasks) != 28 or len({t["run_id"] for t in tasks}) != 28 or Counter((t["method_id"],int(t["seed"]),t["variant"]) for t in tasks) != expected:
    raise ValueError("exact 28-run graph changed")
sources = {root / t["source"] for t in tasks}
if len(sources) != 14:
    raise ValueError("exact 14-source graph changed")
for source in sources:
    ast.parse(source.read_text(), filename=str(source)); lint_submission_source(source)
partition = json.loads((root / "configs/development-partition-attestation.json").read_text())
data_root = Path(partition["runtime_data_root"])
if sorted(p.name for p in data_root.iterdir()) != ["dataset_config.json","test.jsonl","train.jsonl"]:
    raise ValueError("runtime data exposed forbidden split")
if sum(1 for _ in (data_root / "train.jsonl").open()) != 600 or sum(1 for _ in (data_root / "test.jsonl").open()) != 100:
    raise ValueError("frozen data counts changed")
for task in tasks:
    if Path(json.loads((root / task["manifest"]).read_text())["data"]["data_root"]) != data_root:
        raise ValueError("task manifest data projection changed")
preflight = json.loads((root / "status/cpu-objective-contracts.json").read_text())
if not (preflight.get("status") == "passed" and preflight.get("launch_eligible") is True and preflight.get("required_source_count") == 14 and preflight.get("passed_source_count") == 14 and preflight.get("failed_source_count") == 0):
    raise ValueError("CPU source contracts are not launch eligible")
PY

# Every standalone full/control source receives an actual CUDA objective/backward,
# exact optimizer-inclusion check, official state validation, step, and round trip.
mkdir -p "$RUN_ROOT/status/cuda-preflight" "$RUN_ROOT/logs/cuda-preflight"
declare -a preflight_pids=()
while IFS=$'\t' read -r source_id method_id variant source_rel; do
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --gpus-per-task=1 \
    env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" "$VENV_DIR/bin/python" \
    "$RUN_ROOT/scripts/validate-nextlat-objective-routing-p1-contracts.py" check-source \
    --source "$RUN_ROOT/$source_rel" --method-id "$method_id" --variant "$variant" --device cuda \
    --output "$RUN_ROOT/status/cuda-preflight/${source_id}.json" \
    > "$RUN_ROOT/logs/cuda-preflight/${source_id}.log" 2>&1 &
  preflight_pids+=("$!")
done < <(awk -F '\t' 'NR > 1 && !seen[$13]++ {print $2 "-" $6 "\t" $2 "\t" $6 "\t" $13}' "$RUN_ROOT/configs/objective-routing-tasks.tsv")
[[ "${#preflight_pids[@]}" == 14 ]] || { echo "CUDA preflight source count differs" >&2; exit 1; }
preflight_rc=0
for pid in "${preflight_pids[@]}"; do if ! wait "$pid"; then preflight_rc=1; fi; done
printf '%s\n' "$preflight_rc" > "$RUN_ROOT/status/cuda-preflight.exit-code"
(( preflight_rc == 0 )) || { echo "CUDA source preflight failed; timed runs forbidden" >&2; exit 1; }

export TELEMETRY_SCRIPT="$RUN_ROOT/scripts/nextlat-objective-routing-p1-stage1-telemetry.py"
task_file="$RUN_ROOT/configs/objective-routing-tasks.tsv"
mapfile -t run_ids < <(tail -n +2 "$task_file" | cut -f1)
declare -A active=(); phase_rc=0; finished=""
for run_id in "${run_ids[@]}"; do
  while (( ${#active[@]} >= 8 )); do
    set +e; wait -n -p finished; wait_rc=$?; set -e
    (( wait_rc == 0 )) || phase_rc=1; unset 'active[$finished]'
  done
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 \
    "$RUN_ROOT/scripts/run-nextlat-objective-routing-p1-stage1-worker.sh" "$task_file" "$run_id" &
  active[$!]=$run_id
done
while (( ${#active[@]} > 0 )); do
  set +e; wait -n -p finished; wait_rc=$?; set -e
  (( wait_rc == 0 )) || phase_rc=1; unset 'active[$finished]'
done
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/objective-routing.workers.exit-code"
(( phase_rc == 0 )) || { echo "worker failure; analysis and successors forbidden" >&2; exit 1; }

set +e
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/analyze-nextlat-objective-routing-p1-stage1.py" --run-root "$RUN_ROOT" | tee "$RUN_ROOT/logs/objective-routing-analysis.log"
analysis_rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/objective-routing.analysis.exit-code"
(( analysis_rc == 0 )) || { echo "analysis failure; successors forbidden" >&2; exit 1; }
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/confirmation.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/ood.execution-state.txt"
printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"
printf '0\n' > "$RUN_ROOT/status/objective-routing.overall.exit-code"
printf 'completed:passed\n' > "$RUN_ROOT/status/objective-routing.execution-state.txt"
find "$RUN_ROOT/analysis" "$RUN_ROOT/results" "$RUN_ROOT/telemetry" "$RUN_ROOT/checkpoints" \
  "$RUN_ROOT/logs/runs" "$RUN_ROOT/status/runs" "$RUN_ROOT/status/cuda-preflight" -type f -print0 \
  | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/objective-routing-output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/objective-routing-output-sha256.txt" > "$RUN_ROOT/status/objective-routing-output-verify.txt"
completed=1
echo "Objective-routing screen completed; no confirmation, OOD, or hosted job materialized"
