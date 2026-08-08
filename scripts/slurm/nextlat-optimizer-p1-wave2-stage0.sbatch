#!/usr/bin/env bash
#SBATCH --job-name=nextlat-opt-p1-w2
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
exec > >(tee "$RUN_ROOT/logs/batch.log") 2>&1
completed=0
on_exit() {
  local exit_code=$?
  if (( completed == 0 )); then
    printf '%s\n' "$exit_code" > "$RUN_ROOT/status/overall.exit-code"
    printf 'failed:%s\n' "$exit_code" > "$RUN_ROOT/status/stage0-wave2.execution-state.txt"
  fi
}
trap on_exit EXIT
[[ "${SLURM_RESTART_COUNT-0}" == 0 ]] || { echo "automatic replay/requeue is forbidden" >&2; exit 1; }
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/slurm-job-id.txt"
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage0-wave2.execution-state.txt"

{
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "slurm_restart_count=${SLURM_RESTART_COUNT-0}"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" --version
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - <<'PY'
import json, torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
    raise RuntimeError("second-wave Stage 0 requires exactly eight visible CUDA GPUs")
names=[torch.cuda.get_device_name(index) for index in range(8)]
if any("H100" not in name for name in names): raise RuntimeError(f"eight H100 GPUs required: {names}")
if torch.__version__ != "2.12.1+cu130" or torch.version.git_version != "7269437d655783a26cba32aa88195b741ff496aa":
    raise RuntimeError("pinned Torch build/commit changed")
print(json.dumps({"torch":torch.__version__,"torch_git":torch.version.git_version,"cuda":torch.version.cuda,"devices":names},sort_keys=True))
PY
} | tee "$RUN_ROOT/env/runtime.txt"
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/immutable-verify.txt"

env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import csv,json,sys
from collections import Counter
from pathlib import Path
root=Path(sys.argv[1])
with (root/"configs/stage0-wave2-tasks.tsv").open(newline="") as handle: tasks=list(csv.DictReader(handle,delimiter="\t"))
if len(tasks)!=32 or len({task["run_id"] for task in tasks})!=32: raise ValueError("32 unique tasks required")
if Counter(task["config_id"] for task in tasks)!=Counter({item:2 for item in ("B0","E0","E1","E2","S0","S1","S2","P0","P1","F0","F1","N0","N1","U0","U1","U2")}): raise ValueError("configuration coverage changed")
if Counter(int(task["seed"]) for task in tasks)!=Counter({733:16,739:16}): raise ValueError("seed coverage changed")
preflight=json.loads((root/"status/cpu-optimizer-contracts.json").read_text())
if not (preflight.get("status")=="passed" and preflight.get("launch_eligible") is True and preflight.get("passed_configuration_count")==16): raise ValueError("CPU contracts not launch eligible")
data=root/"evaluator/data/generated/squaring_mod_new11_easy_bidirectional_fixed_n_323_t123"
if sorted(path.name for path in data.iterdir() if path.is_file()) != ["dataset_config.json","train.jsonl","train_probe.jsonl"]: raise ValueError("runtime data not train-only")
PY

# Every standalone source receives a real isolated CUDA step before timed work.
mkdir -p "$RUN_ROOT/status/cuda-preflight" "$RUN_ROOT/logs/cuda-preflight"
mapfile -t preflight_rows < <(awk -F '\t' 'NR > 1 && !seen[$2]++ {print $2 "\t" $4 "\t" $11}' "$RUN_ROOT/configs/stage0-wave2-tasks.tsv")
[[ "${#preflight_rows[@]}" == 16 ]] || { echo "16 CUDA source preflights required" >&2; exit 1; }
declare -A active=()
preflight_rc=0
finished=""
for row in "${preflight_rows[@]}"; do
  while (( ${#active[@]} >= 8 )); do
    set +e; wait -n -p finished; wait_rc=$?; set -e
    (( wait_rc == 0 )) || preflight_rc=1
    unset 'active[$finished]'
  done
  IFS=$'\t' read -r config_id optimizer_kind source_rel <<< "$row"
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --gpus-per-task=1 \
    env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" "$VENV_DIR/bin/python" \
    "$RUN_ROOT/scripts/validate-nextlat-optimizer-p1-wave2-contracts.py" check-source \
    --source "$RUN_ROOT/$source_rel" --expected-config "$config_id" --expected-kind "$optimizer_kind" \
    --device cuda --output "$RUN_ROOT/status/cuda-preflight/${config_id}.json" \
    > "$RUN_ROOT/logs/cuda-preflight/${config_id}.log" 2>&1 &
  active[$!]=$config_id
done
while (( ${#active[@]} > 0 )); do
  set +e; wait -n -p finished; wait_rc=$?; set -e
  (( wait_rc == 0 )) || preflight_rc=1
  unset 'active[$finished]'
done
printf '%s\n' "$preflight_rc" > "$RUN_ROOT/status/cuda-preflight.exit-code"
(( preflight_rc == 0 )) || { echo "CUDA source preflight failed; no timed training started" >&2; exit 1; }
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); ids=("B0","E0","E1","E2","S0","S1","S2","P0","P1","F0","F1","N0","N1","U0","U1","U2")
records=[]
for config_id in ids:
    record=json.loads((root/f"status/cuda-preflight/{config_id}.json").read_text())
    if not (record.get("status")=="passed" and record.get("device")=="cuda" and record.get("all_state_on_device") is True and record.get("all_state_finite") is True and record.get("state_roundtrip")=="passed"): raise ValueError(f"CUDA preflight failed: {config_id}")
    records.append(record)
payload={"schema_version":1,"status":"passed","device":"cuda","passed_configuration_count":16,"failed_configuration_count":0,"records":records}
path=root/"status/cuda-preflight-summary.json"; temporary=path.with_name(f".{path.name}.tmp"); temporary.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+"\n"); temporary.replace(path)
PY

# Four eight-GPU waves. Individual unstable cells are recorded and excluded by
# analysis; they do not suppress completion of other prespecified cells.
task_file="$RUN_ROOT/configs/stage0-wave2-tasks.tsv"
mapfile -t run_ids < <(tail -n +2 "$task_file" | cut -f1)
declare -A active_runs=()
worker_failure=0
for run_id in "${run_ids[@]}"; do
  while (( ${#active_runs[@]} >= 8 )); do
    set +e; wait -n -p finished; wait_rc=$?; set -e
    (( wait_rc == 0 )) || worker_failure=1
    unset 'active_runs[$finished]'
  done
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 \
    "$RUN_ROOT/scripts/run-nextlat-optimizer-p1-wave2-worker.sh" "$task_file" "$run_id" &
  active_runs[$!]=$run_id
done
while (( ${#active_runs[@]} > 0 )); do
  set +e; wait -n -p finished; wait_rc=$?; set -e
  (( wait_rc == 0 )) || worker_failure=1
  unset 'active_runs[$finished]'
done
printf '%s\n' "$worker_failure" > "$RUN_ROOT/status/stage0-wave2.workers-any-failure"

# The analyzer permits treatment failures but fails closed on baseline,
# identity, state, memory, data-isolation, and artifact-contract failures.
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" \
  "$RUN_ROOT/scripts/analyze-nextlat-optimizer-p1-wave2-stage0.py" \
  --run-root "$RUN_ROOT" --output "$RUN_ROOT/analysis/stage0-wave2-operational-summary.json" \
  > "$RUN_ROOT/logs/stage0-wave2-analysis.log"
printf 'not-created:not-launched\n' > "$RUN_ROOT/status/paired-efficacy.execution-state.txt"
printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"
find "$RUN_ROOT/results" "$RUN_ROOT/logs/runs" "$RUN_ROOT/status/runs" "$RUN_ROOT/status/cuda-preflight" "$RUN_ROOT/telemetry" "$RUN_ROOT/analysis" -type f -print0 | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/stage0-wave2-output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/stage0-wave2-output-sha256.txt" > "$RUN_ROOT/status/stage0-wave2-output-verify.txt"
printf '0\n' > "$RUN_ROOT/status/overall.exit-code"
printf 'completed:passed\n' > "$RUN_ROOT/status/stage0-wave2.execution-state.txt"
completed=1
echo "Second-wave train-only optimizer Stage 0 completed; no efficacy stage launched"
