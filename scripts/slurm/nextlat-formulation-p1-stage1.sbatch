#!/usr/bin/env bash
#SBATCH --job-name=nextlat-form-s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --no-requeue

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"
exec > >(tee "$RUN_ROOT/logs/formulation-batch.log") 2>&1
completed=0
on_exit() {
  local rc=$?
  if (( completed == 0 )); then
    printf '%s\n' "$rc" > "$RUN_ROOT/status/formulation.overall.exit-code"
    printf 'failed:%s\n' "$rc" > "$RUN_ROOT/status/formulation.execution-state.txt"
    printf 'forbidden:formulation-stage1-failed\n' > "$RUN_ROOT/status/stage2.execution-state.txt"
    printf 'forbidden:formulation-stage1-failed\n' > "$RUN_ROOT/status/muon.execution-state.txt"
    printf 'forbidden:formulation-stage1-failed\n' > "$RUN_ROOT/status/confirmation.execution-state.txt"
    printf 'forbidden:formulation-stage1-failed\n' > "$RUN_ROOT/status/ood.execution-state.txt"
  fi
}
trap on_exit EXIT
[[ "${SLURM_RESTART_COUNT-0}" == 0 ]] || { echo "automatic replay/requeue forbidden" >&2; exit 1; }
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/formulation.slurm-job-id.txt"
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/formulation.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/stage2.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/muon.execution-state.txt"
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
    raise RuntimeError("formulation Stage 1 requires exactly eight visible GPUs")
names = [torch.cuda.get_device_name(i) for i in range(8)]
if any("H100" not in name for name in names):
    raise RuntimeError(f"requires eight H100s, got {names}")
print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "devices": names}, sort_keys=True))
PY
} | tee "$RUN_ROOT/env/formulation-runtime.txt"
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/formulation.immutable-verify.txt"

env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import ast, csv, json, sys
from collections import Counter
from pathlib import Path
from benchmark.validation import lint_submission_source
root = Path(sys.argv[1])
with (root / "configs/formulation-tasks.tsv").open(newline="") as handle:
    tasks = list(csv.DictReader(handle, delimiter="\t"))
ids = [f"F{i:02d}" for i in range(36)] + ["A0"]
expected = Counter({(formulation_id, variant): 1 for formulation_id in ids for variant in ("nextlat-full", "nextlat-zero")})
if len(tasks) != 74 or len({t["run_id"] for t in tasks}) != 74 or len({t["source"] for t in tasks}) != 74 or Counter((t["formulation_id"], t["variant"]) for t in tasks) != expected or {int(t["seed"]) for t in tasks} != {821}:
    raise ValueError("exact 74-run graph changed")
for task in tasks:
    source = root / task["source"]
    ast.parse(source.read_text(), filename=str(source)); lint_submission_source(source)
partition = json.loads((root / "configs/development-partition-attestation.json").read_text())
data_root = Path(partition["runtime_data_root"])
if sorted(p.name for p in data_root.iterdir()) != ["dataset_config.json", "test.jsonl", "train.jsonl"]:
    raise ValueError("runtime data exposed forbidden split")
if sum(1 for _ in (data_root / "train.jsonl").open()) != 600 or sum(1 for _ in (data_root / "test.jsonl").open()) != 100:
    raise ValueError("frozen data counts changed")
for task in tasks:
    if Path(json.loads((root / task["manifest"]).read_text())["data"]["data_root"]) != data_root:
        raise ValueError("task manifest data projection changed")
preflight = json.loads((root / "status/cpu-formulation-contracts.json").read_text())
if not (preflight.get("status") == "passed" and preflight.get("launch_eligible") is True and preflight.get("execution_order") == "sequential" and preflight.get("required_source_count") == 74 and preflight.get("passed_source_count") == 74 and preflight.get("failed_source_count") == 0):
    raise ValueError("CPU contracts are not launch eligible")
PY

# Prespecified sequential CUDA preflight: all 74 standalone sources, one process
# and one H100 at a time. Timed training is forbidden until every source passes.
mkdir -p "$RUN_ROOT/status/cuda-preflight" "$RUN_ROOT/logs/cuda-preflight"
task_file="$RUN_ROOT/configs/formulation-tasks.tsv"
preflight_rc=0
while IFS=$'\t' read -r run_id formulation_id formulation_slug formulation_eligible seed variant pair_id transition_head latent_loss auxiliary_mask time_pairing temperature decoder_weight latent_weight learning_rate beta1 beta2 weight_decay source_rel manifest_rel grid_order; do
  output="$RUN_ROOT/status/cuda-preflight/${grid_order}-${formulation_id}-${variant}.json"
  log="$RUN_ROOT/logs/cuda-preflight/${grid_order}-${formulation_id}-${variant}.log"
  if ! srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 \
    env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" "$VENV_DIR/bin/python" \
    "$RUN_ROOT/scripts/validate-nextlat-formulation-p1-contracts.py" check-source \
    --source "$RUN_ROOT/$source_rel" --formulation-id "$formulation_id" --variant "$variant" \
    --transition-head "$transition_head" --latent-loss "$latent_loss" --auxiliary-mask "$auxiliary_mask" \
    --time-pairing "$time_pairing" --temperature "$temperature" --decoder-weight "$decoder_weight" \
    --device cuda --output "$output" </dev/null > "$log" 2>&1; then
    preflight_rc=1
    break
  fi
done < <(tail -n +2 "$task_file")
printf '%s\n' "$preflight_rc" > "$RUN_ROOT/status/cuda-preflight.exit-code"
(( preflight_rc == 0 )) || { echo "sequential CUDA source preflight failed; timed runs forbidden" >&2; exit 1; }
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import csv, json, sys
from pathlib import Path
root = Path(sys.argv[1])
with (root / "configs/formulation-tasks.tsv").open(newline="") as handle:
    tasks = list(csv.DictReader(handle, delimiter="\t"))
results = []
for task in tasks:
    path = root / "status/cuda-preflight" / f"{task['grid_order']}-{task['formulation_id']}-{task['variant']}.json"
    result = json.loads(path.read_text())
    if result.get("status") != "passed" or result.get("device") != "cuda":
        raise ValueError(f"CUDA preflight result failed: {path}")
    results.append(result)
payload = {"schema_version": 1, "status": "passed", "launch_eligible": True, "device": "cuda", "execution_order": "sequential", "required_formulation_count": 37, "required_source_count": 74, "passed_source_count": 74, "failed_source_count": 0, "results": results, "failures": []}
path = root / "status/cuda-formulation-contracts.json"; tmp = path.with_name(f".{path.name}.tmp")
tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"); tmp.replace(path)
PY

export TELEMETRY_SCRIPT="$RUN_ROOT/scripts/nextlat-formulation-p1-stage1-telemetry.py"
mapfile -t run_ids < <(tail -n +2 "$task_file" | cut -f1)
declare -A active=(); phase_rc=0; finished=""
for run_id in "${run_ids[@]}"; do
  while (( ${#active[@]} >= 8 )); do
    set +e; wait -n -p finished; wait_rc=$?; set -e
    (( wait_rc == 0 )) || phase_rc=1; unset 'active[$finished]'
  done
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 \
    "$RUN_ROOT/scripts/run-nextlat-formulation-p1-stage1-worker.sh" "$task_file" "$run_id" &
  active[$!]=$run_id
done
while (( ${#active[@]} > 0 )); do
  set +e; wait -n -p finished; wait_rc=$?; set -e
  (( wait_rc == 0 )) || phase_rc=1; unset 'active[$finished]'
done
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/formulation.workers.exit-code"
(( phase_rc == 0 )) || { echo "worker failure; analysis and successors forbidden" >&2; exit 1; }

set +e
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/analyze-nextlat-formulation-p1-stage1.py" --run-root "$RUN_ROOT" | tee "$RUN_ROOT/logs/formulation-analysis.log"
analysis_rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/formulation.analysis.exit-code"
(( analysis_rc == 0 )) || { echo "analysis failure; successors forbidden" >&2; exit 1; }
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/stage2.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/muon.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/confirmation.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/ood.execution-state.txt"
printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"
printf '0\n' > "$RUN_ROOT/status/formulation.overall.exit-code"
printf 'completed:passed\n' > "$RUN_ROOT/status/formulation.execution-state.txt"
find "$RUN_ROOT/analysis" "$RUN_ROOT/results" "$RUN_ROOT/telemetry" "$RUN_ROOT/checkpoints" \
  "$RUN_ROOT/logs/runs" "$RUN_ROOT/status/runs" "$RUN_ROOT/status/cuda-preflight" -type f -print0 \
  | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/formulation-output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/formulation-output-sha256.txt" > "$RUN_ROOT/status/formulation-output-verify.txt"
completed=1
echo "Formulation Stage 1 completed; no Stage 2, Muon, confirmation, OOD, or hosted job materialized"
