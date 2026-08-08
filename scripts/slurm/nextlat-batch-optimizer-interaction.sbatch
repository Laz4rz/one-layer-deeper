#!/usr/bin/env bash
#SBATCH --job-name=nextlat-batch-opt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:50:00
#SBATCH --no-requeue
set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"; : "${VENV_DIR:?VENV_DIR required}"
exec > >(tee "$RUN_ROOT/logs/batch-optimizer-batch.log") 2>&1
completed=0
on_exit(){ rc=$?; if (( completed==0 )); then printf '%s\n' "$rc" > "$RUN_ROOT/status/batch-optimizer.overall.exit-code"; printf 'failed:%s\n' "$rc" > "$RUN_ROOT/status/batch-optimizer.execution-state.txt"; printf 'forbidden:screen-failed\n' > "$RUN_ROOT/status/confirmation.execution-state.txt"; printf 'forbidden:screen-failed\n' > "$RUN_ROOT/status/ood.execution-state.txt"; fi; }
trap on_exit EXIT
[[ "${SLURM_RESTART_COUNT-0}" == 0 ]] || { echo 'automatic replay/requeue forbidden' >&2; exit 1; }
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/batch-optimizer.slurm-job-id.txt"
printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/batch-optimizer.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/confirmation.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/ood.execution-state.txt"
printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"
{
 echo "utc=$(date -u +%FT%TZ)"; echo "hostname=$(hostname)"; echo "slurm_job_id=$SLURM_JOB_ID"; echo "slurm_restart_count=${SLURM_RESTART_COUNT-0}"; echo requested_gpus=8
 nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
 env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - <<'PY'
import json, torch
if not torch.cuda.is_available() or torch.cuda.device_count()!=8: raise RuntimeError('requires exactly 8 visible GPUs')
names=[torch.cuda.get_device_name(i) for i in range(8)]
if any('H100' not in n for n in names): raise RuntimeError(f'requires 8 H100s: {names}')
print(json.dumps({'torch':torch.__version__,'cuda_build':torch.version.cuda,'device_count':8,'devices':names},sort_keys=True))
PY
} | tee "$RUN_ROOT/env/batch-optimizer-runtime.txt"
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/batch-optimizer.immutable-verify.txt"
env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import ast,csv,json,sys
from collections import Counter
from pathlib import Path
from benchmark.validation import lint_submission_source
root=Path(sys.argv[1]); task=root/'configs/batch-optimizer-tasks.tsv'
with task.open(newline='') as h: rows=list(csv.DictReader(h,delimiter='\t'))
if len(rows)!=144 or len({r['run_id'] for r in rows})!=144: raise ValueError('requires 144 unique tasks')
if Counter((int(r['batch_size']),int(r['seed']),r['variant']) for r in rows)!=Counter({(b,s,v):9 for b in (32,64,128,256) for s in (881,883) for v in ('nextlat-full','nextlat-zero')}): raise ValueError('batch/seed/variant coverage changed')
sources=sorted({root/r['source'] for r in rows})
if len(sources)!=72: raise ValueError('requires 72 sources')
for source in sources: ast.parse(source.read_text(),filename=str(source)); lint_submission_source(source)
part=json.loads((root/'configs/development-partition-attestation.json').read_text()); data=Path(part['runtime_data_root'])
if sorted(p.name for p in data.iterdir())!=['dataset_config.json','test.jsonl','train.jsonl']: raise ValueError('runtime data exposes forbidden split')
if sum(1 for _ in (data/'train.jsonl').open())!=600 or sum(1 for _ in (data/'test.jsonl').open())!=100: raise ValueError('data coverage changed')
for r in rows:
 if Path(json.loads((root/r['manifest']).read_text())['data']['data_root'])!=data: raise ValueError('manifest data root changed')
cpu=json.loads((root/'status/cpu-optimizer-contracts.json').read_text())
if not (cpu.get('status')=='passed' and cpu.get('launch_eligible') is True and cpu.get('required_configuration_count')==36 and cpu.get('required_source_count')==72 and cpu.get('passed_source_count')==72 and cpu.get('failed_source_count')==0): raise ValueError('CPU contracts not launch eligible')
PY
mkdir -p "$RUN_ROOT/status/cuda-preflight" "$RUN_ROOT/logs/cuda-preflight"
declare -a pids=()
while IFS=$'\t' read -r source_id config_id kind batch lr source_rel; do
 srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --gpus-per-task=1 env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/validate-nextlat-batch-optimizer-interaction-contracts.py" check-source --source "$RUN_ROOT/$source_rel" --expected-config "$config_id" --expected-kind "$kind" --expected-batch "$batch" --expected-lr "$lr" --device cuda --output "$RUN_ROOT/status/cuda-preflight/${source_id}.json" > "$RUN_ROOT/logs/cuda-preflight/${source_id}.log" 2>&1 & pids+=("$!")
done < <(awk -F '\t' 'NR>1 && !seen[$3]++ {print $3 "\t" $4 "\t" $6 "\t" $7 "\t" $12 "\t" $24}' "$RUN_ROOT/configs/batch-optimizer-tasks.tsv")
[[ ${#pids[@]} == 72 ]] || { echo 'CUDA preflight source count changed' >&2; exit 1; }
preflight_rc=0; for pid in "${pids[@]}"; do if ! wait "$pid"; then preflight_rc=1; fi; done
printf '%s\n' "$preflight_rc" > "$RUN_ROOT/status/cuda-preflight.exit-code"
(( preflight_rc==0 )) || { echo 'CUDA preflight failed; no timed run started' >&2; exit 1; }
export TELEMETRY_SCRIPT="$RUN_ROOT/scripts/nextlat-batch-optimizer-interaction-telemetry.py"
task="$RUN_ROOT/configs/batch-optimizer-tasks.tsv"; mapfile -t run_ids < <(tail -n +2 "$task" | cut -f1)
declare -A active=(); phase_rc=0; finished=''
for run_id in "${run_ids[@]}"; do
 while (( ${#active[@]}>=8 )); do set +e; wait -n -p finished; rc=$?; set -e; ((rc==0)) || phase_rc=1; unset 'active[$finished]'; done
 srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 "$RUN_ROOT/scripts/run-nextlat-batch-optimizer-interaction-worker.sh" "$task" "$run_id" & active[$!]=$run_id
done
while (( ${#active[@]}>0 )); do set +e; wait -n -p finished; rc=$?; set -e; ((rc==0)) || phase_rc=1; unset 'active[$finished]'; done
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/batch-optimizer.workers.exit-code"
(( phase_rc==0 )) || { echo 'worker failure; analysis/successors forbidden' >&2; exit 1; }
set +e
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/analyze-nextlat-batch-optimizer-interaction.py" --run-root "$RUN_ROOT" | tee "$RUN_ROOT/logs/batch-optimizer-analysis.log"
analysis_rc=${PIPESTATUS[0]}; set -e; printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/batch-optimizer.analysis.exit-code"
(( analysis_rc==0 )) || { echo 'fail-closed analysis failed' >&2; exit 1; }
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/confirmation.execution-state.txt"; printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/ood.execution-state.txt"; printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"
printf '0\n' > "$RUN_ROOT/status/batch-optimizer.overall.exit-code"; printf 'completed:passed\n' > "$RUN_ROOT/status/batch-optimizer.execution-state.txt"
find "$RUN_ROOT/analysis" "$RUN_ROOT/results" "$RUN_ROOT/telemetry" "$RUN_ROOT/checkpoints" "$RUN_ROOT/logs/runs" "$RUN_ROOT/status/runs" "$RUN_ROOT/status/cuda-preflight" -type f -print0 | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/batch-optimizer-output-sha256.txt"
sha256sum -c "$RUN_ROOT/env/batch-optimizer-output-sha256.txt" > "$RUN_ROOT/status/batch-optimizer-output-verify.txt"
completed=1
echo 'Batch/optimizer interaction screen complete; no confirmation, OOD, hosted, or successor job materialized/launched'
