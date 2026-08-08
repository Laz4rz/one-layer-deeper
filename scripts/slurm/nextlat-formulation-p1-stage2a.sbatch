#!/usr/bin/env bash
#SBATCH --job-name=nextlat-form-s2a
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
: "${RUN_ROOT:?RUN_ROOT required}"; : "${VENV_DIR:?VENV_DIR required}"
exec > >(tee "$RUN_ROOT/logs/stage2a-batch.log") 2>&1
completed=0
on_exit(){ rc=$?; if (( completed==0 )); then printf '%s\n' "$rc" > "$RUN_ROOT/status/stage2a.overall.exit-code"; printf 'failed:%s\n' "$rc" > "$RUN_ROOT/status/stage2a.execution-state.txt"; printf 'forbidden:stage2a-failed\n' > "$RUN_ROOT/status/muon-sensitivity.execution-state.txt"; fi; }
trap on_exit EXIT
[[ "${SLURM_RESTART_COUNT-0}" == 0 ]] || { echo "automatic replay/requeue forbidden" >&2; exit 1; }
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage2a.slurm-job-id.txt"; printf 'running:%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/stage2a.execution-state.txt"
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/muon-sensitivity.execution-state.txt"; printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/confirmation.execution-state.txt"; printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/ood.execution-state.txt"; printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"
{
 echo "utc=$(date -u +%FT%TZ)"; echo "hostname=$(hostname)"; echo "slurm_job_id=$SLURM_JOB_ID"; echo "slurm_restart_count=${SLURM_RESTART_COUNT-0}"; echo "requested_gpus=8"
 nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
 env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - <<'PY'
import json,torch
if not torch.cuda.is_available() or torch.cuda.device_count()!=8: raise RuntimeError("formulation Stage 2A requires exactly eight visible GPUs")
names=[torch.cuda.get_device_name(i) for i in range(8)]
if any("H100" not in name for name in names): raise RuntimeError(f"requires eight H100s, got {names}")
print(json.dumps({"torch":torch.__version__,"cuda":torch.version.cuda,"devices":names},sort_keys=True))
PY
} | tee "$RUN_ROOT/env/stage2a-runtime.txt"
sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/stage2a.immutable-verify.txt"
task_file="$RUN_ROOT/configs/stage2a-tasks.tsv"
env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import ast,csv,json,sys
from collections import Counter
from pathlib import Path
from benchmark.validation import lint_submission_source
root=Path(sys.argv[1]); tasks=list(csv.DictReader((root/'configs/stage2a-tasks.tsv').open(),delimiter='\t'))
ids=("F20","F13","F09","F11","F24","F14"); seeds=(827,829); variants=("nextlat-full","nextlat-zero")
expected=Counter({(fid,seed,v):1 for fid in ids for seed in seeds for v in variants})
if len(tasks)!=24 or len({t['run_id'] for t in tasks})!=24 or len({t['source'] for t in tasks})!=12 or Counter((t['formulation_id'],int(t['seed']),t['variant']) for t in tasks)!=expected: raise ValueError('exact Stage-2A task graph changed')
for rel in sorted({t['source'] for t in tasks}):
 p=root/rel; ast.parse(p.read_text(),filename=str(p)); lint_submission_source(p)
partition=json.loads((root/'configs/development-partition-attestation.json').read_text()); data=Path(partition['runtime_data_root'])
if sorted(p.name for p in data.iterdir())!=['dataset_config.json','test.jsonl','train.jsonl'] or sum(1 for _ in (data/'train.jsonl').open())!=600 or sum(1 for _ in (data/'test.jsonl').open())!=100: raise ValueError('frozen development projection changed')
if any(Path(json.loads((root/t['manifest']).read_text())['data']['data_root'])!=data for t in tasks): raise ValueError('manifest data root changed')
pre=json.loads((root/'status/cpu-stage2a-contracts.json').read_text())
if not (pre.get('status')=='passed' and pre.get('launch_eligible') is True and pre.get('execution_order')=='sequential' and pre.get('required_source_count')==12 and pre.get('passed_source_count')==12 and pre.get('failed_source_count')==0): raise ValueError('CPU contracts not launch eligible')
PY
# Sequentially preflight every one of the 12 distinct attested full/zero sources.
mkdir -p "$RUN_ROOT/status/cuda-preflight" "$RUN_ROOT/logs/cuda-preflight"; preflight_rc=0
while IFS=$'\t' read -r run_id formulation_id stage1_rank formulation_slug seed variant pair_id transition_head latent_loss auxiliary_mask time_pairing temperature decoder_weight latent_weight learning_rate beta1 beta2 weight_decay source_rel manifest_rel grid_order; do
 output="$RUN_ROOT/status/cuda-preflight/${formulation_id}-${variant}.json"; log="$RUN_ROOT/logs/cuda-preflight/${formulation_id}-${variant}.log"
 if ! srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 env -u LD_LIBRARY_PATH PYTHONPATH="$RUN_ROOT/evaluator" "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/validate-nextlat-formulation-p1-stage2a-contracts.py" check-source --source "$RUN_ROOT/$source_rel" --formulation-id "$formulation_id" --variant "$variant" --transition-head "$transition_head" --latent-loss "$latent_loss" --auxiliary-mask "$auxiliary_mask" --time-pairing "$time_pairing" --temperature "$temperature" --decoder-weight "$decoder_weight" --device cuda --output "$output" </dev/null > "$log" 2>&1; then preflight_rc=1; break; fi
done < <(awk -F '\t' 'NR==1{next} !seen[$2 FS $6]++' "$task_file")
printf '%s\n' "$preflight_rc" > "$RUN_ROOT/status/cuda-preflight.exit-code"; (( preflight_rc==0 )) || { echo "sequential CUDA source preflight failed; timed runs forbidden" >&2; exit 1; }
env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - "$RUN_ROOT" <<'PY'
import csv,json,sys
from pathlib import Path
root=Path(sys.argv[1]); tasks=list(csv.DictReader((root/'configs/stage2a-tasks.tsv').open(),delimiter='\t')); unique={}
for t in tasks: unique.setdefault((t['formulation_id'],t['variant']),t)
results=[]
for (fid,variant),task in unique.items():
 p=root/f"status/cuda-preflight/{fid}-{variant}.json"; value=json.loads(p.read_text())
 if value.get('status')!='passed' or value.get('device')!='cuda': raise ValueError(f'CUDA preflight failed: {p}')
 results.append(value)
payload={'schema_version':1,'status':'passed','launch_eligible':True,'device':'cuda','execution_order':'sequential','required_formulation_count':6,'required_source_count':12,'passed_source_count':12,'failed_source_count':0,'results':results,'failures':[]}
p=root/'status/cuda-stage2a-contracts.json'; t=p.with_name('.'+p.name+'.tmp'); t.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+'\n'); t.replace(p)
PY
export TELEMETRY_SCRIPT="$RUN_ROOT/scripts/nextlat-formulation-p1-stage2a-telemetry.py"
mapfile -t run_ids < <(tail -n +2 "$task_file" | cut -f1); declare -A active=(); phase_rc=0; finished=""
for run_id in "${run_ids[@]}"; do
 while (( ${#active[@]}>=8 )); do set +e; wait -n -p finished; wait_rc=$?; set -e; ((wait_rc==0))||phase_rc=1; unset 'active[$finished]'; done
 srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 "$RUN_ROOT/scripts/run-nextlat-formulation-p1-stage2a-worker.sh" "$task_file" "$run_id" & active[$!]=$run_id
done
while (( ${#active[@]}>0 )); do set +e; wait -n -p finished; wait_rc=$?; set -e; ((wait_rc==0))||phase_rc=1; unset 'active[$finished]'; done
printf '%s\n' "$phase_rc" > "$RUN_ROOT/status/stage2a.workers.exit-code"; ((phase_rc==0)) || { echo "worker failure; analysis and sensitivity forbidden" >&2; exit 1; }
set +e; env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/analyze-nextlat-formulation-p1-stage2a.py" --run-root "$RUN_ROOT" | tee "$RUN_ROOT/logs/stage2a-analysis.log"; analysis_rc=${PIPESTATUS[0]}; set -e
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/stage2a.analysis.exit-code"; ((analysis_rc==0)) || { echo "analysis failure; sensitivity forbidden" >&2; exit 1; }
selection_status=$(env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - "$RUN_ROOT/analysis/formulation-stage2a-selection.json" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['selection_status'])
PY
)
if [[ "$selection_status" == advance ]]; then
 env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/materialize-nextlat-formulation-p1-muon-sensitivity.py" --run-root "$RUN_ROOT" | tee "$RUN_ROOT/logs/muon-sensitivity-materialization.log"
 printf 'materialized:not-launched\n' > "$RUN_ROOT/status/muon-sensitivity.execution-state.txt"; printf 'completed:advanced\n' > "$RUN_ROOT/status/stage2a.execution-state.txt"
else
 printf 'not-materialized:no-adamw-formulation-passed\n' > "$RUN_ROOT/status/muon-sensitivity.execution-state.txt"; printf 'completed:stopped\n' > "$RUN_ROOT/status/stage2a.execution-state.txt"
fi
printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/confirmation.execution-state.txt"; printf 'not-materialized:not-launched\n' > "$RUN_ROOT/status/ood.execution-state.txt"; printf 'not-created:not-launched\n' > "$RUN_ROOT/status/hosted.execution-state.txt"; printf '0\n' > "$RUN_ROOT/status/stage2a.overall.exit-code"
paths=("$RUN_ROOT/analysis" "$RUN_ROOT/results" "$RUN_ROOT/telemetry" "$RUN_ROOT/checkpoints" "$RUN_ROOT/logs/runs" "$RUN_ROOT/status/runs" "$RUN_ROOT/status/cuda-preflight"); [[ ! -d "$RUN_ROOT/successors" ]] || paths+=("$RUN_ROOT/successors")
find "${paths[@]}" -type f -print0 | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/stage2a-output-sha256.txt"; sha256sum -c "$RUN_ROOT/env/stage2a-output-sha256.txt" > "$RUN_ROOT/status/stage2a-output-verify.txt"
completed=1; echo "Formulation Stage 2A completed: $selection_status; Muon sensitivity not launched; no confirmation/OOD/hosted work"
