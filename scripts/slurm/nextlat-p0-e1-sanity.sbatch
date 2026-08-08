#!/usr/bin/env bash
#SBATCH --job-name=nextlat-p0-e1-sanity
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:h100:8
#SBATCH --mem=512G
#SBATCH --partition=arcee-prod
#SBATCH --qos=normal
#SBATCH --time=00:20:00

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT required}"
: "${VENV_DIR:?VENV_DIR required}"

exec > >(tee "$RUN_ROOT/logs/batch.log") 2>&1
printf '%s\n' "$SLURM_JOB_ID" > "$RUN_ROOT/status/slurm-job-id.txt"
{
  echo "utc=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "slurm_job_id=$SLURM_JOB_ID"
  echo "slurm_job_gpus=${SLURM_JOB_GPUS-}"
  echo "inherited_ld_library_path=${LD_LIBRARY_PATH-}"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" --version
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" - <<'PY'
import json, platform, torch
print(json.dumps({
    "platform": platform.platform(), "torch": torch.__version__,
    "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
}, sort_keys=True))
PY
} | tee "$RUN_ROOT/env/runtime.txt"

sha256sum -c "$RUN_ROOT/env/immutable-sha256.txt" > "$RUN_ROOT/status/immutable-verify.txt"

pids=()
mapfile -t run_ids < <(tail -n +2 "$RUN_ROOT/configs/tasks.tsv" | cut -f2)
for run_id in "${run_ids[@]}"; do
  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=1 \
    "$RUN_ROOT/scripts/run-nextlat-p0-e1-sanity-worker.sh" "$run_id" &
  pids+=("$!")
done
worker_rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || worker_rc=1
done
printf '%s\n' "$worker_rc" > "$RUN_ROOT/status/workers.exit-code"

analysis_rc=1
if [[ $worker_rc -eq 0 ]]; then
  set +e
  env -u LD_LIBRARY_PATH "$VENV_DIR/bin/python" "$RUN_ROOT/scripts/analyze-nextlat-p0-e1-sanity.py" \
    --run-root "$RUN_ROOT" | tee "$RUN_ROOT/logs/analysis.log"
  analysis_rc=${PIPESTATUS[0]}
  set -e
fi
printf '%s\n' "$analysis_rc" > "$RUN_ROOT/status/analysis.exit-code"

overall_rc=0
[[ $worker_rc -eq 0 && $analysis_rc -eq 0 ]] || overall_rc=1
printf '%s\n' "$overall_rc" > "$RUN_ROOT/status/overall.exit-code"
find "$RUN_ROOT/results" "$RUN_ROOT/telemetry" "$RUN_ROOT/checkpoints" "$RUN_ROOT/logs" "$RUN_ROOT/status" \
  -type f -print0 | sort -z | xargs -0 sha256sum > "$RUN_ROOT/env/output-sha256.txt"
echo "p0 NextLat Easy E1 sanity finished overall_rc=$overall_rc"
exit "$overall_rc"
