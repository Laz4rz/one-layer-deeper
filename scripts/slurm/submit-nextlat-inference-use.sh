#!/usr/bin/env bash
set -euo pipefail

run_root=${1:?materialized run root required}
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
venv_dir="${VENV_DIR:-$repo_dir/.venv}"
run_root="$(realpath "$run_root")"
[[ -x "$venv_dir/bin/python" ]] || { echo "missing venv Python" >&2; exit 1; }
[[ "$(cat "$run_root/status/materialization-state.txt")" == completed:not-launched ]] || {
  echo "campaign is not in materialized/not-launched state" >&2
  exit 1
}
[[ ! -e "$run_root/status/slurm-job-id.submit.txt" ]] || {
  echo "campaign was already submitted" >&2
  exit 1
}
if compgen -G "$run_root/status/workers/*.exit-code" >/dev/null; then
  echo "worker status already exists; automatic replay is forbidden" >&2
  exit 1
fi
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/immutable-verify-pre-submit.txt"
sha256sum -c "$run_root/env/external-input-sha256.txt" > "$run_root/status/external-input-verify-pre-submit.txt"
PYTHONPATH="$run_root/evaluator" env -u LD_LIBRARY_PATH "$venv_dir/bin/python" \
  "$run_root/scripts/nextlat-inference-use-worker.py" --self-test \
  > "$run_root/status/worker-self-test-pre-submit.txt"

command=(sbatch --parsable --no-requeue
  --output="$run_root/logs/slurm-%j.out"
  --error="$run_root/logs/slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir"
  "$run_root/scripts/nextlat-inference-use.sbatch")
printf '%q ' "${command[@]}" > "$run_root/status/submit-command.txt"
printf '\n' >> "$run_root/status/submit-command.txt"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'validated:not-submitted\n' > "$run_root/status/submit-dry-run.txt"
  echo "validated NextLat inference-use campaign without submission"
  exit 0
fi
[[ "${DRY_RUN:-0}" == 0 ]] || { echo "DRY_RUN must be 0 or 1" >&2; exit 1; }
job_id=$("${command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/slurm-job-id.submit.txt"
printf 'submitted:%s\n' "$job_id" > "$run_root/status/materialization-state.txt"
echo "submitted NextLat inference-use development campaign job $job_id"
echo "$run_root"
