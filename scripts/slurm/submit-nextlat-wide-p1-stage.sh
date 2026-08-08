#!/usr/bin/env bash
set -euo pipefail

repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
venv_dir="${VENV_DIR:-${repo_dir}/.venv}"
run_root="${1:?existing wide-p1 run root required}"
stage="${2:?stage 1, 2, or 3 required}"
[[ "$stage" =~ ^[123]$ ]] || { echo "stage must be 1, 2, or 3" >&2; exit 1; }
run_root="$(realpath "$run_root")"

[[ -x "$venv_dir/bin/python" ]] || { echo "missing Python" >&2; exit 1; }
[[ -f "$run_root/env/immutable-sha256.txt" ]] || { echo "base immutable manifest missing" >&2; exit 1; }

# Prefer the original immutable run snapshot. Older snapshots may keep the
# phase bundle separately; whichever bundle is selected must verify in full.
phase_script_dir="$run_root/scripts"
phase_tooling_manifest=""
if [[ ! -f "$phase_script_dir/nextlat-wide-p1-stage.sbatch" ]]; then
  if [[ -f "$run_root/phase-tooling-v2/nextlat-wide-p1-stage.sbatch" ]]; then
    phase_script_dir="$run_root/phase-tooling-v2"
    phase_tooling_manifest="$run_root/env/phase-tooling-v2-sha256.txt"
  else
    phase_script_dir="$run_root/phase-tooling-v1"
    phase_tooling_manifest="$run_root/env/phase-tooling-v1-sha256.txt"
  fi
  [[ -f "$phase_tooling_manifest" ]] || { echo "phase-tooling bundle manifest missing" >&2; exit 1; }
  sha256sum -c "$phase_tooling_manifest" > "$run_root/status/stage${stage}.pre-submit-phase-tooling-verify.txt"
fi
for name in nextlat-wide-p1-stage.sbatch analyze-nextlat-wide-p1-stage.py analyze-nextlat-wide-p1-stage0.py generate-nextlat-wide-p1-e1.py run-nextlat-wide-p1-worker.sh nextlat-wide-p1-telemetry.py; do
  [[ -f "$phase_script_dir/$name" ]] || { echo "phase snapshot missing $name" >&2; exit 1; }
done

# Verify the complete predecessor lifecycle before writing any submission
# record. The output manifest binds the frozen predecessor result, while the
# Python verifier binds that result to this stage's materialization.
previous=$((stage - 1))
if (( previous == 0 )); then
  predecessor_output_manifest="$run_root/env/stage0-output-sha256.txt"
else
  predecessor_output_manifest="$run_root/env/stage${previous}-output-sha256.txt"
fi
[[ -f "$predecessor_output_manifest" ]] || { echo "predecessor output manifest missing" >&2; exit 1; }
sha256sum -c "$run_root/env/immutable-sha256.txt" > "$run_root/status/stage${stage}.pre-submit-base-verify.txt"
sha256sum -c "$predecessor_output_manifest" > "$run_root/status/stage${stage}.pre-submit-predecessor-output-verify.txt"
env -u LD_LIBRARY_PATH "$venv_dir/bin/python" \
  "$phase_script_dir/generate-nextlat-wide-p1-e1.py" verify-successor \
  --run-root "$run_root" --stage "$stage" \
  > "$run_root/status/stage${stage}.pre-submit-lifecycle-lineage.json"
sha256sum -c "$run_root/env/stage${stage}-materialized-sha256.txt" \
  > "$run_root/status/stage${stage}.pre-submit-materialized-verify.txt"

if compgen -G "$run_root/status/runs/s${stage}-*.exit-code" >/dev/null; then
  echo "Stage $stage already has worker statuses; automatic retry is forbidden" >&2
  exit 1
fi
if [[ -e "$run_root/status/stage${stage}.slurm-job-id.submit.txt" ]]; then
  echo "Stage $stage was already submitted" >&2
  exit 1
fi

submit_command=(sbatch --parsable
  --job-name="nextlat-wide-p1-s${stage}"
  --output="$run_root/logs/stage${stage}-slurm-%j.out"
  --error="$run_root/logs/stage${stage}-slurm-%j.err"
  --export="ALL,RUN_ROOT=$run_root,VENV_DIR=$venv_dir,STAGE=$stage,PHASE_TOOLING_MANIFEST=$phase_tooling_manifest,PHASE_SCRIPT_DIR=$phase_script_dir"
  "$phase_script_dir/nextlat-wide-p1-stage.sbatch")
printf '%q ' "${submit_command[@]}" > "$run_root/status/stage${stage}.submit-command.txt"
printf '\n' >> "$run_root/status/stage${stage}.submit-command.txt"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'dry-run: validated but did not submit Stage %s\n' "$stage" \
    > "$run_root/status/stage${stage}.submit-dry-run.txt"
  echo "Validated wide-p1 Stage $stage lifecycle and lineage without launching"
  exit 0
fi
[[ "${DRY_RUN:-0}" == 0 ]] || { echo "DRY_RUN must be 0 or 1" >&2; exit 1; }
job_id=$("${submit_command[@]}")
printf '%s\n' "$job_id" > "$run_root/status/stage${stage}.slurm-job-id.submit.txt"
echo "Submitted wide-p1 Stage $stage job $job_id"
echo "Run root: $run_root"
