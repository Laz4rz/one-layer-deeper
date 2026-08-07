#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TASK_ID=m1 \
MANIFEST_SOURCE="${MANIFEST_SOURCE:-/admin/home/mikolaj/src/diff_old/one-layer-deeper/benchmark/manifests/h100_medium_m1.json}" \
CANVAS_LENGTH=6 \
COMPETITION_BUDGET_SECONDS=600 \
BUDGETS="600 1800 3600" \
VARIANT_CONFIG="${script_dir}/configs/m1-p1-lr-time-scaling.tsv" \
SLURM_TIME_LIMIT=01:10:00 \
"${script_dir}/submit-e1-training-time-scaling.sh" "${1:-m1-p1-lr-time-scaling-$(date -u +%Y%m%d-%H%M%S)}"
