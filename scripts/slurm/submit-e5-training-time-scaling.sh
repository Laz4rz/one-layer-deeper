#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"
run_name="${1:-e5-training-time-scaling-$(date -u +%Y%m%d-%H%M%S)}"

TASK_ID=e5 \
MANIFEST_SOURCE="${repo_dir}/benchmark/manifests/h100_easy_e5.json" \
CANVAS_LENGTH=5 \
COMPETITION_BUDGET_SECONDS=60 \
    "${script_dir}/submit-e1-training-time-scaling.sh" "${run_name}"
