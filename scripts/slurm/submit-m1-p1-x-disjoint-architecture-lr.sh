#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="${REPO_DIR:-/admin/home/mikolaj/src/diff_old/one-layer-deeper}"

TASK_ID=m1-x-disjoint \
MANIFEST_SOURCE="${repo_dir}/benchmark/manifests/h100_medium_m1_xsplit_diag.json" \
VARIANT_CONFIG="${script_dir}/configs/m1-p1-architecture-lr-refinement.tsv" \
SWEEP_NAME=m1-p1-x-disjoint-architecture-lr \
"${script_dir}/submit-m1-architecture-lr-screen.sh" "${1:-m1-p1-x-disjoint-architecture-lr-$(date -u +%Y%m%d-%H%M%S)}"
