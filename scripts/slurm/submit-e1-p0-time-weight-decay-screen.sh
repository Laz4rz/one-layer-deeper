#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_name="${1:-e1-p0-time-weight-decay-screen-$(date -u +%Y%m%d-%H%M%S)}"

VARIANT_CONFIG="${script_dir}/configs/e1-p0-time-weight-decay-screen.tsv" \
SWEEP_NAME="e1-p0-time-weight-decay-screen" \
    "${script_dir}/submit-e1-replicated-screen.sh" "${run_name}"
