#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_name="${1:-e1-p0-fixed-step-architecture-$(date -u +%Y%m%d-%H%M%S)}"

SEEDS="101 211 307 401" \
VARIANT_CONFIG="${script_dir}/configs/e1-p0-fixed-step-architecture.tsv" \
SWEEP_NAME="e1-p0-fixed-step-architecture" \
    "${script_dir}/submit-e1-replicated-screen.sh" "${run_name}"
