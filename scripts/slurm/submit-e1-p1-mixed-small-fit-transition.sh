#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_name="${1:-e1-p1-mixed-small-fit-transition-$(date -u +%Y%m%d-%H%M%S)}"

DEPTH=2 \
WIDTH=128 \
STEP_TARGETS="1800 3000 5000 8000" \
LEARNING_RATES="1.291550e-3 4.641589e-4" \
    "${script_dir}/submit-e1-p1-mixed-fit-transition.sh" "${run_name}"
