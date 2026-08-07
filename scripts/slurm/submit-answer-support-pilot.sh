#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_name="${1:-p1-answer-support-pilot-$(date -u +%Y%m%d-%H%M%S)}"

RUN_LABEL=answer-support \
SWEEP_NAME=p1-answer-support-pilot \
P0_VARIANT=random-output-control \
P1_VARIANT=random-output-answer-support \
P1_PRIOR_SUPPORT=answer-digits-eos-pad \
REFERENCE_P1_PRIOR_SUPPORT=all-nonmask \
LEGACY_DIR=/fsx/mikolaj/runs/one-layer-deeper/output-init-pilot-20260805-233634-eval \
    exec "${script_dir}/submit-output-init-pilot.sh" "${run_name}"
