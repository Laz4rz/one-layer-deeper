#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_name="${1:-p1-full-canvas-loss-pilot-$(date -u +%Y%m%d-%H%M%S)}"

RUN_LABEL=full-canvas-loss \
SWEEP_NAME=p1-full-canvas-loss-pilot \
P0_VARIANT=random-output-control \
P1_VARIANT=random-output-answer-support-full-canvas-loss \
P1_PRIOR_SUPPORT=answer-digits-eos-pad \
REFERENCE_P1_PRIOR_SUPPORT=answer-digits-eos-pad \
P1_LOSS_MASK=full-answer-eos-pad-canvas \
REFERENCE_P1_LOSS_MASK=answer-plus-eos \
LEGACY_DIR=/fsx/mikolaj/runs/one-layer-deeper/p1-answer-support-pilot-20260806-041358-eval \
    exec "${script_dir}/submit-output-init-pilot.sh" "${run_name}"
