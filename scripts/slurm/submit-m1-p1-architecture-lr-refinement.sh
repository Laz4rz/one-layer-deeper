#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VARIANT_CONFIG="${script_dir}/configs/m1-p1-architecture-lr-refinement.tsv" \
SWEEP_NAME=m1-p1-architecture-lr-refinement \
"${script_dir}/submit-m1-architecture-lr-screen.sh" "${1:-m1-p1-architecture-lr-refinement-$(date -u +%Y%m%d-%H%M%S)}"
