#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec env \
    SWEEP_NAME="uniform-dlms-hparam-sweep-e1" \
    SWEEP_CONFIG="${script_dir}/configs/uniform-dlms-hparam-sweep-e1.env" \
    EXPERIMENT_PLAN="${script_dir}/configs/uniform-dlms-hparam-sweep-e1-plan.md" \
    ENDPOINT="p1" \
    "${script_dir}/submit-dlms-hparam-sweep-e1.sh" "$@"
