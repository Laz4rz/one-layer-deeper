#!/usr/bin/env bash
# Compatibility entry point for the shared fail-closed paired worker.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$script_dir/run-nextlat-paired-worker.sh" batch-confirmation "$@"
