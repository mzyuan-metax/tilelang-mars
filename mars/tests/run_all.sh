#!/usr/bin/env bash
# One-click functional test runner for tilelang-mars (real-card Mars GPU).
#
# Conditions:
#   - Linux x86_64 real-card machine with HPCC SDK at $HPCC_PATH (default /opt/hpcc)
#   - Python env with tilelang (hpcc build) + mars torch + runtime deps installed
#   - A free GPU; set CUDA_VISIBLE_DEVICES (default 1)
#
# Usage:
#   bash mars/tests/run_all.sh                 # run full suite
#   PYTHON=/path/to/venv/bin/python bash mars/tests/run_all.sh
#
# On shared machines, wrap with the GPU lock, e.g.:
#   flock -w 7200 /path/to/.gpu-test.lock bash mars/tests/run_all.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-$HOME/.tilelang-cache-mars-tests}"
export PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}"

# HPCC_PATH must be set before torch import (mars torch gates USE_HPCC on it);
# exporting here (before python starts) covers every test module.
[ -f "$HPCC_PATH/ompi/lib/libmpi.so.40" ] || {
    echo "ERROR: $HPCC_PATH/ompi/lib/libmpi.so.40 not found (tilelang import dependency)" >&2
    exit 1
}

PYTHON="${PYTHON:-python3}"
exec "$PYTHON" -m pytest "$HERE" -v -p no:cacheprovider "$@"
