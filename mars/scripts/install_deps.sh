#!/usr/bin/env bash
# tilelang-mars 运行依赖安装脚本（离线感知）。
#
# 用法：
#   bash mars/scripts/install_deps.sh                       # 在线（有网环境）
#   WHEELHOUSE=/path/to/wheels bash mars/scripts/install_deps.sh   # 离线（真机）
#
# 可选环境变量：
#   PYTHON    目标 python（默认 python3；建议传入 venv 内解释器）
#   WHEELHOUSE  离线 wheel 目录（提供时走 --no-index --find-links）
#
# 安装后运行 tilelang 还需（HPCC SDK 环境）：
#   export HPCC_PATH=/opt/hpcc
#   export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
#   （tilelang import 依赖 $HPCC_PATH/ompi/lib/libmpi.so.40）
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ="$HERE/../requirements.txt"
PYTHON="${PYTHON:-python3}"

if [ ! -f "$REQ" ]; then
    echo "ERROR: $REQ not found" >&2
    exit 1
fi

if [ -n "${WHEELHOUSE:-}" ]; then
    if [ ! -d "$WHEELHOUSE" ]; then
        echo "ERROR: WHEELHOUSE=$WHEELHOUSE is not a directory" >&2
        exit 1
    fi
    echo "[install_deps] offline install from $WHEELHOUSE"
    "$PYTHON" -m pip install --no-index --find-links "$WHEELHOUSE" -r "$REQ"
else
    echo "[install_deps] online install (no WHEELHOUSE set)"
    "$PYTHON" -m pip install -r "$REQ"
fi

echo "[install_deps] done. Remember to set HPCC_PATH and LD_LIBRARY_PATH before running tilelang."
