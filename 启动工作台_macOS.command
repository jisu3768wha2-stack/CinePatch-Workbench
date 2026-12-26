#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH:-}"

PATCHHUB_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ -n "${PATCHHUB_PYTHON:-}" ] && [ -x "${PATCHHUB_PYTHON}" ]; then
    PY_BIN="${PATCHHUB_PYTHON}"
elif [ -x "$PATCHHUB_DIR/.venv/bin/python3" ]; then
    PY_BIN="$PATCHHUB_DIR/.venv/bin/python3"
elif [ -x "$PATCHHUB_DIR/.venv/bin/python" ]; then
    PY_BIN="$PATCHHUB_DIR/.venv/bin/python"
elif [ -x "$PATCHHUB_DIR/engine/runtime/bin/python3" ]; then
    PY_BIN="$PATCHHUB_DIR/engine/runtime/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    PY_BIN="$(command -v python3)"
else
    echo "[CinePatchWorkbench v1.0.0] 未找到 python3，请先运行 ./安装与启动_macOS.command" >&2
    exit 1
fi

if [ $# -eq 0 ]; then
    echo "[CinePatchWorkbench v1.0.0] Launching Desktop Workbench (zero-bloat app window)..."
    exec "$PY_BIN" -B -X utf8 "$PATCHHUB_DIR/scripts/run_cli.py" app --port 19880
fi

exec "$PY_BIN" -B -X utf8 "$PATCHHUB_DIR/scripts/run_cli.py" "$@"
