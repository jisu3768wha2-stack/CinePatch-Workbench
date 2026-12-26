#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH:-}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PATCHHUB_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ -n "${PATCHHUB_PYTHON:-}" ] && [ -x "${PATCHHUB_PYTHON}" ]; then
    PY_BIN="${PATCHHUB_PYTHON}"
elif [ -x "$PATCHHUB_DIR/.venv/bin/python3" ]; then
    PY_BIN="$PATCHHUB_DIR/.venv/bin/python3"
elif [ -x "$PATCHHUB_DIR/.venv/bin/python" ]; then
    PY_BIN="$PATCHHUB_DIR/.venv/bin/python"
elif [ -n "${PATCHHUB_FLOWPATCH_HOME:-}" ] && [ -x "${PATCHHUB_FLOWPATCH_HOME}/runtime/bin/python3" ]; then
    PY_BIN="${PATCHHUB_FLOWPATCH_HOME}/runtime/bin/python3"
elif [ -n "${PATCHHUB_FLOWPATCH_HOME:-}" ] && [ -x "${PATCHHUB_FLOWPATCH_HOME}/runtime/python" ]; then
    PY_BIN="${PATCHHUB_FLOWPATCH_HOME}/runtime/python"
elif [ -x "$PATCHHUB_DIR/FlowPatch/runtime/bin/python3" ]; then
    PY_BIN="$PATCHHUB_DIR/FlowPatch/runtime/bin/python3"
elif [ -x "$PATCHHUB_DIR/FlowPatch/runtime/python" ]; then
    PY_BIN="$PATCHHUB_DIR/FlowPatch/runtime/python"
elif command -v python3 >/dev/null 2>&1; then
    PY_BIN="$(command -v python3)"
else
    PY_BIN="python"
fi

if [ $# -eq 0 ]; then
    echo "[PatchHub] Starting Web Workbench at http://127.0.0.1:19880 ..."
    exec "$PY_BIN" -B -X utf8 "$PATCHHUB_DIR/scripts/run_cli.py" serve --port 19880
fi

exec "$PY_BIN" -B -X utf8 "$PATCHHUB_DIR/scripts/run_cli.py" "$@"
