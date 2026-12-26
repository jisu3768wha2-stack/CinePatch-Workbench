#!/usr/bin/env bash
set -euo pipefail

# CinePatchWorkbench (影视补丁工作台 v1.0.0) — macOS (Apple Silicon M1-M4 / Sonoma 14, Sequoia 15 & Tahoe 26) One-Click Setup & Launcher
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH:-}"

PATCHHUB_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "=========================================================="
echo "  影视补丁工作台 v1.0.0 (CinePatchWorkbench) · macOS 一键安装与启动"
echo "=========================================================="

# 1. Check Homebrew tools (python3, ffmpeg, node)
if ! command -v python3 >/dev/null 2>&1 || ! command -v ffmpeg >/dev/null 2>&1 || ! command -v node >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "[1/4] 正在通过 Homebrew 补齐缺失依赖 (python@3.13 / ffmpeg / node)..."
    command -v python3 >/dev/null 2>&1 || brew install python@3.13
    command -v ffmpeg >/dev/null 2>&1 || brew install ffmpeg
    command -v node >/dev/null 2>&1 || brew install node
  else
    echo "[!] 请先安装 Homebrew (https://brew.sh) 或手动安装 Python 3.13、FFmpeg 和 Node.js 后重试。"
    exit 1
  fi
else
  echo "[1/4] 基础工具已就绪: $(python3 --version) | node $(node --version) | ffmpeg OK"
fi

# 2. Create native ARM64 .venv & install MPS-enabled PyTorch + CinePatchWorkbench dependencies
if [ ! -x "$PATCHHUB_DIR/.venv/bin/python3" ]; then
  echo "[2/4] 首次运行：正在创建原生 ARM64 .venv 并安装依赖（含 MPS GPU 加速）..."
  python3 "$PATCHHUB_DIR/scripts/setup_deps.py" --mode venv --venv-dir "$PATCHHUB_DIR/.venv"
else
  echo "[2/4] 检测到已有 .venv，跳过重复安装。"
fi

# 3. Provision native macOS Firefox ESR with slimmed v2.1.2 Huohu Multi-Account kit
APP_DEST="$PATCHHUB_DIR/browser/Firefox.app"
RES_DEST="$APP_DEST/Contents/Resources"
KIT_DIR="$PATCHHUB_DIR/browser/macos-kit"

if [ ! -x "$APP_DEST/Contents/MacOS/firefox" ]; then
  echo "[3/4] 正在准备原生 macOS 火狐多账号浏览器..."
  if [ -d "/Applications/Firefox.app" ]; then
    echo "  -> 复制本机 /Applications/Firefox.app 到隔离便携目录..."
    cp -R "/Applications/Firefox.app" "$APP_DEST"
  else
    TMP_FF_WORK="$(mktemp -d)"
    TMP_DMG="$TMP_FF_WORK/firefox_esr.dmg"
    MNT_DIR="$TMP_FF_WORK/mnt"
    echo "  -> 从 Mozilla 官方 HTTPS 下载最新 Firefox ESR (macOS Universal)..."
    curl -fL "https://download.mozilla.org/?product=firefox-esr-latest-ssl&os=osx&lang=zh-CN" -o "$TMP_DMG"
    mkdir -p "$MNT_DIR"
    hdiutil attach "$TMP_DMG" -mountpoint "$MNT_DIR" -nobrowse -quiet
    cp -R "$MNT_DIR/Firefox.app" "$APP_DEST"
    hdiutil detach "$MNT_DIR" -quiet || true
    rm -rf "$TMP_FF_WORK"
  fi
fi

# Inject slimmed extension (zero WASM bloat, native ffmpeg helper route) & Darwin AutoConfig
if [ -d "$KIT_DIR" ] && [ -d "$RES_DEST" ]; then
  mkdir -p "$RES_DEST/defaults/pref" "$RES_DEST/distribution/extensions" "$RES_DEST/ext"
  cp -f "$KIT_DIR/mozilla.cfg" "$RES_DEST/mozilla.cfg"
  cp -f "$KIT_DIR/autoconfig.js" "$RES_DEST/defaults/pref/autoconfig.js"
  cp -f "$KIT_DIR/bam-network.js" "$RES_DEST/defaults/pref/bam-network.js"
  cp -f "$KIT_DIR/policies.json" "$RES_DEST/distribution/policies.json"
  if [ -f "$PATCHHUB_DIR/browser/ext/flow-ext.xpi" ]; then
    cp -f "$PATCHHUB_DIR/browser/ext/flow-ext.xpi" "$RES_DEST/ext/flow-ext.xpi"
    cp -f "$PATCHHUB_DIR/browser/ext/flow-ext.xpi" "$RES_DEST/distribution/extensions/browser-multi-account-manager-rebuild@local.dev.xpi"
  fi
  echo "  -> 清除隔离标记并执行本地 ad-hoc 签名以兼容 macOS 15/26 Gatekeeper..."
  xattr -cr "$APP_DEST" || true
  codesign --force --deep --sign - "$APP_DEST" >/dev/null 2>&1 || true
fi

mkdir -p "$PATCHHUB_DIR/projects" "$PATCHHUB_DIR/config"
if [ ! -f "$PATCHHUB_DIR/config/settings.json" ] && [ -f "$PATCHHUB_DIR/config/settings.example.json" ]; then
  cp -f "$PATCHHUB_DIR/config/settings.example.json" "$PATCHHUB_DIR/config/settings.json"
fi

# 4. Run doctor check & launch CinePatchWorkbench v1.0.0 Desktop App Window
echo "[4/4] 运行环境自检并启动 影视补丁工作台 v1.0.0 (CinePatchWorkbench)..."
"$PATCHHUB_DIR/.venv/bin/python3" -B -X utf8 "$PATCHHUB_DIR/scripts/run_cli.py" doctor || true
exec "$PATCHHUB_DIR/.venv/bin/python3" -B -X utf8 "$PATCHHUB_DIR/scripts/run_cli.py" app --port 19880
