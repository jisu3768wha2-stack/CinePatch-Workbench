#!/usr/bin/env bash
set -euo pipefail

# SPDX-License-Identifier: MIT
# PatchHub v2.1.0 — macOS Apple Silicon (M1-M4 / Sonoma 14, Sequoia 15 & Tahoe 26) One-Click App Installer
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH:-}"

INSTALLER_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_APP="$INSTALLER_DIR/PatchHub.app"
NO_LAUNCH=0

for arg in "$@"; do
  case "$arg" in
    --no-launch) NO_LAUNCH=1 ;;
  esac
done

echo "=================================================================="
echo "  PatchHub v2.1.0 · macOS Apple Silicon 原生安装与无损升级向导"
echo "=================================================================="

if [ ! -d "$SRC_APP/Contents/Resources/app" ]; then
  echo "[错误] 未在当前目录找到 PatchHub.app，请先完整解压安装包后再双击本脚本。" >&2
  exit 1
fi

# 1. Clear Gatekeeper quarantine attributes on extracted bundle
echo "[1/5] 清除 Gatekeeper 隔离属性 (xattr -cr)..."
xattr -cr "$SRC_APP" 2>/dev/null || true

# 2. Choose /Applications or ~/Applications without requiring root elevation if /Applications is unwritable
if [ -w "/Applications" ]; then
  DEST_DIR="/Applications"
else
  DEST_DIR="$HOME/Applications"
  mkdir -p "$DEST_DIR"
fi
DEST_APP="$DEST_DIR/PatchHub.app"
DEST_ROOT="$DEST_APP/Contents/Resources/app"

# Lossless upgrade safeguard: preserve existing user projects/, user_data/, config/settings.json, .venv, and Firefox.app
TMP_PRESERVE=""
if [ -d "$DEST_ROOT" ]; then
  echo "[2/5] 检测到已有安装 ($DEST_APP)，正在执行无损升级并保留用户工程与配置..."
  TMP_PRESERVE="$(mktemp -d)"
  trap 'rm -rf "$TMP_PRESERVE"' EXIT
  for keep_item in "projects" "user_data" "config/settings.json" ".venv" "browser/Firefox.app"; do
    if [ -e "$DEST_ROOT/$keep_item" ]; then
      mkdir -p "$(dirname "$TMP_PRESERVE/$keep_item")"
      mv "$DEST_ROOT/$keep_item" "$TMP_PRESERVE/$keep_item"
    fi
  done
  rm -rf "$DEST_APP"
else
  echo "[2/5] 正在安装 PatchHub.app 至 $DEST_APP ..."
fi

cp -R "$SRC_APP" "$DEST_APP"

if [ -n "$TMP_PRESERVE" ] && [ -d "$TMP_PRESERVE" ]; then
  for keep_item in "projects" "user_data" "config/settings.json" ".venv" "browser/Firefox.app"; do
    if [ -e "$TMP_PRESERVE/$keep_item" ]; then
      rm -rf "$DEST_ROOT/$keep_item"
      mkdir -p "$(dirname "$DEST_ROOT/$keep_item")"
      mv "$TMP_PRESERVE/$keep_item" "$DEST_ROOT/$keep_item"
    fi
  done
fi

mkdir -p "$DEST_ROOT/projects" "$DEST_ROOT/config"
if [ ! -f "$DEST_ROOT/config/settings.json" ] && [ -f "$DEST_ROOT/config/settings.example.json" ]; then
  cp -f "$DEST_ROOT/config/settings.example.json" "$DEST_ROOT/config/settings.json"
fi
chmod 755 "$DEST_APP/Contents/MacOS/PatchHubLauncher" \
  "$DEST_ROOT/启动工作台_macOS.command" \
  "$DEST_ROOT/安装与启动_macOS.command" 2>/dev/null || true

# 3. Verify Homebrew & provision ARM64 Python 3.13 + FFmpeg + Node.js + MPS .venv
echo "[3/5] 检查基础运行依赖 (Python 3 / FFmpeg / Node.js) 与 ARM64 .venv..."
if ! command -v python3 >/dev/null 2>&1 || ! command -v ffmpeg >/dev/null 2>&1 || ! command -v node >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "  -> 正在通过 Homebrew 自动补齐缺失工具..."
    command -v python3 >/dev/null 2>&1 || brew install python@3.13
    command -v ffmpeg >/dev/null 2>&1 || brew install ffmpeg
    command -v node >/dev/null 2>&1 || brew install node
  else
    echo "[提示] 未检测到 Homebrew (https://brew.sh)。请先安装 Homebrew 或手动安装 Python 3.13、FFmpeg 与 Node.js 后再次打开 PatchHub.app。" >&2
    exit 1
  fi
fi

if [ ! -x "$DEST_ROOT/.venv/bin/python3" ]; then
  echo "  -> 正在装配原生 Apple Silicon ARM64 .venv (含 PyTorch MPS 硬件加速)..."
  python3 "$DEST_ROOT/scripts/setup_deps.py" --mode venv --venv-dir "$DEST_ROOT/.venv"
else
  echo "  -> 已有 ARM64 .venv 环境，正在校验依赖完整性..."
fi

# 4. Provision official unmodified Mozilla Firefox ESR + v2.1.0 Huohu Multi-Account AutoConfig kit
echo "[4/5] 装配官方原版 Mozilla Firefox ESR (MPL-2.0) 与多账号直连扩展..."
FF_DEST="$DEST_ROOT/browser/Firefox.app"
FF_RES="$FF_DEST/Contents/Resources"
KIT_DIR="$DEST_ROOT/browser/macos-kit"

if [ ! -x "$FF_DEST/Contents/MacOS/firefox" ]; then
  if [ -d "/Applications/Firefox.app" ]; then
    echo "  -> 复用本机 /Applications/Firefox.app 到应用隔离目录..."
    cp -R "/Applications/Firefox.app" "$FF_DEST"
  else
    TMP_FF_WORK="$(mktemp -d)"
    TMP_DMG="$TMP_FF_WORK/firefox_esr.dmg"
    MNT_DIR="$TMP_FF_WORK/mnt"
    echo "  -> 从 Mozilla 官方 HTTPS 获取最新 Firefox ESR (macOS Universal)..."
    curl -fL "https://download.mozilla.org/?product=firefox-esr-latest-ssl&os=osx&lang=zh-CN" -o "$TMP_DMG"
    mkdir -p "$MNT_DIR"
    hdiutil attach "$TMP_DMG" -mountpoint "$MNT_DIR" -nobrowse -quiet
    cp -R "$MNT_DIR/Firefox.app" "$FF_DEST"
    hdiutil detach "$MNT_DIR" -quiet || true
    rm -rf "$TMP_FF_WORK"
  fi
fi

if [ -d "$KIT_DIR" ] && [ -d "$FF_RES" ]; then
  mkdir -p "$FF_RES/defaults/pref" "$FF_RES/distribution/extensions" "$FF_RES/ext"
  cp -f "$KIT_DIR/mozilla.cfg" "$FF_RES/mozilla.cfg"
  cp -f "$KIT_DIR/autoconfig.js" "$FF_RES/defaults/pref/autoconfig.js"
  cp -f "$KIT_DIR/bam-network.js" "$FF_RES/defaults/pref/bam-network.js"
  cp -f "$KIT_DIR/policies.json" "$FF_RES/distribution/policies.json"
  if [ -f "$DEST_ROOT/browser/ext/flow-ext.xpi" ]; then
    cp -f "$DEST_ROOT/browser/ext/flow-ext.xpi" "$FF_RES/ext/flow-ext.xpi"
    cp -f "$DEST_ROOT/browser/ext/flow-ext.xpi" "$FF_RES/distribution/extensions/browser-multi-account-manager-rebuild@local.dev.xpi"
  fi
  xattr -cr "$FF_DEST" 2>/dev/null || true
  codesign --force --deep --sign - "$FF_DEST" >/dev/null 2>&1 || true
fi

# 5. Local ad-hoc codesign & launch PatchHub.app
echo "[5/5] 执行 macOS 本地 ad-hoc 签名并运行环境自检..."
xattr -cr "$DEST_APP" 2>/dev/null || true
codesign --force --deep --sign - "$DEST_APP" >/dev/null 2>&1 || true
"$DEST_ROOT/.venv/bin/python3" -B -X utf8 "$DEST_ROOT/scripts/run_cli.py" doctor || true

echo "=================================================================="
echo "  安装完成！应用位置: $DEST_APP"
echo "  以后可直接从「启动台 / 应用程序」双击 PatchHub 图标启动。"
echo "=================================================================="

if [ "$NO_LAUNCH" -eq 0 ]; then
  open "$DEST_APP" || exec "$DEST_APP/Contents/MacOS/PatchHubLauncher"
fi
