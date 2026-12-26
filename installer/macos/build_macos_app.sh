#!/usr/bin/env bash
set -euo pipefail

# CinePatchWorkbench (影视补丁工作台 v1.0.0) — macOS Apple Silicon .app bundle & optional .dmg builder
# Cross-platform automated installer zip builder: python3 scripts/build_installers.py
# Privacy-audited: strictly excludes projects/, .cache/, dist/, *.kdbx, cookies, tokens, and Windows binaries.
# Usage:
#   ./build_macos_app.sh              # Build CinePatchWorkbench.app inside dist/macos/
#   ./build_macos_app.sh --dmg        # Also create compressed CinePatchWorkbench_v1.0.0_macOS_AppleSilicon.dmg
#   ./build_macos_app.sh --dry-run    # Print plan without copying or creating archives

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
VERSION="$(cat "$REPO_ROOT/VERSION" 2>/dev/null | tr -d '[:space:]' || echo '1.0.0')"
APP_NAME="CinePatchWorkbench"
BUNDLE_ID="local.cinepatch.workbench"
OUT_DIR="$REPO_ROOT/dist/macos"
APP_BUNDLE="$OUT_DIR/${APP_NAME}.app"
DMG_PATH="$REPO_ROOT/dist/${APP_NAME}_v${VERSION}_macOS_AppleSilicon.dmg"

BUILD_DMG=0
DRY_RUN=0

for arg in "$@"; do
  case "$arg" in
    --dmg) BUILD_DMG=1 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      sed -n '3,10p' "$0"
      exit 0
      ;;
    *)
      echo "[Error] Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

echo "[CinePatchWorkbench v${VERSION}] macOS Apple Silicon App Bundle Builder"
echo "  Source root : $REPO_ROOT"
echo "  App bundle  : $APP_BUNDLE"
echo "  Create DMG  : $BUILD_DMG"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[Dry-Run] Validated paths and options. No files written."
  exit 0
fi

if [ "$(uname -s)" != "Darwin" ]; then
  echo "[Warning] Not running on macOS; skipping codesign/hdiutil steps." >&2
fi

rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS"
mkdir -p "$APP_BUNDLE/Contents/Resources/app"

# 1. Copy first-party Apple .icns icon
if [ -f "$SCRIPT_DIR/CinePatchWorkbench.icns" ]; then
  cp -f "$SCRIPT_DIR/CinePatchWorkbench.icns" "$APP_BUNDLE/Contents/Resources/CinePatchWorkbench.icns"
fi

# 2. Generate Info.plist referencing CinePatchWorkbench.icns & arm64 priority
cat > "$APP_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleDisplayName</key>
  <string>影视补丁工作台 v${VERSION}</string>
  <key>CFBundleIdentifier</key>
  <string>${BUNDLE_ID}</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleExecutable</key>
  <string>CinePatchWorkbenchLauncher</string>
  <key>CFBundleIconFile</key>
  <string>CinePatchWorkbench.icns</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>LSArchitecturePriority</key>
  <array>
    <string>arm64</string>
  </array>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

# 3. Generate native launcher executable invoking zero-bloat desktop app shell
cat > "$APP_BUNDLE/Contents/MacOS/CinePatchWorkbenchLauncher" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="/opt/homebrew/bin:/usr/local/bin:${PATH:-}"

CONTENTS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_ROOT="$CONTENTS_DIR/Resources/app"

if [ ! -f "$APP_ROOT/config/settings.json" ] && [ -f "$APP_ROOT/config/settings.example.json" ]; then
  cp -f "$APP_ROOT/config/settings.example.json" "$APP_ROOT/config/settings.json" 2>/dev/null || true
fi
mkdir -p "$APP_ROOT/projects" 2>/dev/null || true

if [ -x "$APP_ROOT/.venv/bin/python3" ]; then
  exec "$APP_ROOT/.venv/bin/python3" -B -X utf8 "$APP_ROOT/scripts/run_cli.py" app --port 19880
fi

# First-time bootstrap: if launched from Finder without a TTY, open Terminal.app visibly
if [ ! -t 1 ] && command -v osascript >/dev/null 2>&1; then
  osascript - "$APP_ROOT/安装与启动_macOS.command" <<'APPLESCRIPT'
on run argv
  set setupScript to POSIX path of (item 1 of argv)
  tell application "Terminal"
    activate
    do script "bash " & quoted form of setupScript
  end tell
end run
APPLESCRIPT
  exit 0
fi

exec "$APP_ROOT/安装与启动_macOS.command"
EOF
chmod 755 "$APP_BUNDLE/Contents/MacOS/CinePatchWorkbenchLauncher"

# 4. Copy clean runtime payloads (strictly excluding private data, caches, Windows binaries, secrets)
DEST="$APP_BUNDLE/Contents/Resources/app"
if command -v rsync >/dev/null 2>&1; then
  rsync -a \
    --exclude='.git/' \
    --exclude='.deps/' \
    --exclude='.cache/' \
    --exclude='.pytest_cache/' \
    --exclude='.upgrade_backup/' \
    --exclude='projects/' \
    --exclude='dist/' \
    --exclude='release/' \
    --exclude='node_modules/' \
    --exclude='.wrangler/' \
    --exclude='__pycache__/' \
    --exclude='engine/runtime/' \
    --exclude='engine/support/' \
    --exclude='engine/models/' \
    --exclude='browser/firefox/' \
    --exclude='installer/windows/' \
    --exclude='user_data/' \
    --exclude='*.kdbx' \
    --exclude='*.kdbx.*' \
    --exclude='*.bak' \
    --exclude='*.bak_*' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    --exclude='*.log' \
    --exclude='*.tmp' \
    --exclude='*.exe' \
    --exclude='*.dll' \
    --exclude='*.pyd' \
    --exclude='cookies.sqlite' \
    --exclude='key4.db' \
    --exclude='logins.json' \
    --exclude='ai-endpoint.json' \
    --exclude='bam-ai-endpoint.json' \
    --exclude='bam-ai-config.json' \
    --exclude='.muse-secrets.local.json' \
    --exclude='.mcp-secrets.local.json' \
    --exclude='.env' \
    --exclude='打开账号浏览器.lnk' \
    --exclude='启动工作台_Windows.cmd' \
    --exclude='打包发布版.cmd' \
    "$REPO_ROOT/" "$DEST/"
else
  echo "[Error] rsync is required to assemble the macOS bundle cleanly." >&2
  exit 1
fi

# Populate config template only
rm -f "$DEST/config/settings.json"
cp -f "$REPO_ROOT/config/settings.example.json" "$DEST/config/settings.example.json"

# Populate macOS Firefox AutoConfig kit if source firefox config exists
if [ -d "$REPO_ROOT/browser/firefox" ]; then
  mkdir -p "$DEST/browser/macos-kit"
  for pair in \
    "mozilla.cfg:mozilla.cfg" \
    "defaults/pref/autoconfig.js:autoconfig.js" \
    "defaults/pref/bam-network.js:bam-network.js" \
    "distribution/policies.json:policies.json"; do
    src_rel="${pair%%:*}"
    dst_name="${pair##*:}"
    if [ -f "$REPO_ROOT/browser/firefox/$src_rel" ]; then
      cp -f "$REPO_ROOT/browser/firefox/$src_rel" "$DEST/browser/macos-kit/$dst_name"
    fi
  done
fi

chmod 755 "$DEST/启动工作台_macOS.command" "$DEST/安装与启动_macOS.command" "$DEST/scripts/patchhub.sh" 2>/dev/null || true

# Copy one-click installer & uninstaller commands next to CinePatchWorkbench.app
cp -f "$SCRIPT_DIR/Install_CinePatchWorkbench.command" "$OUT_DIR/Install_CinePatchWorkbench.command"
cp -f "$SCRIPT_DIR/Uninstall_CinePatchWorkbench.command" "$OUT_DIR/Uninstall_CinePatchWorkbench.command"
chmod 755 "$OUT_DIR/Install_CinePatchWorkbench.command" "$OUT_DIR/Uninstall_CinePatchWorkbench.command"

# 5. Local ad-hoc codesign on macOS
if [ "$(uname -s)" = "Darwin" ]; then
  xattr -cr "$APP_BUNDLE" || true
  codesign --force --deep --sign - "$APP_BUNDLE"
fi

# 6. Optional compressed DMG creation
if [ "$BUILD_DMG" -eq 1 ]; then
  if ! command -v hdiutil >/dev/null 2>&1; then
    echo "[Error] hdiutil not available; DMG creation requires macOS." >&2
    exit 1
  fi
  mkdir -p "$REPO_ROOT/dist"
  STAGING="$(mktemp -d)"
  trap 'rm -rf "$STAGING"' EXIT
  cp -R "$APP_BUNDLE" "$STAGING/"
  cp -f "$SCRIPT_DIR/Install_CinePatchWorkbench.command" "$STAGING/"
  cp -f "$SCRIPT_DIR/Uninstall_CinePatchWorkbench.command" "$STAGING/"
  ln -s /Applications "$STAGING/Applications"
  rm -f "$DMG_PATH"
  hdiutil create -volname "${APP_NAME} v${VERSION}" -srcfolder "$STAGING" -ov -format UDZO "$DMG_PATH"
  echo "[Done] Created DMG: $DMG_PATH"
fi

echo "[Done] Built app bundle: $APP_BUNDLE"
