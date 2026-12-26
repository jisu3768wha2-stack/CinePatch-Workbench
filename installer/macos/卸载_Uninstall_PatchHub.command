#!/usr/bin/env bash
set -euo pipefail

# SPDX-License-Identifier: MIT
# PatchHub v2.1.0 — macOS Clean Uninstaller (Safeguards user projects & config by default)

ASSUME_YES=0
PURGE_DATA=0

for arg in "$@"; do
  case "$arg" in
    -y|--yes) ASSUME_YES=1 ;;
    --purge-data) PURGE_DATA=1 ;;
  esac
done

echo "=================================================================="
echo "  PatchHub v2.1.0 · macOS 卸载工具（默认安全保护用户工程与配置）"
echo "=================================================================="

TARGETS=()
if [ -d "/Applications/PatchHub.app" ]; then
  TARGETS+=("/Applications/PatchHub.app")
fi
if [ -d "$HOME/Applications/PatchHub.app" ]; then
  TARGETS+=("$HOME/Applications/PatchHub.app")
fi

if [ "${#TARGETS[@]}" -eq 0 ]; then
  echo "[提示] 未在 /Applications 或 ~/Applications 中检测到已安装的 PatchHub.app。"
  exit 0
fi

echo "检测到以下已安装实例："
for t in "${TARGETS[@]}"; do
  echo "  - $t"
done

if [ "$ASSUME_YES" -ne 1 ]; then
  printf "\n确定要卸载 PatchHub.app 吗？（用户工程将自动备份至 ~/Documents）[y/N]: "
  read -r REPLY
  case "$REPLY" in
    [yY]|[yY][eE][sS]) ;;
    *)
      echo "已取消卸载。"
      exit 0
      ;;
  esac
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP_BASE="$HOME/Documents/PatchHub_UserData_Backup_${STAMP}"
BACKED_UP=0

for APP_PATH in "${TARGETS[@]}"; do
  APP_DATA_ROOT="$APP_PATH/Contents/Resources/app"
  if [ "$PURGE_DATA" -ne 1 ] && [ -d "$APP_DATA_ROOT" ]; then
    if [ -d "$APP_DATA_ROOT/projects" ] && [ -n "$(ls -A "$APP_DATA_ROOT/projects" 2>/dev/null || true)" ]; then
      mkdir -p "$BACKUP_BASE"
      cp -R "$APP_DATA_ROOT/projects" "$BACKUP_BASE/projects"
      BACKED_UP=1
    fi
    if [ -d "$APP_DATA_ROOT/user_data" ] && [ -n "$(ls -A "$APP_DATA_ROOT/user_data" 2>/dev/null || true)" ]; then
      mkdir -p "$BACKUP_BASE"
      cp -R "$APP_DATA_ROOT/user_data" "$BACKUP_BASE/user_data"
      BACKED_UP=1
    fi
    if [ -f "$APP_DATA_ROOT/config/settings.json" ]; then
      mkdir -p "$BACKUP_BASE/config"
      cp -f "$APP_DATA_ROOT/config/settings.json" "$BACKUP_BASE/config/settings.json"
      BACKED_UP=1
    fi
  fi

  echo "正在移除 $APP_PATH ..."
  rm -rf "$APP_PATH"
done

if [ "$BACKED_UP" -eq 1 ]; then
  echo "[已保护用户数据] 您的工程与配置文件已安全备份至: $BACKUP_BASE"
fi
echo "[完成] PatchHub v2.1.0 已从 macOS 卸载。"
