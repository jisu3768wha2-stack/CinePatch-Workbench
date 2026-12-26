#!/usr/bin/env bash
set -euo pipefail

# SPDX-License-Identifier: MIT
# CinePatchWorkbench v1.0.0 — macOS Clean Uninstaller (Safeguards user projects & config)

ASSUME_YES=0
PURGE_DATA=0

for arg in "$@"; do
  case "$arg" in
    -y|--yes) ASSUME_YES=1 ;;
    --purge-data) PURGE_DATA=1 ;;
  esac
done

echo "=================================================================="
echo "  影视补丁工作台 v1.0.0 (CinePatchWorkbench) · macOS 卸载工具"
echo "=================================================================="

TARGETS=()
for app_name in "CinePatchWorkbench.app" "PatchHub.app"; do
  if [ -d "/Applications/$app_name" ]; then
    TARGETS+=("/Applications/$app_name")
  fi
  if [ -d "$HOME/Applications/$app_name" ]; then
    TARGETS+=("$HOME/Applications/$app_name")
  fi
done

if [ "${#TARGETS[@]}" -eq 0 ]; then
  echo "[提示] 未在 /Applications 或 ~/Applications 中检测到已安装的 影视补丁工作台。"
  exit 0
fi

echo "检测到以下已安装实例："
for t in "${TARGETS[@]}"; do
  echo "  - $t"
done

if [ "$ASSUME_YES" -ne 1 ]; then
  printf "\n确定要卸载吗？（用户工程将自动备份至 ~/Documents）[y/N]: "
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
BACKUP_BASE="$HOME/Documents/CinePatchWorkbench_UserData_Backup_${STAMP}"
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
echo "[完成] 影视补丁工作台 v1.0.0 已从 macOS 卸载。"
