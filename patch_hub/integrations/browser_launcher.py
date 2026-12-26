"""Cross-platform launcher for the bundled PatchHub multi-account Firefox browser."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from patch_hub.bootstrap import PATCHHUB_ROOT
from patch_hub.config import Settings, load_settings


def _is_populated_profile(path: Path) -> bool:
    return path.is_dir() and any(
        (path / marker).exists()
        for marker in ("cookies.sqlite", "places.sqlite", "prefs.js", "containers.json")
    )


def resolve_browser_executable(settings: Settings | None = None) -> Path | None:
    """Locate the bundled Firefox executable inside `PatchHub/browser/` (with fallback)."""
    cfg = settings or load_settings()
    browser_root = cfg.resolved_browser_root
    candidates: list[Path] = []
    if sys.platform == "win32":
        candidates.extend(
            [
                browser_root / "firefox" / "firefox.exe",
                PATCHHUB_ROOT / "browser" / "firefox" / "firefox.exe",
            ]
        )
        local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        candidates.append(local_app / "Programs" / "火狐多账号管理器" / "firefox" / "firefox.exe")
    elif sys.platform == "darwin":
        candidates.extend(
            [
                browser_root / "Firefox.app" / "Contents" / "MacOS" / "firefox",
                PATCHHUB_ROOT / "browser" / "Firefox.app" / "Contents" / "MacOS" / "firefox",
                Path("/Applications/火狐多账号管理器.app/Contents/MacOS/firefox"),
                Path("/Applications/Firefox.app/Contents/MacOS/firefox"),
            ]
        )
    else:
        candidates.extend(
            [
                browser_root / "firefox" / "firefox",
                PATCHHUB_ROOT / "browser" / "firefox" / "firefox",
            ]
        )

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def resolve_browser_profile_dir() -> Path:
    """Reuse existing logged-in Huohu profile if populated, else use PatchHub's own profile."""
    if sys.platform == "win32":
        appdata = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        legacy = appdata / "火狐多账号管理器" / "profile"
        default_dir = appdata / "PatchHub" / "browser-profile"
    elif sys.platform == "darwin":
        app_sup = Path.home() / "Library" / "Application Support"
        legacy = app_sup / "火狐多账号管理器" / "profile"
        default_dir = app_sup / "PatchHub" / "browser-profile"
    else:
        cfg_root = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
        legacy = cfg_root / "火狐多账号管理器" / "profile"
        default_dir = cfg_root / "PatchHub" / "browser-profile"

    if _is_populated_profile(legacy):
        return legacy
    default_dir.mkdir(parents=True, exist_ok=True)
    return default_dir


def resolve_browser_info(settings: Settings | None = None) -> dict[str, Any]:
    exe = resolve_browser_executable(settings)
    profile = resolve_browser_profile_dir()
    cfg = settings or load_settings()
    xpi = cfg.resolved_browser_root / "ext" / "flow-ext.xpi"
    return {
        "browser_exe": str(exe) if exe else None,
        "browser_found": bool(exe and exe.is_file()),
        "browser_root": str(cfg.resolved_browser_root),
        "extension_xpi": str(xpi) if xpi.is_file() else None,
        "profile_dir": str(profile),
        "profile_populated": _is_populated_profile(profile),
    }


def launch_bundled_browser(settings: Settings | None = None) -> dict[str, Any]:
    """Launch the bundled multi-account Firefox visibly as a detached process."""
    info = resolve_browser_info(settings)
    exe_str = info["browser_exe"]
    if not exe_str:
        raise FileNotFoundError(
            f"Bundled browser executable not found under {info['browser_root']}"
        )
    exe = Path(exe_str)
    profile = Path(info["profile_dir"])
    args = [str(exe), "-profile", str(profile), "-no-remote", "-allow-downgrade"]

    if sys.platform == "win32":
        # Detach so closing the parent shell / API worker does not kill Firefox.
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        proc = subprocess.Popen(
            args,
            cwd=str(exe.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
            close_fds=True,
        )
    else:
        proc = subprocess.Popen(
            args,
            cwd=str(exe.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )

    return {
        "ok": True,
        "pid": proc.pid,
        **info,
    }
