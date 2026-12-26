"""Zero-bloat native-feeling desktop app shell for PatchHub v2.1.0.

Starts the local FastAPI workbench on ``127.0.0.1:<port>`` (auto-incrementing if busy),
waits for ``/api/health`` readiness, and opens a chromeless ``--app`` window via the
OS-installed Microsoft Edge or Google Chrome (zero 200 MB PySide6/Electron overhead).

Falls back cleanly to ``open`` on macOS or ``webbrowser.open`` on Linux/headless systems.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser

from patch_hub.config import Settings, load_settings

logger = logging.getLogger(__name__)

APP_TITLE = "影视补丁工作台 v1.0.0"
DEFAULT_WIDTH = 1460
DEFAULT_HEIGHT = 940


def _is_port_available(host: str, port: int) -> bool:
    """Return True if ``(host, port)`` is free to bind without colliding with an active server."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    probe_host = "127.0.0.1" if host in {"0.0.0.0", ""} else host
    # First probe whether anything is already accepting connections.
    try:
        with socket.socket(family, socket.SOCK_STREAM) as conn:
            conn.settimeout(0.2)
            if conn.connect_ex((probe_host, port)) == 0:
                return False
    except OSError:
        pass
    # Confirm we can actually bind (no SO_REUSEADDR on Windows to avoid dual-bind illusion).
    try:
        with socket.socket(family, socket.SOCK_STREAM) as srv:
            if sys.platform != "win32":
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((host, port))
            return True
    except OSError:
        return False


def find_free_port(host: str = "127.0.0.1", preferred_port: int = 19880, max_tries: int = 50) -> int:
    """Return ``preferred_port`` when available, otherwise scan upward for a free local port."""
    base = max(1024, min(65500, int(preferred_port)))
    for offset in range(max_tries):
        cand = base + offset
        if cand > 65535:
            break
        if _is_port_available(host, cand):
            return cand
    # Last resort: ask OS for an ephemeral port.
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_for_server(base_url: str, timeout_s: float = 20.0) -> bool:
    """Poll ``/api/health`` (falling back to ``/api/doctor``) until HTTP 200 is returned."""
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    base = base_url.rstrip("/")
    health_url = f"{base}/api/health"
    doctor_url = f"{base}/api/doctor"
    while time.monotonic() < deadline:
        for url in (health_url, doctor_url):
            try:
                with urlopen(url, timeout=1.0) as resp:
                    if 200 <= int(getattr(resp, "status", 0)) < 300:
                        return True
            except (URLError, OSError, TimeoutError, ValueError):
                continue
        time.sleep(0.15)
    return False


def _candidate_browsers(preference: str = "auto") -> list[tuple[str, Path]]:
    """Locate Chromium-based browsers supporting chromeless ``--app=`` desktop mode."""
    pref = (preference or "auto").strip().lower()
    if pref == "system":
        return []

    found: list[tuple[str, Path]] = []

    def _add(kind: str, raw: str | Path | None) -> None:
        if not raw:
            return
        p = Path(raw)
        if p.is_file() and all(existing.resolve() != p.resolve() for _, existing in found):
            found.append((kind, p))

    if sys.platform == "win32":
        pf = os.environ.get("ProgramFiles", "")
        pf86 = os.environ.get("ProgramFiles(x86)", "")
        local_app = os.environ.get("LOCALAPPDATA", "")

        edge_paths = [
            Path(pf86) / "Microsoft" / "Edge" / "Application" / "msedge.exe" if pf86 else None,
            Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe" if pf else None,
            Path(local_app) / "Microsoft" / "Edge" / "Application" / "msedge.exe" if local_app else None,
            shutil.which("msedge"),
        ]
        chrome_paths = [
            Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe" if pf else None,
            Path(pf86) / "Google" / "Chrome" / "Application" / "chrome.exe" if pf86 else None,
            Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe" if local_app else None,
            shutil.which("chrome"),
        ]
        ordered = (
            [("chrome", chrome_paths), ("edge", edge_paths)]
            if pref == "chrome"
            else [("edge", edge_paths), ("chrome", chrome_paths)]
        )
        for kind, paths in ordered:
            if pref in {"edge", "chrome"} and kind != pref:
                continue
            for item in paths:
                _add(kind, item)

    elif sys.platform == "darwin":
        home = Path.home()
        chrome_paths = [
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            home / "Applications" / "Google Chrome.app" / "Contents" / "MacOS" / "Google Chrome",
            Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        ]
        edge_paths = [
            Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
            home / "Applications" / "Microsoft Edge.app" / "Contents" / "MacOS" / "Microsoft Edge",
        ]
        ordered = (
            [("edge", edge_paths), ("chrome", chrome_paths)]
            if pref == "edge"
            else [("chrome", chrome_paths), ("edge", edge_paths)]
        )
        for kind, paths in ordered:
            if pref in {"edge", "chrome"} and kind != pref:
                continue
            for item in paths:
                _add(kind, item)

    else:
        for kind, bins in (
            ("edge", ("microsoft-edge", "microsoft-edge-stable")),
            ("chrome", ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")),
        ):
            if pref in {"edge", "chrome"} and kind != pref:
                continue
            for b in bins:
                _add(kind, shutil.which(b))

    return found


def open_desktop_window(
    url: str,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    profile_dir: Path | None = None,
    browser_preference: str = "auto",
) -> dict[str, Any]:
    """Launch ``url`` in a standalone chromeless app window with graceful OS fallback.

    Returns metadata including ``mode``, ``browser``, and optional ``process`` handle
    (when a dedicated window process is directly owned and can be waited on).
    """
    candidates = _candidate_browsers(browser_preference)
    if candidates:
        kind, exe = candidates[0]
        cmd = [
            str(exe),
            f"--app={url}",
            f"--window-size={int(width)},{int(height)}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
        ]
        if profile_dir is not None:
            try:
                profile_dir.mkdir(parents=True, exist_ok=True)
                cmd.append(f"--user-data-dir={profile_dir}")
            except OSError:
                pass
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
            return {
                "mode": "app_window",
                "browser": kind,
                "executable": str(exe),
                "pid": proc.pid,
                "process": proc,
                "url": url,
            }
        except OSError as exc:
            logger.warning("Failed to launch %s app window (%s); falling back to system browser", kind, exc)

    if sys.platform == "darwin":
        try:
            subprocess.Popen(["open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return {"mode": "system_open", "browser": "macos_open", "process": None, "url": url}
        except OSError:
            pass

    opened = webbrowser.open(url, new=1, autoraise=True)
    return {
        "mode": "webbrowser",
        "browser": "default",
        "opened": bool(opened),
        "process": None,
        "url": url,
    }


def launch_desktop_app(
    settings: Settings | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    no_browser: bool = False,
    browser_preference: str = "auto",
) -> int:
    """Run the PatchHub FastAPI server in a background thread and open the desktop app window."""
    import uvicorn

    from patch_hub.server import create_app

    base_cfg = settings or load_settings()
    bind_host = (host or base_cfg.web_host or "127.0.0.1").strip()
    preferred_port = int(port if port is not None else (base_cfg.web_port or 19880))
    chosen_port = find_free_port(bind_host, preferred_port)
    if chosen_port != preferred_port:
        print(
            f"[{APP_TITLE}] Port {preferred_port} is busy, automatically switched to {chosen_port}.",
            flush=True,
        )

    # Keep server CORS/origin whitelist synchronized with the actual chosen port.
    cfg = base_cfg.model_copy(update={"web_host": bind_host, "web_port": chosen_port})
    os.environ.setdefault("PATCHHUB_REQUIRE_TOKEN", "1")

    url_host = "127.0.0.1" if bind_host in {"0.0.0.0", "::"} else bind_host
    app_url = f"http://{url_host}:{chosen_port}"

    app = create_app(settings=cfg)
    uv_config = uvicorn.Config(
        app,
        host=bind_host,
        port=chosen_port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(uv_config)
    server_errors: list[BaseException] = []

    def _run_server() -> None:
        try:
            server.run()
        except BaseException as exc:  # pragma: no cover - surfaced to main thread
            server_errors.append(exc)

    thread = threading.Thread(target=_run_server, name="patchhub-desktop-server", daemon=True)
    thread.start()

    ready = wait_for_server(app_url, timeout_s=20.0)
    if server_errors:
        print(f"[{APP_TITLE}] Server failed to start: {server_errors[0]}", file=sys.stderr, flush=True)
        return 1
    if not ready:
        print(f"[{APP_TITLE}] Timed out waiting for server at {app_url}", file=sys.stderr, flush=True)
        server.should_exit = True
        thread.join(timeout=3.0)
        return 1

    print(f"[{APP_TITLE}] Workbench ready at {app_url}", flush=True)

    stop_event = threading.Event()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_event.set()
        server.should_exit = True

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_sig)
            except (ValueError, OSError):
                pass

    win_info: dict[str, Any] | None = None
    try:
        if not no_browser:
            profile_dir = cfg.resolved_cache_dir / "desktop_app_profile"
            win_info = open_desktop_window(
                app_url,
                width=width,
                height=height,
                profile_dir=profile_dir,
                browser_preference=browser_preference,
            )
            print(
                f"[{APP_TITLE}] Window opened ({win_info.get('mode')} / {win_info.get('browser')})",
                flush=True,
            )
        proc = win_info.get("process") if win_info else None
        if proc is not None:
            start_ts = time.monotonic()
            while not stop_event.is_set() and thread.is_alive():
                rc = proc.poll()
                if rc is not None:
                    # If the browser delegated immediately (<1.5s) to an existing instance,
                    # stay alive until Ctrl+C instead of prematurely shutting down the server.
                    if time.monotonic() - start_ts < 1.5:
                        proc = None
                        continue
                    break
                stop_event.wait(0.35)
        else:
            while not stop_event.is_set() and thread.is_alive():
                stop_event.wait(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    return 0
