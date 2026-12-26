"""Cross-platform OS abstraction for `core.xiufu_modules` (Windows & macOS)."""

import os
import sys
import tempfile
import time

from ._shim import subprocess

IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"
APP = "PatchHub"


# ---------- 路径 ----------
def _local_appdata():
    return os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), "AppData", "Local"
    )


def state_dir():
    """PatchHub state directory across Windows, macOS, and Linux."""
    if IS_WIN:
        return os.path.join(_local_appdata(), APP)
    if IS_MAC:
        return os.path.expanduser("~/Library/Application Support/" + APP)
    return os.path.join(
        os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"),
        APP,
    )


def cache_dir():
    """PatchHub cache directory across Windows, macOS, and Linux."""
    if IS_WIN:
        return os.path.join(_local_appdata(), APP, "Caches")
    if IS_MAC:
        return os.path.expanduser("~/Library/Caches/" + APP)
    return os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
        APP,
    )


def tmp_dir():
    return tempfile.gettempdir()


# ---------- 图片读写 ----------
def imread(path, flags=None):
    import cv2

    if not IS_WIN:
        return cv2.imread(path) if flags is None else cv2.imread(path, flags)
    import numpy as np

    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR if flags is None else flags)


def imwrite(path, img, params=None):
    import cv2

    if not IS_WIN:
        return (
            cv2.imwrite(path, img)
            if params is None
            else cv2.imwrite(path, img, params)
        )
    ok, buf = cv2.imencode(
        os.path.splitext(path)[1], img, [] if params is None else params
    )
    if ok:
        buf.tofile(path)
    return bool(ok)


def venv_python(venv):
    """Virtualenv python executable across Windows and POSIX."""
    return (
        os.path.join(venv, "Scripts", "python.exe")
        if IS_WIN
        else os.path.join(venv, "bin", "python")
    )


def exe_name(name):
    return name + ".exe" if IS_WIN else name


# ---------- uv ----------
def find_uv():
    import shutil

    for p in (
        shutil.which("uv"),
        os.path.expanduser("~/.local/bin/" + exe_name("uv")),
        os.path.join(state_dir(), "bin", exe_name("uv")),
    ):
        if p and os.path.exists(p):
            return p
    return None


def uv_hint():
    return (
        "请先安装 uv 或使用 PatchHub 内置 Python 环境"
        if IS_WIN
        else "终端运行 curl -LsSf https://astral.sh/uv/install.sh | sh"
    )


def uv_env():
    if not IS_WIN:
        return None
    return {
        **os.environ,
        "UV_PYTHON_INSTALL_DIR": os.path.join(state_dir(), "python"),
        "UV_CACHE_DIR": os.path.join(state_dir(), "uv-cache"),
        "UV_LINK_MODE": "copy",
        "PYTHONUTF8": "1",
    }


# ---------- 文件锁 ----------
_WIN_LOCK_AT = 1 << 20


def lock(f, block=False):
    """Exclusive file lock (`msvcrt` on Windows, `fcntl.flock` on macOS/Linux)."""
    if not IS_WIN:
        import fcntl

        fcntl.flock(f, fcntl.LOCK_EX if block else fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    import msvcrt

    f.flush()
    fd = f.fileno()
    while True:
        old = os.lseek(fd, 0, os.SEEK_CUR)
        os.lseek(fd, _WIN_LOCK_AT, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        except OSError:
            if not block:
                raise BlockingIOError("文件被别的进程锁着")
        finally:
            os.lseek(fd, old, os.SEEK_SET)
        time.sleep(0.1)


def unlock(f):
    if not IS_WIN:
        import fcntl

        fcntl.flock(f, fcntl.LOCK_UN)
        return
    import msvcrt

    f.flush()
    fd = f.fileno()
    old = os.lseek(fd, 0, os.SEEK_CUR)
    os.lseek(fd, _WIN_LOCK_AT, os.SEEK_SET)
    try:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    finally:
        os.lseek(fd, old, os.SEEK_SET)


# ---------- 进程 ----------
def win_alive(pid):
    import psutil

    try:
        return psutil.Process(int(pid)).status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False


def win_cmdline(pid):
    import psutil

    try:
        return " ".join(psutil.Process(int(pid)).cmdline())
    except (psutil.Error, ValueError, OSError):
        return ""


def win_processes(with_exe=False):
    import psutil

    out = []
    for p in psutil.process_iter(["pid", "cmdline", "name"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            out.append(
                (p.info["pid"], p.info["name"] or "", cmd)
                if with_exe
                else (p.info["pid"], cmd)
            )
        except (psutil.Error, TypeError):
            pass
    return out


def win_end(pid, force=False):
    import psutil

    try:
        p = psutil.Process(int(pid))
        p.kill() if force else p.terminate()
    except (psutil.Error, ValueError, OSError):
        pass


def detached_popen(cmd, **kw):
    if not IS_WIN:
        return subprocess.Popen(cmd, start_new_session=True, **kw)
    base = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    try:
        return subprocess.Popen(
            cmd, creationflags=base | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kw
        )
    except OSError:
        return subprocess.Popen(cmd, creationflags=base, **kw)


# ---------- 编码器 ----------
_nvenc = None
_vt_hevc = None


def _nvenc_ok():
    global _nvenc
    if _nvenc is None:
        try:
            r = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=256x144:r=24:d=0.34",
                    "-c:v",
                    "hevc_nvenc",
                    "-profile:v",
                    "main10",
                    "-pix_fmt",
                    "p010le",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                timeout=30,
            )
            _nvenc = r.returncode == 0
        except (OSError, RuntimeError, subprocess.SubprocessError):
            _nvenc = False
    return _nvenc


def _videotoolbox_ok():
    global _vt_hevc
    if _vt_hevc is None:
        if not IS_MAC:
            _vt_hevc = False
        else:
            try:
                r = subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc2=s=256x144:r=24:d=0.34",
                        "-c:v",
                        "hevc_videotoolbox",
                        "-profile:v",
                        "main10",
                        "-pix_fmt",
                        "p010le",
                        "-f",
                        "null",
                        "-",
                    ],
                    capture_output=True,
                    timeout=30,
                )
                _vt_hevc = r.returncode == 0
            except (OSError, RuntimeError, subprocess.SubprocessError):
                _vt_hevc = False
    return _vt_hevc


def preview_venc():
    """Cross-platform 10-bit HEVC preview encoder args (VideoToolbox / NVENC / libx265)."""
    if IS_MAC:
        if _videotoolbox_ok():
            return [
                "-c:v",
                "hevc_videotoolbox",
                "-profile:v",
                "main10",
                "-pix_fmt",
                "p010le",
                "-q:v",
                "95",
                "-tag:v",
                "hvc1",
            ]
        return [
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p10le",
            "-tag:v",
            "hvc1",
            "-x265-params",
            "log-level=error",
        ]
    if IS_WIN and _nvenc_ok():
        return [
            "-c:v",
            "hevc_nvenc",
            "-profile:v",
            "main10",
            "-pix_fmt",
            "p010le",
            "-preset",
            "p5",
            "-rc",
            "constqp",
            "-qp",
            "12",
            "-tag:v",
            "hvc1",
        ]
    return [
        "-c:v",
        "libx265",
        "-preset",
        "ultrafast",
        "-crf",
        "10",
        "-pix_fmt",
        "yuv420p10le",
        "-tag:v",
        "hvc1",
        "-x265-params",
        "log-level=error",
    ]


def torch_device(torch):
    """Select compute device: respects FLOWPATCH_DEVICE, else mps -> cuda -> cpu."""
    if IS_MAC:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    pref = os.environ.get("FLOWPATCH_DEVICE", "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if pref in ("auto", "mps", "metal") and mps_backend is not None and mps_backend.is_available():
        return "mps"
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    return "cpu"
