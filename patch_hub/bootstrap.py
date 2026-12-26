"""Cross-platform deterministic bootstrap for PatchHub v2.0 (Windows x64 & macOS Apple Silicon).

In PatchHub v2.0 on Windows, all Python dependencies are unified directly into
the single bundled runtime (`engine/runtime/Lib/site-packages`, with `import site`
enabled in `python313._pth`). Legacy `.deps` overlay directories are still
supported if explicitly present or configured via `PATCHHUB_RUNTIME_ROOT`.

Calling `bootstrap()` wires `sys.path` idempotently on both Windows and macOS:
  1. Insert PatchHub project root at index 0.
  2. Append an optional overlay `deps_dir` ONLY when explicitly configured or
     when a legacy `PatchHub/.deps` directory exists.
  3. Append `settings.flowpatch_home` (when present) so engine modules
     (`v9_matting`, `v9_core`, `v9_verify`, `compositor_v8`, etc.) resolve.
  4. Resolve `FFMPEG_BIN` via `imageio_ffmpeg.get_ffmpeg_exe()` or system `ffmpeg`
     (e.g. Homebrew `/opt/homebrew/bin/ffmpeg` on macOS).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys

PATCHHUB_ROOT = Path(__file__).resolve().parent.parent

_BOOTSTRAPPED = False
FFMPEG_BIN: str | None = None


def detect_os() -> str:
    """Return normalized OS identifier: 'windows', 'macos', or 'linux'."""
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def default_flowpatch_home() -> Path:
    """Discover FlowPatch home directory without hardcoding drive letters."""
    env_home = os.environ.get("PATCHHUB_FLOWPATCH_HOME")
    if env_home:
        return Path(env_home).expanduser()

    candidates: list[Path] = [
        PATCHHUB_ROOT / "engine",
        PATCHHUB_ROOT / "FlowPatch",
        PATCHHUB_ROOT.parent / "FlowPatch",
        Path.home() / "FlowPatch",
    ]
    if sys.platform == "darwin":
        candidates.append(Path("/Applications/FlowPatch.app/Contents/Resources"))
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def _read_config_value(key: str) -> str | None:
    cfg_path = PATCHHUB_ROOT / "config" / "settings.json"
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        except Exception:
            pass
    return None


def _read_flowpatch_home_from_config() -> Path:
    env_home = os.environ.get("PATCHHUB_FLOWPATCH_HOME")
    if env_home:
        return Path(env_home).expanduser()
    raw = _read_config_value("flowpatch_home")
    if raw:
        p = Path(raw).expanduser()
        return p if p.is_absolute() else (PATCHHUB_ROOT / p).resolve()
    return default_flowpatch_home()


def _read_deps_dir_from_config() -> Path | None:
    env_deps = os.environ.get("PATCHHUB_RUNTIME_ROOT")
    if env_deps:
        p = Path(env_deps).expanduser()
        return p if p.is_absolute() else (PATCHHUB_ROOT / p).resolve()
    raw = _read_config_value("runtime_root")
    if raw:
        p = Path(raw).expanduser()
        resolved = p if p.is_absolute() else (PATCHHUB_ROOT / p).resolve()
        if resolved.is_dir():
            return resolved
    legacy_deps = PATCHHUB_ROOT / ".deps"
    if legacy_deps.is_dir():
        return legacy_deps
    return None


def _ensure_at_index_zero(path_str: str) -> None:
    norm = os.path.normcase(os.path.abspath(path_str))
    sys.path = [p for p in sys.path if os.path.normcase(os.path.abspath(p or ".")) != norm]
    sys.path.insert(0, path_str)


def _ensure_appended(path_str: str) -> None:
    norm = os.path.normcase(os.path.abspath(path_str))
    for existing in sys.path:
        if os.path.normcase(os.path.abspath(existing or ".")) == norm:
            return
    sys.path.append(path_str)


def _wire_pywin32_paths(deps_dir: Path) -> None:
    if sys.platform != "win32":
        return
    for sub in (deps_dir / "win32", deps_dir / "win32" / "lib", deps_dir / "Pythonwin"):
        if sub.is_dir():
            _ensure_appended(str(sub))
    sys32_dir = deps_dir / "pywin32_system32"
    if sys32_dir.is_dir():
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(sys32_dir))
            except OSError:
                pass
        cur_path = os.environ.get("PATH", "")
        if str(sys32_dir) not in cur_path:
            os.environ["PATH"] = f"{sys32_dir}{os.pathsep}{cur_path}"


def detect_torch_device() -> str:
    """Return best available PyTorch compute device: 'cuda', 'mps', or 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def find_python_executable(flowpatch_home: str | Path | None = None) -> str:
    """Find the preferred Python executable across Windows and macOS."""
    if sys.platform == "win32":
        venv_py = PATCHHUB_ROOT / ".venv" / "Scripts" / "python.exe"
        fp_dir = Path(flowpatch_home) if flowpatch_home else _read_flowpatch_home_from_config()
        fp_py = fp_dir / "runtime" / "python.exe"
        candidates = [venv_py, fp_py]
    else:
        fp_dir = Path(flowpatch_home) if flowpatch_home else _read_flowpatch_home_from_config()
        candidates = [
            PATCHHUB_ROOT / ".venv" / "bin" / "python3",
            PATCHHUB_ROOT / ".venv" / "bin" / "python",
            fp_dir / "runtime" / "bin" / "python3",
            fp_dir / "runtime" / "python",
        ]

    for cand in candidates:
        if cand.is_file():
            return str(cand)
    if sys.executable:
        return sys.executable
    return shutil.which("python3") or shutil.which("python") or "python3"


def find_ffmpeg_binary() -> str | None:
    """Locate FFmpeg binary via FFMPEG_BIN, imageio_ffmpeg, PATH, or Homebrew."""
    env_ff = os.environ.get("FFMPEG_BIN")
    if env_ff and Path(env_ff).is_file():
        return env_ff
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    which_ff = shutil.which("ffmpeg")
    if which_ff:
        return which_ff
    if sys.platform == "darwin":
        for cand in (Path("/opt/homebrew/bin/ffmpeg"), Path("/usr/local/bin/ffmpeg")):
            if cand.is_file():
                return str(cand)
    return None


def find_node_binary() -> str | None:
    """Locate Node.js binary across Windows and macOS."""
    for env_key in ("PATCHHUB_NODE_BIN", "NODE_BIN"):
        env_node = os.environ.get(env_key)
        if env_node and Path(env_node).is_file():
            return env_node
    which_node = shutil.which("node")
    if which_node:
        return which_node
    if sys.platform == "win32":
        candidates = [
            Path(os.environ.get("ProgramFiles", "")) / "nodejs" / "node.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "nodejs" / "node.exe",
        ]
    elif sys.platform == "darwin":
        candidates = [
            Path("/opt/homebrew/bin/node"),
            Path("/usr/local/bin/node"),
        ]
    else:
        candidates = [Path("/usr/bin/node"), Path("/usr/local/bin/node")]
    for cand in candidates:
        if str(cand) and cand.is_file():
            return str(cand)
    return None


def resolve_ffmpeg_bin() -> str | None:
    global FFMPEG_BIN
    if FFMPEG_BIN and Path(FFMPEG_BIN).is_file():
        return FFMPEG_BIN
    exe = find_ffmpeg_binary()
    if exe:
        FFMPEG_BIN = exe
        os.environ["FFMPEG_BIN"] = exe
        os.environ.setdefault("IMAGEIO_FFMPEG_EXE", exe)
    return FFMPEG_BIN


def bootstrap(flowpatch_home: str | Path | None = None) -> dict[str, object]:
    """Idempotently configure `sys.path` and `FFMPEG_BIN` for PatchHub."""
    global _BOOTSTRAPPED

    if sys.platform == "darwin":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    root_str = str(PATCHHUB_ROOT)
    _ensure_at_index_zero(root_str)

    deps_dir = _read_deps_dir_from_config()
    if deps_dir is not None and deps_dir.is_dir():
        _ensure_appended(str(deps_dir))
        _wire_pywin32_paths(deps_dir)

    fp_home = (
        Path(flowpatch_home).expanduser()
        if flowpatch_home
        else _read_flowpatch_home_from_config()
    )
    if fp_home.is_dir():
        _ensure_appended(str(fp_home))

    ffmpeg_exe = resolve_ffmpeg_bin()
    _BOOTSTRAPPED = True
    return {
        "bootstrapped": _BOOTSTRAPPED,
        "os": detect_os(),
        "patchhub_root": root_str,
        "deps_dir": str(deps_dir) if deps_dir is not None else "",
        "single_runtime": deps_dir is None,
        "flowpatch_home": str(fp_home),
        "ffmpeg_bin": ffmpeg_exe,
        "node_bin": find_node_binary(),
    }


bootstrap()
