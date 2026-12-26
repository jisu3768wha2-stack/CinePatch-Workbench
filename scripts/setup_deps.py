"""Cross-platform dependency setup for PatchHub v2.0 (Windows x64 & macOS Apple Silicon).

- On Windows (`win32`): defaults to unified single-runtime mode, installing
  pure MIT/Apache PatchHub packages directly into `engine/runtime/Lib/site-packages`
  (no separate `.deps` overlay needed). Legacy `--mode overlay` with Resident ABI
  Pruning Guard remains available for backward compatibility.
- On macOS (`darwin`) / Linux: creates `PatchHub/.venv` (unless `--venv-dir` is
  passed) and installs PatchHub + media/AI runtime packages via `python3 -m pip`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

PATCHHUB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SINGLE_RUNTIME_SITE_PACKAGES = (
    PATCHHUB_ROOT / "engine" / "runtime" / "Lib" / "site-packages"
)
DEFAULT_DEPS_DIR = PATCHHUB_ROOT / ".deps"
DEFAULT_VENV_DIR = PATCHHUB_ROOT / ".venv"

TOP_LEVEL_PACKAGES = [
    "fastapi>=0.168.0",
    "starlette>=1.3.1",
    "uvicorn[standard]>=0.34.0",
    "pydantic>=2.12.0",
    "pydantic-settings>=2.10.0",
    "python-multipart>=0.0.27",
    "mcp>=2.4.0,<3",
    "sse-starlette>=2.2",
    "httpx>=0.28",
    "httpx-sse>=0.4",
    "pytest>=8.3",
    "cryptography>=49.0.0",
    "argon2-cffi>=23.1.0",
    "lxml>=6.1.0",
    "pyjwt>=2.15.0",
    "pyyaml>=6.0.5",
    "websockets>=14.0",
    "python-dotenv>=1.0",
    "pywin32>=308; sys_platform == 'win32'",
]

MACOS_MEDIA_PACKAGES = [
    "numpy>=2.0",
    "opencv-python-headless>=4.15.0",
    "scipy>=1.14",
    "pillow>=12.3.0",
    "av>=17.1.0",
    "imageio-ffmpeg>=0.8.2",
    "torch>=2.10.0",
    "torchvision>=0.20",
    "transformers>=5.9.0",
    "accelerate>=1.2",
    "safetensors>=0.4.5",
    "huggingface_hub>=1.0",
    "jinja2>=3.1.6",
    "pyyaml>=6.0.5",
]

# Resident ABI & media packages owned by FlowPatch V9.1 runtime that MUST NOT
# exist inside .deps on Windows.
RESIDENT_PRUNE_NAMES = {
    "numpy",
    "numpy.libs",
    "torch",
    "torchgen",
    "functorch",
    "torchvision",
    "opencv-python",
    "opencv_python",
    "opencv-python-headless",
    "opencv_python_headless",
    "cv2",
    "scipy",
    "scipy.libs",
    "av",
    "av.libs",
    "pillow",
    "pil",
    "pyside6",
    "pyside6_essentials",
    "pyside6-essentials",
    "shiboken6",
}


def discover_pip_python() -> Path:
    """Locate a Python interpreter that has `pip` installed."""
    env_py = os.environ.get("PATCHHUB_PIP_PYTHON")
    if env_py and Path(env_py).is_file():
        return Path(env_py)

    if sys.platform == "win32":
        local_app = Path(
            os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")
        )
        candidates = [
            local_app / "Programs" / "Python" / "Python313" / "python.exe",
            local_app / "Programs" / "Python" / "Python314" / "python.exe",
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        for exe_name in ("python", "python3"):
            found = shutil.which(exe_name)
            if found:
                return Path(found)
    else:
        for exe_name in ("python3", "python"):
            found = shutil.which(exe_name)
            if found:
                return Path(found)
    return Path(sys.executable)


def _should_prune(entry_name: str) -> bool:
    lower = entry_name.lower()
    if lower in RESIDENT_PRUNE_NAMES:
        return True
    for prefix in RESIDENT_PRUNE_NAMES:
        norm = prefix.replace("-", "_")
        if (
            lower.startswith(f"{prefix}-")
            or lower.startswith(f"{norm}-")
            or lower.startswith(f"{prefix}.")
            or lower.startswith(f"{norm}.")
        ):
            if lower.endswith((".dist-info", ".data", ".libs")):
                return True
    return False


def prune_resident_abi(deps_dir: Path) -> list[str]:
    removed: list[str] = []
    if not deps_dir.exists():
        return removed
    for entry in sorted(deps_dir.iterdir(), key=lambda p: p.name.lower()):
        if _should_prune(entry.name):
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
            removed.append(entry.name)
    return removed


def install_windows_deps(
    pip_python: Path,
    deps_dir: Path = DEFAULT_DEPS_DIR,
    upgrade: bool = False,
) -> dict[str, object]:
    if not pip_python.is_file():
        raise FileNotFoundError(f"Installer Python not found: {pip_python}")

    deps_dir.mkdir(parents=True, exist_ok=True)
    # Strip environment markers when passing explicitly to --platform win_amd64
    pkgs = [p.split(";")[0].strip() for p in TOP_LEVEL_PACKAGES]
    cmd = [
        str(pip_python),
        "-m",
        "pip",
        "install",
        "--target",
        str(deps_dir),
        "--python-version",
        "3.13",
        "--platform",
        "win_amd64",
        "--only-binary=:all:",
    ]
    if upgrade:
        cmd.append("--upgrade")
    cmd.extend(pkgs)

    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pip install failed with exit code {proc.returncode}")

    pruned = prune_resident_abi(deps_dir)
    return {
        "mode": "windows_overlay",
        "deps_dir": str(deps_dir),
        "packages": pkgs,
        "pruned": pruned,
    }


def install_posix_venv(
    base_python: Path,
    venv_dir: Path = DEFAULT_VENV_DIR,
    upgrade: bool = False,
    with_media: bool = True,
) -> dict[str, object]:
    if not base_python.is_file():
        raise FileNotFoundError(f"Base Python not found: {base_python}")

    if not venv_dir.exists():
        subprocess.run([str(base_python), "-m", "venv", str(venv_dir)], check=True)

    venv_py = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    pkgs = [
        p.split(";")[0].strip()
        for p in TOP_LEVEL_PACKAGES
        if "sys_platform == 'win32'" not in p or sys.platform == "win32"
    ]
    if with_media:
        pkgs.extend(MACOS_MEDIA_PACKAGES)

    cmd = [str(venv_py), "-m", "pip", "install"]
    if upgrade:
        cmd.append("--upgrade")
    cmd.extend(pkgs)

    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pip install in venv failed with exit code {proc.returncode}")

    return {
        "mode": "posix_venv",
        "venv_dir": str(venv_dir),
        "python": str(venv_py),
        "packages": pkgs,
    }


def install_single_runtime(
    pip_python: Path,
    site_packages_dir: Path = DEFAULT_SINGLE_RUNTIME_SITE_PACKAGES,
    upgrade: bool = False,
) -> dict[str, object]:
    """Install PatchHub packages directly into the unified Windows embeddable runtime."""
    if not pip_python.is_file():
        raise FileNotFoundError(f"Installer Python not found: {pip_python}")

    site_packages_dir.mkdir(parents=True, exist_ok=True)
    pkgs = [p.split(";")[0].strip() for p in TOP_LEVEL_PACKAGES]
    cmd = [
        str(pip_python),
        "-m",
        "pip",
        "install",
        "--target",
        str(site_packages_dir),
        "--python-version",
        "3.13",
        "--platform",
        "win_amd64",
        "--only-binary=:all:",
    ]
    if upgrade:
        cmd.append("--upgrade")
    cmd.extend(pkgs)

    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pip install into single runtime failed with exit code {proc.returncode}")

    return {
        "mode": "windows_single_runtime",
        "site_packages_dir": str(site_packages_dir),
        "packages": pkgs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install PatchHub v2.0 dependencies (Windows single runtime, legacy .deps overlay, or macOS/Linux .venv)."
    )
    parser.add_argument("--pip-python", type=Path, default=None)
    parser.add_argument("--site-packages-dir", type=Path, default=DEFAULT_SINGLE_RUNTIME_SITE_PACKAGES)
    parser.add_argument("--deps-dir", type=Path, default=DEFAULT_DEPS_DIR)
    parser.add_argument("--venv-dir", type=Path, default=DEFAULT_VENV_DIR)
    parser.add_argument(
        "--mode",
        choices=["auto", "single", "overlay", "venv"],
        default="auto",
        help="Install mode: auto (single on win32 when engine/runtime exists, venv on macOS/Linux), single, overlay, or venv.",
    )
    parser.add_argument("--upgrade", action="store_true")
    parser.add_argument("--no-media", action="store_true", help="Skip media/torch packages in venv mode.")
    parser.add_argument(
        "--prune-only",
        action="store_true",
        help="Only run the Resident ABI Pruning Guard on an existing .deps directory.",
    )
    args = parser.parse_args(argv)

    if args.prune_only:
        pruned = prune_resident_abi(args.deps_dir)
        print(f"Pruned {len(pruned)} entries from {args.deps_dir}: {pruned}")
        return 0

    pip_py = args.pip_python or discover_pip_python()
    mode = args.mode
    if mode == "auto":
        if sys.platform == "win32":
            mode = "single" if args.site_packages_dir.is_dir() else "overlay"
        else:
            mode = "venv"

    if mode == "single":
        result = install_single_runtime(
            pip_python=pip_py,
            site_packages_dir=args.site_packages_dir,
            upgrade=args.upgrade,
        )
        print(f"Installed single-runtime deps to {result['site_packages_dir']}")
        return 0

    if mode == "overlay":
        result = install_windows_deps(
            pip_python=pip_py,
            deps_dir=args.deps_dir,
            upgrade=args.upgrade,
        )
        print(f"Installed overlay deps to {result['deps_dir']}")
        print(f"Resident ABI Pruning Guard removed: {result['pruned']}")
        return 0

    result = install_posix_venv(
        base_python=pip_py,
        venv_dir=args.venv_dir,
        upgrade=args.upgrade,
        with_media=not args.no_media,
    )
    print(f"Installed venv deps to {result['venv_dir']} ({result['python']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
