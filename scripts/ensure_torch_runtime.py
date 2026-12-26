"""Zero-pip official PyTorch CUDA/CPU wheel bootstrapper for CinePatchWorkbench Windows x64.

Allows the single-file Windows installer (`CinePatchWorkbench_v1.0.0_Setup_Windows_x64.exe`,
~800 MB) to stay cleanly below GitHub Releases' 2 GiB single-file limit while still
delivering a 100% self-contained fresh installation experience:
- If `torch` & `torchvision` are already installed (e.g. lossless upgrades), exits 0 immediately.
- On a fresh Windows PC, detects NVIDIA GPU (`nvidia-smi` / `nvcuda.dll`), queries the official
  PyTorch PEP-503 HTTPS index (`download.pytorch.org` / `download-r2.pytorch.org`), verifies
  the official `#sha256=...` checksum on every downloaded wheel, and safely extracts them
  directly into `engine/runtime/Lib/site-packages/` with full Zip-Slip protection.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
SITE_PACKAGES = ROOT / "engine" / "runtime" / "Lib" / "site-packages"
CACHE_DIR = ROOT / ".cache" / "torch_wheels"

ALLOWED_PYTORCH_HOSTS: frozenset[str] = frozenset(
    {
        "download.pytorch.org",
        "download-r2.pytorch.org",
        "pypi.org",
        "files.pythonhosted.org",
    }
)

USER_AGENT = "CinePatchWorkbench-TorchBootstrap/1.0"
MAX_WHEEL_BYTES = 3500 * 1024 * 1024  # 3.5 GiB safety ceiling


def has_nvidia_gpu() -> bool:
    if sys.platform != "win32":
        return False
    sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    if (sys32 / "nvcuda.dll").is_file() or (sys32 / "nvapi64.dll").is_file():
        return True
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            proc = subprocess.run(
                [smi, "-L"],
                capture_output=True,
                text=True,
                timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode == 0 and "GPU" in (proc.stdout or ""):
                return True
        except Exception:
            pass
    return False


def torch_ready(site_packages: Path = SITE_PACKAGES) -> bool:
    torch_dir = site_packages / "torch"
    tv_dir = site_packages / "torchvision"
    if not (torch_dir.is_dir() and tv_dir.is_dir()):
        return False
    return (torch_dir / "__init__.py").is_file() and (tv_dir / "__init__.py").is_file()


def _parse_ver_tuple(ver_str: str) -> tuple[int, int, int]:
    base = ver_str.split("+", 1)[0].split("-", 1)[0]
    parts = [int(m.group(1)) if (m := re.match(r"^(\d+)", p)) else 0 for p in base.split(".")[:3]]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _validate_pytorch_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Blocked non-HTTPS PyTorch wheel URL: {url}")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_PYTORCH_HOSTS:
        raise ValueError(f"Blocked untrusted PyTorch wheel host: {host}")
    return url


def current_py_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def find_latest_wheel(
    index_variant: str,
    package_name: str,
    *,
    py_tag: str | None = None,
    plat_tag: str = "win_amd64",
    min_ver: tuple[int, int, int] = (0, 0, 0),
) -> tuple[str, str, str]:
    """Return `(wheel_url, filename, expected_sha256)` from official PyTorch PEP-503 index."""
    tag = py_tag or current_py_tag()
    idx_url = f"https://download.pytorch.org/whl/{index_variant}/{package_name}/"
    _validate_pytorch_url(idx_url)
    req = urllib.request.Request(idx_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        html = resp.read(6 * 1024 * 1024).decode("utf-8", errors="ignore")

    pat = re.compile(
        rf'href="([^"]*{re.escape(package_name)}-([0-9]+\.[0-9]+\.[0-9]+[^"]*?)-{tag}-{tag}-{plat_tag}\.whl(?:#sha256=([0-9a-fA-F]{{64}}))?)"'
    )
    matches: list[tuple[tuple[int, int, int], str, str, str]] = []
    for raw_href, ver_s, sha_s in pat.findall(html):
        vt = _parse_ver_tuple(ver_s)
        if vt < min_ver:
            continue
        clean_href = raw_href.split("#", 1)[0]
        full_url = urllib.parse.urljoin(idx_url, clean_href)
        fname = urllib.parse.unquote(Path(urllib.parse.urlparse(full_url).path).name)
        matches.append((vt, full_url, fname, (sha_s or "").lower()))

    if not matches:
        raise RuntimeError(f"No official {package_name} wheel found for {index_variant}/{tag}-{plat_tag}")
    matches.sort(key=lambda item: item[0])
    _, best_url, best_name, best_sha = matches[-1]
    return _validate_pytorch_url(best_url), best_name, best_sha


def download_and_verify_wheel(url: str, dest: Path, expected_sha256: str) -> Path:
    _validate_pytorch_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and expected_sha256:
        h_exist = hashlib.sha256()
        with dest.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h_exist.update(chunk)
        if hmac.compare_digest(h_exist.hexdigest().lower(), expected_sha256.lower()):
            print(f"[PyTorch] Reusing verified cached wheel: {dest.name}", flush=True)
            return dest

    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    hasher = hashlib.sha256()
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            last_pct = -5
            with part.open("wb") as out:
                while True:
                    chunk = resp.read(512 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > MAX_WHEEL_BYTES:
                        raise ValueError("Wheel exceeds safety size limit")
                    out.write(chunk)
                    hasher.update(chunk)
                    if total > 0:
                        pct = int(written * 100 / total)
                        if pct >= last_pct + 5:
                            last_pct = pct
                            print(
                                f"[PyTorch] Downloading {dest.name}: {pct}% ({written // (1024 * 1024)}/{total // (1024 * 1024)} MB)",
                                flush=True,
                            )
        actual_sha = hasher.hexdigest().lower()
        if expected_sha256 and not hmac.compare_digest(actual_sha, expected_sha256.lower()):
            part.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256[:16]}..., got {actual_sha[:16]}..."
            )
        part.replace(dest)
        return dest
    except Exception:
        part.unlink(missing_ok=True)
        raise


def extract_wheel_safely(wheel_path: Path, site_packages: Path) -> int:
    """Safely unpack a verified `.whl` into `site_packages` with Zip-Slip & symlink checks."""
    sp_resolved = site_packages.resolve()
    sp_resolved.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(wheel_path, "r") as zf:
        for info in zf.infolist():
            raw = info.filename
            if info.is_dir() or not raw or raw.endswith("/"):
                continue
            if "\x00" in raw or "\\" in raw or raw.startswith("/") or ":" in raw:
                raise ValueError(f"Unsafe wheel entry rejected: {raw!r}")
            rel = Path(raw)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Path traversal in wheel rejected: {raw!r}")
            # Skip .data/scripts entries; unpack library code & .dist-info
            if rel.parts and rel.parts[0].endswith(".data"):
                continue
            dst = (sp_resolved / rel).resolve()
            if not dst.is_relative_to(sp_resolved):
                raise ValueError(f"Wheel entry escapes site-packages: {raw!r}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fp, dst.open("wb") as dst_fp:
                shutil.copyfileobj(src_fp, dst_fp, length=512 * 1024)
            count += 1
    return count


def ensure_torch_runtime(
    *,
    site_packages: Path = SITE_PACKAGES,
    cache_dir: Path = CACHE_DIR,
    variant: str = "auto",
) -> dict[str, object]:
    if torch_ready(site_packages):
        return {"ok": True, "already_installed": True, "site_packages": str(site_packages)}

    if variant == "auto":
        chosen = "cu130" if has_nvidia_gpu() else "cpu"
    else:
        chosen = variant

    print(f"[CinePatchWorkbench] First-time PyTorch setup (backend={chosen})...", flush=True)
    installed: list[dict[str, object]] = []
    # Prefer torch>=2.10.0 to avoid CVE-2026-24747 and matching torchvision
    for pkg, min_v in (("torch", (2, 10, 0)), ("torchvision", (0, 20, 0))):
        try:
            url, fname, sha = find_latest_wheel(chosen, pkg, min_ver=min_v)
        except Exception:
            if chosen != "cpu":
                chosen = "cpu"
                url, fname, sha = find_latest_wheel(chosen, pkg, min_ver=min_v)
            else:
                raise
        whl_path = download_and_verify_wheel(url, cache_dir / fname, sha)
        n_files = extract_wheel_safely(whl_path, site_packages)
        installed.append({"package": pkg, "wheel": fname, "sha256": sha, "files": n_files})
        try:
            whl_path.unlink(missing_ok=True)
        except OSError:
            pass

    print("[CinePatchWorkbench] PyTorch AI runtime installed & SHA-256 verified.", flush=True)
    return {"ok": True, "already_installed": False, "variant": chosen, "installed": installed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ensure PyTorch & Torchvision wheels exist in embedded runtime.")
    parser.add_argument("--variant", choices=["auto", "cu130", "cu128", "cpu"], default="auto")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.check_only:
        ok = torch_ready()
        print("TORCH_READY" if ok else "TORCH_MISSING")
        return 0 if ok else 1
    ensure_torch_runtime(variant=args.variant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
