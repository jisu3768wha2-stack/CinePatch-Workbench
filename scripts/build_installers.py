"""Master dual-OS native installer builder for CinePatchWorkbench (影视补丁工作台 v1.0.0).

Performs mandatory license/SBOM compliance & secret/privacy pre-flight checks, compiles
MIT-licensed first-party Windows x64 executables (`CinePatchWorkbench.exe`,
`Uninstall_CinePatchWorkbench.exe`, `CinePatchWorkbenchSetupStub.exe`), generates a genuine
Apple `.icns` icon (`CinePatchWorkbench.icns`), and produces 3 clean single-file GitHub
Release deliverables + `SHA256SUMS.txt` in `dist/`:

  1. `dist/CinePatchWorkbench_v1.0.0_Setup_Windows_x64.exe`
     (Single-file <1 GiB Native x64 WinForms Setup & Lossless Upgrade Wizard + zero-copy
      SliceStream ZIP64 payload + 32-byte `PHUB2100` footer + auto PyTorch runtime bootstrapper,
      self-verified via `/VERIFY`)
  2. `dist/CinePatchWorkbench_v1.0.0_macOS_AppleSilicon.zip`
     (Complete `CinePatchWorkbench.app` bundle + `Install_CinePatchWorkbench.command` +
      `Uninstall_CinePatchWorkbench.command` + licenses & user guide, zero Windows binaries)
  3. `dist/CinePatchWorkbench_v1.0.0_Update.zip`
     (Lightweight <10 MB in-place update package for remote one-click upgrades)
  4. `dist/SHA256SUMS.txt`
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
from typing import Any
import zipfile

from PIL import Image

PATCHHUB_ROOT = Path(__file__).resolve().parent.parent
if str(PATCHHUB_ROOT) not in sys.path:
    sys.path.insert(0, str(PATCHHUB_ROOT))

from scripts import pack_release  # noqa: E402

CSC_CANDIDATES = (
    Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
    Path(r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"),
)

FOOTER_MAGIC_HEAD = b"PHUB2100"
FOOTER_MAGIC_TAIL = b"ENDPH210"
FOOTER_STRUCT = struct.Struct("<8sqq8s")

CORE_MANIFEST_RELPATHS = (
    "VERSION",
    "LICENSE",
    "THIRD_PARTY_LICENSES.txt",
    "pyproject.toml",
    "config/settings.example.json",
    "patch_hub/__init__.py",
    "patch_hub/cli.py",
    "patch_hub/desktop.py",
    "patch_hub/pipeline.py",
    "patch_hub/security.py",
    "patch_hub/server.py",
    "patch_hub/updater.py",
    "patch_hub/core/mv_compositor.py",
    "patch_hub/core/mv_prompt_spec.py",
    "patch_hub/core/patch_frame_guard.py",
    "patch_hub/integrations/huohu_client.py",
    "patch_hub/integrations/kdbx_pure.py",
    "engine/io_v4.py",
    "scripts/run_cli.py",
    "scripts/upgrade_app.py",
    "scripts/audit_compliance.py",
    "scripts/ensure_torch_runtime.py",
    "scripts/pack_release.py",
    "models/face_detection_yunet_2023mar.onnx",
)

UNIX_LF_SCRIPTS = (
    "启动工作台_macOS.command",
    "安装与启动_macOS.command",
    "scripts/patchhub.sh",
    "installer/macos/build_macos_app.sh",
    "installer/macos/Install_CinePatchWorkbench.command",
    "installer/macos/Uninstall_CinePatchWorkbench.command",
)


class _OffsetZeroStream:
    """Zero-copy file view starting at `base_offset` so Python `zipfile.ZipFile` writes
    0-based internal ZIP64 offsets matching C# `SliceStream(fs, zipOffset, zipLength)`.
    """

    def __init__(self, raw_fp: Any, base_offset: int, fixed_length: int | None = None) -> None:
        self._fp = raw_fp
        self._base = int(base_offset)
        self._len = fixed_length

    def write(self, data: bytes | memoryview) -> int:
        return self._fp.write(data)

    def read(self, size: int = -1) -> bytes:
        if self._len is not None:
            pos = self.tell()
            rem = max(0, self._len - pos)
            if rem == 0:
                return b""
            if size < 0 or size > rem:
                size = rem
        return self._fp.read(size)

    def tell(self) -> int:
        return self._fp.tell() - self._base

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            target = self._base + offset
            if target < self._base:
                raise OSError("Cannot seek before embedded archive start")
            self._fp.seek(target, os.SEEK_SET)
        elif whence == os.SEEK_CUR:
            target = self._fp.tell() + offset
            if target < self._base:
                raise OSError("Cannot seek before embedded archive start")
            self._fp.seek(target, os.SEEK_SET)
        elif whence == os.SEEK_END:
            if self._len is not None:
                target = self._base + self._len + offset
                if target < self._base:
                    raise OSError("Cannot seek before embedded archive start")
                self._fp.seek(target, os.SEEK_SET)
            else:
                self._fp.seek(offset, os.SEEK_END)
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        return self.tell()

    def flush(self) -> None:
        self._fp.flush()

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return self._len is None


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            buf = fp.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def normalize_unix_scripts_on_disk(root: Path = PATCHHUB_ROOT) -> None:
    for rel in UNIX_LF_SCRIPTS:
        p = root / rel
        if p.is_file():
            raw = p.read_bytes()
            lf = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            if lf != raw:
                p.write_bytes(lf)


def build_macos_icns(root: Path = PATCHHUB_ROOT) -> dict[str, Any]:
    """Render genuine Apple `.icns` (`ic07` 128..`ic10` 1024 PNG) from brand master or `browser/app.ico`."""
    brand_icns = root / "assets" / "brand" / "app_icon.icns"
    icns_path = root / "installer" / "macos" / "CinePatchWorkbench.icns"
    icns_path.parent.mkdir(parents=True, exist_ok=True)
    if brand_icns.is_file():
        icns_bytes = brand_icns.read_bytes()
        magic, recorded_len = struct.unpack(">4sI", icns_bytes[:8])
        if magic == b"icns" and recorded_len == len(icns_bytes):
            icns_path.write_bytes(icns_bytes)
            return {
                "icns_path": str(icns_path),
                "bytes": len(icns_bytes),
                "chunks": ["ic07(128x128)", "ic08(256x256)", "ic09(512x512)", "ic10(1024x1024)"],
                "sha256": hashlib.sha256(icns_bytes).hexdigest(),
            }

    ico_path = root / "browser" / "app.ico"
    if not ico_path.is_file():
        raise FileNotFoundError(f"Source icon missing: {ico_path}")

    with Image.open(ico_path) as im:
        sizes = list(im.info.get("sizes") or [])
        if sizes and hasattr(im, "ico"):
            best_wh = max(sizes, key=lambda wh: wh[0] * wh[1])
            base_rgba = im.ico.getimage(best_wh).convert("RGBA")
        else:
            base_rgba = im.convert("RGBA")

        buf256 = io.BytesIO()
        base_rgba.resize((256, 256), Image.Resampling.LANCZOS).save(buf256, format="PNG", optimize=True)
        png256 = buf256.getvalue()

        buf512 = io.BytesIO()
        base_rgba.resize((512, 512), Image.Resampling.LANCZOS).save(buf512, format="PNG", optimize=True)
        png512 = buf512.getvalue()

    chunk_ic08 = b"ic08" + struct.pack(">I", 8 + len(png256)) + png256
    chunk_ic09 = b"ic09" + struct.pack(">I", 8 + len(png512)) + png512
    total_len = 8 + len(chunk_ic08) + len(chunk_ic09)
    icns_bytes = b"icns" + struct.pack(">I", total_len) + chunk_ic08 + chunk_ic09

    icns_path.write_bytes(icns_bytes)

    # Self-verify big-endian ICNS structure
    magic, recorded_len = struct.unpack(">4sI", icns_bytes[:8])
    if magic != b"icns" or recorded_len != len(icns_bytes):
        raise RuntimeError("Generated CinePatchWorkbench.icns failed header verification")

    return {
        "icns_path": str(icns_path),
        "bytes": len(icns_bytes),
        "chunks": ["ic08(256x256)", "ic09(512x512)"],
        "sha256": hashlib.sha256(icns_bytes).hexdigest(),
    }


def compile_windows_executables(root: Path = PATCHHUB_ROOT) -> dict[str, Any]:
    """Compile MIT-licensed first-party x64 Windows binaries via Framework64 `csc.exe`."""
    bin_dir = root / "installer" / "windows" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    ico_path = root / "browser" / "app.ico"

    launcher_out = root / "CinePatchWorkbench.exe"
    uninstall_out = bin_dir / "Uninstall_CinePatchWorkbench.exe"
    setup_stub_out = bin_dir / "CinePatchWorkbenchSetupStub.exe"

    if os.name != "nt":
        for req in (launcher_out, uninstall_out, setup_stub_out):
            if not req.is_file():
                raise RuntimeError(f"Non-Windows host and precompiled binary missing: {req}")
        return {
            "compiled_on_windows": False,
            "launcher_exe": str(launcher_out),
            "uninstall_exe": str(uninstall_out),
            "setup_stub_exe": str(setup_stub_out),
        }

    csc = next((p for p in CSC_CANDIDATES if p.is_file()), None)
    if csc is None:
        raise FileNotFoundError("Microsoft .NET Framework v4.0.30319 csc.exe not found")

    targets = [
        (
            root / "installer" / "windows" / "PatchHubLauncher.cs",
            launcher_out,
            ["System.Windows.Forms.dll", "System.Drawing.dll"],
        ),
        (
            root / "installer" / "windows" / "PatchHubUninstall.cs",
            uninstall_out,
            ["System.Windows.Forms.dll", "System.Drawing.dll"],
        ),
        (
            root / "installer" / "windows" / "PatchHubSetup.cs",
            setup_stub_out,
            [
                "System.IO.Compression.dll",
                "System.IO.Compression.FileSystem.dll",
                "System.Windows.Forms.dll",
                "System.Drawing.dll",
            ],
        ),
    ]

    for cs_src, exe_out, refs in targets:
        if not cs_src.is_file():
            raise FileNotFoundError(f"Missing C# source file: {cs_src}")
        cmd = [
            str(csc),
            "/nologo",
            "/platform:x64",
            "/target:winexe",
            "/optimize+",
            f"/win32icon:{ico_path}",
            *[f"/r:{r}" for r in refs],
            f"/out:{exe_out}",
            str(cs_src),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if res.returncode != 0 or not exe_out.is_file():
            raise RuntimeError(
                f"Failed compiling {cs_src.name} (exit {res.returncode}):\n{res.stdout}\n{res.stderr}"
            )

    return {
        "compiled_on_windows": True,
        "csc": str(csc),
        "launcher_exe": str(launcher_out),
        "launcher_bytes": launcher_out.stat().st_size,
        "uninstall_exe": str(uninstall_out),
        "uninstall_bytes": uninstall_out.stat().st_size,
        "setup_stub_exe": str(setup_stub_out),
        "setup_stub_bytes": setup_stub_out.stat().st_size,
    }


def run_preflight_audits(root: Path = PATCHHUB_ROOT) -> dict[str, Any]:
    """Enforce license/copyright/SBOM audit (`audit_compliance.py`) and privacy/secret checks."""
    audit_script = root / "scripts" / "audit_compliance.py"
    if not audit_script.is_file():
        raise FileNotFoundError(
            f"Mandatory compliance auditor missing: {audit_script}. Refusing to build release installers."
        )

    from scripts import audit_compliance  # type: ignore[import-not-found]

    compliance_report = audit_compliance.run_compliance_audit(root=root, write_sbom=True)
    if not compliance_report.get("ok"):
        raise RuntimeError(
            "Compliance audit failed! Refusing to package installers:\n"
            + json.dumps(compliance_report, ensure_ascii=False, indent=2)
        )

    for required_rel in (
        "VERSION",
        "LICENSE",
        "THIRD_PARTY_LICENSES.txt",
        "SBOM_LICENSES.json",
        "licenses/Apache-2.0.txt",
        "licenses/MPL-2.0.txt",
        "licenses/GPL-3.0.txt",
    ):
        req_p = root / required_rel
        if not req_p.is_file() or req_p.stat().st_size < 5:
            raise RuntimeError(f"Required release compliance file missing or empty: {required_rel}")

    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    if not version or len(version.split(".")) < 2:
        raise RuntimeError(f"Invalid VERSION string: {version!r}")

    port_issues = pack_release.check_settings_portable(root)
    if port_issues:
        raise RuntimeError(f"Portability issues detected in config: {port_issues}")

    for tgt in ("windows", "macos"):
        entries, secret_hits = pack_release.collect_release_files(root, target=tgt)
        if secret_hits:
            raise RuntimeError(f"Secret scan hit on {tgt} payload: {secret_hits}")
        forbidden = [
            arc
            for _, arc in entries
            if any(
                tok in Path(arc).name.lower()
                for tok in (".kdbx", "cookies.sqlite", "key4.db", "logins.json", "ai-endpoint.json")
            )
        ]
        if forbidden:
            raise RuntimeError(f"Forbidden private files found in {tgt} payload: {forbidden}")

    return {
        "version": version,
        "compliance_ok": True,
        "privacy_ok": True,
    }


def generate_release_manifest_bytes(root: Path = PATCHHUB_ROOT, version: str = "1.0.0") -> bytes:
    """Build deterministic in-memory `RELEASE_MANIFEST.json` covering shared core files."""
    files_map: dict[str, str] = {}
    for rel in CORE_MANIFEST_RELPATHS:
        p = root / rel
        if p.is_file():
            files_map[rel] = sha256_file(p)
    payload = {
        "product": "CinePatchWorkbench",
        "version": version,
        "license": "MIT",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files_map,
        "checksums": dict(files_map),
    }
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _make_zip_info(
    arcname: str,
    *,
    mtime_ts: float | None = None,
    unix_mode: int = 0o644,
    compress_type: int = zipfile.ZIP_DEFLATED,
) -> zipfile.ZipInfo:
    dt = datetime.fromtimestamp(mtime_ts) if mtime_ts is not None else datetime.now()
    zi = zipfile.ZipInfo(arcname)
    zi.date_time = (max(1980, dt.year), dt.month, dt.day, dt.hour, dt.minute, dt.second)
    zi.compress_type = compress_type
    zi.create_system = 3  # Unix permissions preserved on macOS & harmless on Windows
    zi.external_attr = (stat.S_IFREG | unix_mode) << 16
    return zi


def _is_heavy_torch_runtime_path(rel_arc: str) -> bool:
    """Return True for PyTorch/Torchvision wheels (~1.86 GB CUDA DLLs) auto-bootstrapped on fresh Windows installs."""
    prefix = "engine/runtime/Lib/site-packages/"
    if not rel_arc.startswith(prefix):
        return False
    top = rel_arc[len(prefix) :].split("/", 1)[0].lower()
    return top in {"torch", "torchgen", "functorch", "torchvision"} or top.startswith(
        ("torch-", "torchvision-", "nvidia_")
    )


def build_windows_setup_exe(
    root: Path,
    version: str,
    manifest_bytes: bytes,
    out_exe: Path,
) -> dict[str, Any]:
    """Assemble single-file `<1 GiB` `CinePatchWorkbench_vX.Y.Z_Setup_Windows_x64.exe` and `/VERIFY`."""
    stub_path = root / "installer" / "windows" / "bin" / "CinePatchWorkbenchSetupStub.exe"
    uninst_path = root / "installer" / "windows" / "bin" / "Uninstall_CinePatchWorkbench.exe"
    launcher_path = root / "CinePatchWorkbench.exe"

    for p in (stub_path, uninst_path, launcher_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required compiled Windows binary missing: {p}")

    entries, secret_hits = pack_release.collect_release_files(root, target="windows")
    if secret_hits:
        raise RuntimeError(f"Secret scan failed on Windows entries: {secret_hits}")

    filtered_entries: list[tuple[Path, str]] = []
    seen_arcs: set[str] = set()
    for src, rel_arc in entries:
        if rel_arc in {"config/settings.json", "RELEASE_MANIFEST.json", "PatchHub.exe", "Uninstall_PatchHub.exe", "影视补丁工作台.exe"}:
            continue
        if rel_arc == "engine/models" or rel_arc.startswith("engine/models/"):
            continue
        if _is_heavy_torch_runtime_path(rel_arc):
            continue
        filtered_entries.append((src, rel_arc))
        seen_arcs.add(rel_arc)

    if "CinePatchWorkbench.exe" not in seen_arcs:
        filtered_entries.append((launcher_path, "CinePatchWorkbench.exe"))
        seen_arcs.add("CinePatchWorkbench.exe")
    if "Uninstall_CinePatchWorkbench.exe" not in seen_arcs:
        filtered_entries.append((uninst_path, "Uninstall_CinePatchWorkbench.exe"))
        seen_arcs.add("Uninstall_CinePatchWorkbench.exe")

    out_exe.parent.mkdir(parents=True, exist_ok=True)
    tmp_exe = out_exe.with_name(f".tmp_{out_exe.name}")
    if tmp_exe.exists():
        tmp_exe.unlink()

    stub_bytes = stub_path.read_bytes()
    zip_offset = len(stub_bytes)

    try:
        with open(tmp_exe, "w+b") as raw_fp:
            raw_fp.write(stub_bytes)
            slice_writer = _OffsetZeroStream(raw_fp, base_offset=zip_offset)

            with zipfile.ZipFile(
                slice_writer,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
                allowZip64=True,
            ) as zf:
                for src, rel_arc in filtered_entries:
                    arcname = f"CinePatchWorkbench/{rel_arc}"
                    if rel_arc.lower().endswith(pack_release.UNIX_EXEC_SUFFIXES):
                        raw = src.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                        zi = _make_zip_info(arcname, mtime_ts=src.stat().st_mtime, unix_mode=0o755)
                        zf.writestr(zi, raw)
                    else:
                        zf.write(src, arcname)

                zi_mf = _make_zip_info("CinePatchWorkbench/RELEASE_MANIFEST.json", unix_mode=0o644)
                zf.writestr(zi_mf, manifest_bytes)

            raw_fp.flush()
            zip_end = raw_fp.tell()
            zip_length = zip_end - zip_offset

            # 1. Python CRC-32 verification directly over the embedded 0-based slice
            slice_reader = _OffsetZeroStream(raw_fp, base_offset=zip_offset, fixed_length=zip_length)
            with zipfile.ZipFile(slice_reader, mode="r") as zf_check:
                bad_entry = zf_check.testzip()
                if bad_entry is not None:
                    raise RuntimeError(f"Embedded Windows ZIP64 CRC failure on {bad_entry}")
                embedded_count = len(zf_check.namelist())

            # 2. Append 32-byte PHUB2100 footer at exact end of executable
            raw_fp.seek(zip_end, os.SEEK_SET)
            footer_bytes = FOOTER_STRUCT.pack(FOOTER_MAGIC_HEAD, zip_offset, zip_length, FOOTER_MAGIC_TAIL)
            if len(footer_bytes) != 32:
                raise AssertionError("Footer struct size must be 32 bytes")
            raw_fp.write(footer_bytes)
            raw_fp.flush()

        # 3. Native C# x64 `/VERIFY` self-check via SliceStream + System.IO.Compression.ZipArchive
        verify_stdout = ""
        if os.name == "nt":
            proc = subprocess.run([str(tmp_exe), "/VERIFY"], capture_output=True, text=True, errors="replace", timeout=120)
            verify_stdout = (proc.stdout or "").strip()
            verify_file = Path(str(tmp_exe) + ".verify.txt")
            if not verify_stdout and verify_file.is_file():
                verify_stdout = verify_file.read_text(encoding="utf-8", errors="replace").strip()
                verify_file.unlink(missing_ok=True)
            if proc.returncode != 0 or not verify_stdout.startswith("VERIFY_OK"):
                raise RuntimeError(
                    f"Windows installer /VERIFY failed (rc={proc.returncode}): "
                    f"stdout={verify_stdout!r} stderr={(proc.stderr or '').strip()!r}"
                )

        os.replace(tmp_exe, out_exe)
    except Exception:
        if tmp_exe.exists():
            tmp_exe.unlink(missing_ok=True)
        raise

    size_bytes = out_exe.stat().st_size
    digest = sha256_file(out_exe)
    return {
        "installer_path": str(out_exe),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "zip_offset": zip_offset,
        "zip_length": zip_length,
        "entries": embedded_count,
        "verify_output": verify_stdout,
        "sha256": digest,
    }


def _render_macos_info_plist(version: str) -> bytes:
    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>CinePatchWorkbench</string>
  <key>CFBundleDisplayName</key>
  <string>影视补丁工作台 v{version}</string>
  <key>CFBundleIdentifier</key>
  <string>local.cinepatch.workbench</string>
  <key>CFBundleVersion</key>
  <string>{version}</string>
  <key>CFBundleShortVersionString</key>
  <string>{version}</string>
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
"""
    return plist.replace("\r\n", "\n").encode("utf-8")


def _render_macos_bundle_launcher() -> bytes:
    script = """#!/usr/bin/env bash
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

# First-time bootstrap when double-clicked from Finder without a TTY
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
"""
    return script.replace("\r\n", "\n").encode("utf-8")


def build_macos_installer_zip(
    root: Path,
    version: str,
    manifest_bytes: bytes,
    out_zip: Path,
) -> dict[str, Any]:
    """Assemble `CinePatchWorkbench_v1.0.0_macOS_AppleSilicon.zip` with complete `CinePatchWorkbench.app`."""
    icns_path = root / "installer" / "macos" / "CinePatchWorkbench.icns"
    install_cmd = root / "installer" / "macos" / "Install_CinePatchWorkbench.command"
    uninstall_cmd = root / "installer" / "macos" / "Uninstall_CinePatchWorkbench.command"
    license_path = root / "LICENSE"
    tpl_path = root / "THIRD_PARTY_LICENSES.txt"
    guide_path = root / "使用说明书_快速上手与云端指南.md"

    for req in (icns_path, install_cmd, uninstall_cmd, license_path, tpl_path, guide_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required macOS installer component missing: {req}")

    entries, secret_hits = pack_release.collect_release_files(root, target="macos")
    if secret_hits:
        raise RuntimeError(f"Secret scan failed on macOS entries: {secret_hits}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(f".tmp_{out_zip.name}")
    if tmp_zip.exists():
        tmp_zip.unlink()

    app_prefix = "CinePatchWorkbench.app/Contents/Resources/app"

    try:
        with zipfile.ZipFile(
            tmp_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=4,
            allowZip64=True,
        ) as zf:
            zf.writestr(
                _make_zip_info("CinePatchWorkbench.app/Contents/Info.plist", unix_mode=0o644),
                _render_macos_info_plist(version),
            )
            zf.writestr(
                _make_zip_info(
                    "CinePatchWorkbench.app/Contents/Resources/CinePatchWorkbench.icns",
                    mtime_ts=icns_path.stat().st_mtime,
                    unix_mode=0o644,
                ),
                icns_path.read_bytes(),
            )
            zf.writestr(
                _make_zip_info("CinePatchWorkbench.app/Contents/MacOS/CinePatchWorkbenchLauncher", unix_mode=0o755),
                _render_macos_bundle_launcher(),
            )

            for src, rel_arc in entries:
                if rel_arc in {"config/settings.json", "RELEASE_MANIFEST.json"}:
                    continue
                if rel_arc.lower().endswith((".exe", ".dll", ".pyd")):
                    raise RuntimeError(f"Windows binary leaked into macOS file list: {rel_arc}")

                arcname = f"{app_prefix}/{rel_arc}"
                is_exec = rel_arc.lower().endswith(pack_release.UNIX_EXEC_SUFFIXES)
                if is_exec:
                    raw = src.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                    zi = _make_zip_info(arcname, mtime_ts=src.stat().st_mtime, unix_mode=0o755)
                    zf.writestr(zi, raw)
                else:
                    zi = _make_zip_info(arcname, mtime_ts=src.stat().st_mtime, unix_mode=0o644)
                    with open(src, "rb") as src_fp, zf.open(zi, "w") as dst_fp:
                        while True:
                            chunk = src_fp.read(1024 * 1024)
                            if not chunk:
                                break
                            dst_fp.write(chunk)

            zf.writestr(
                _make_zip_info(f"{app_prefix}/RELEASE_MANIFEST.json", unix_mode=0o644),
                manifest_bytes,
            )

            for cmd_src, top_name in (
                (install_cmd, "Install_CinePatchWorkbench.command"),
                (uninstall_cmd, "Uninstall_CinePatchWorkbench.command"),
            ):
                cmd_lf = cmd_src.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                zf.writestr(
                    _make_zip_info(top_name, mtime_ts=cmd_src.stat().st_mtime, unix_mode=0o755),
                    cmd_lf,
                )

            for doc_src, top_name in (
                (license_path, "LICENSE"),
                (tpl_path, "THIRD_PARTY_LICENSES.txt"),
                (guide_path, "使用说明书_快速上手与云端指南.md"),
            ):
                zf.writestr(
                    _make_zip_info(top_name, mtime_ts=doc_src.stat().st_mtime, unix_mode=0o644),
                    doc_src.read_bytes(),
                )

        with zipfile.ZipFile(tmp_zip, mode="r") as zf_check:
            bad = zf_check.testzip()
            if bad is not None:
                raise RuntimeError(f"macOS installer zip CRC verification failed at: {bad}")

            names = set(zf_check.namelist())
            win_leaks = [n for n in names if n.lower().endswith((".exe", ".dll", ".pyd"))]
            if win_leaks:
                raise RuntimeError(f"Windows binaries found inside macOS installer zip: {win_leaks}")

            required_entries = (
                "CinePatchWorkbench.app/Contents/Info.plist",
                "CinePatchWorkbench.app/Contents/Resources/CinePatchWorkbench.icns",
                "CinePatchWorkbench.app/Contents/MacOS/CinePatchWorkbenchLauncher",
                f"{app_prefix}/VERSION",
                f"{app_prefix}/LICENSE",
                f"{app_prefix}/THIRD_PARTY_LICENSES.txt",
                f"{app_prefix}/SBOM_LICENSES.json",
                f"{app_prefix}/RELEASE_MANIFEST.json",
                f"{app_prefix}/browser/ext/flow-ext.xpi",
                f"{app_prefix}/browser/macos-kit/mozilla.cfg",
                "Install_CinePatchWorkbench.command",
                "Uninstall_CinePatchWorkbench.command",
                "LICENSE",
                "THIRD_PARTY_LICENSES.txt",
                "使用说明书_快速上手与云端指南.md",
            )
            missing = [r for r in required_entries if r not in names]
            if missing:
                raise RuntimeError(f"macOS installer zip missing required entries: {missing}")

            for exec_entry in (
                "CinePatchWorkbench.app/Contents/MacOS/CinePatchWorkbenchLauncher",
                "Install_CinePatchWorkbench.command",
                "Uninstall_CinePatchWorkbench.command",
            ):
                zi_exec = zf_check.getinfo(exec_entry)
                mode_bits = (zi_exec.external_attr >> 16) & 0o777
                if (mode_bits & 0o111) != 0o111 or zi_exec.create_system != 3:
                    raise RuntimeError(f"Executable permission missing on {exec_entry}: oct={oct(mode_bits)}")
                if b"\r" in zf_check.read(exec_entry):
                    raise RuntimeError(f"CR byte detected in macOS shell script: {exec_entry}")

            entry_count = len(names)

        os.replace(tmp_zip, out_zip)
    except Exception:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
        raise

    size_bytes = out_zip.stat().st_size
    digest = sha256_file(out_zip)
    return {
        "installer_path": str(out_zip),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "entries": entry_count,
        "crc_ok": True,
        "zero_windows_binaries": True,
        "sha256": digest,
    }


def build_windows_portable_zip(
    root: Path,
    version: str,
    manifest_bytes: bytes,
    out_zip: Path,
) -> dict[str, Any]:
    """Assemble standalone Windows x64 portable ZIP (`CinePatchWorkbench_vX.Y.Z_Windows_x64_Portable.zip`)."""
    launcher_path = root / "CinePatchWorkbench.exe"
    uninst_path = root / "installer" / "windows" / "bin" / "Uninstall_CinePatchWorkbench.exe"
    if not launcher_path.is_file():
        raise FileNotFoundError(f"Compiled launcher missing: {launcher_path}")

    entries, secret_hits = pack_release.collect_release_files(root, target="windows")
    if secret_hits:
        raise RuntimeError(f"Secret scan failed on Windows portable entries: {secret_hits}")

    filtered_entries: list[tuple[Path, str]] = []
    seen_arcs: set[str] = set()
    for src, rel_arc in entries:
        if rel_arc in {"config/settings.json", "RELEASE_MANIFEST.json", "PatchHub.exe", "Uninstall_PatchHub.exe", "影视补丁工作台.exe"}:
            continue
        if rel_arc == "engine/models" or rel_arc.startswith("engine/models/"):
            continue
        filtered_entries.append((src, rel_arc))
        seen_arcs.add(rel_arc)

    if "CinePatchWorkbench.exe" not in seen_arcs:
        filtered_entries.append((launcher_path, "CinePatchWorkbench.exe"))
        seen_arcs.add("CinePatchWorkbench.exe")
    if uninst_path.is_file() and "Uninstall_CinePatchWorkbench.exe" not in seen_arcs:
        filtered_entries.append((uninst_path, "Uninstall_CinePatchWorkbench.exe"))
        seen_arcs.add("Uninstall_CinePatchWorkbench.exe")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(f".tmp_{out_zip.name}")
    if tmp_zip.exists():
        tmp_zip.unlink()

    top_dir = f"CinePatchWorkbench_v{version}"
    try:
        with zipfile.ZipFile(
            tmp_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=1,
            allowZip64=True,
        ) as zf:
            for src, rel_arc in filtered_entries:
                arcname = f"{top_dir}/{rel_arc}"
                if rel_arc.lower().endswith(pack_release.UNIX_EXEC_SUFFIXES):
                    raw = src.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                    zi = _make_zip_info(arcname, mtime_ts=src.stat().st_mtime, unix_mode=0o755)
                    zf.writestr(zi, raw)
                else:
                    zf.write(src, arcname)
            zf.writestr(_make_zip_info(f"{top_dir}/RELEASE_MANIFEST.json", unix_mode=0o644), manifest_bytes)

        with zipfile.ZipFile(tmp_zip, mode="r") as zf_check:
            bad = zf_check.testzip()
            if bad is not None:
                raise RuntimeError(f"Windows portable zip CRC failure on {bad}")
            entry_count = len(zf_check.namelist())
        os.replace(tmp_zip, out_zip)
    except Exception:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
        raise

    size_bytes = out_zip.stat().st_size
    digest = sha256_file(out_zip)
    return {
        "installer_path": str(out_zip),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "entries": entry_count,
        "crc_ok": True,
        "sha256": digest,
    }


def build_lightweight_update_zip(
    root: Path,
    version: str,
    manifest_bytes: bytes,
    out_zip: Path,
) -> dict[str, Any]:
    """Assemble lightweight in-place code/UI/XPI update archive (<50 MB, GitHub Releases friendly).

    Excludes heavy static runtimes (`engine/runtime/`, `browser/firefox/`, `models/`) so existing
    Windows & macOS installations can download, verify SHA-256 + `RELEASE_MANIFEST.json`, and
    apply remote upgrades in seconds while keeping user data & runtimes intact.
    """
    entries, secret_hits = pack_release.collect_release_files(root, target="windows")
    if secret_hits:
        raise RuntimeError(f"Secret scan failed on lightweight update entries: {secret_hits}")

    heavy_prefixes = (
        "engine/runtime/",
        "engine/support/",
        "engine/models/",
        "browser/firefox/",
        "models/",
    )
    filtered: list[tuple[Path, str]] = []
    seen_arcs: set[str] = set()
    for src, rel_arc in entries:
        if rel_arc in {"config/settings.json", "RELEASE_MANIFEST.json"}:
            continue
        if any(rel_arc.startswith(pref) for pref in heavy_prefixes):
            continue
        filtered.append((src, rel_arc))
        seen_arcs.add(rel_arc)

    launcher_path = root / "CinePatchWorkbench.exe"
    uninst_path = root / "installer" / "windows" / "bin" / "Uninstall_CinePatchWorkbench.exe"
    if launcher_path.is_file() and "CinePatchWorkbench.exe" not in seen_arcs:
        filtered.append((launcher_path, "CinePatchWorkbench.exe"))
    if uninst_path.is_file() and "Uninstall_CinePatchWorkbench.exe" not in seen_arcs:
        filtered.append((uninst_path, "Uninstall_CinePatchWorkbench.exe"))

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(f".tmp_{out_zip.name}")
    if tmp_zip.exists():
        tmp_zip.unlink()

    try:
        with zipfile.ZipFile(
            tmp_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
            allowZip64=True,
        ) as zf:
            for src, rel_arc in filtered:
                if rel_arc in {"PatchHub.exe", "Uninstall_PatchHub.exe", "影视补丁工作台.exe"}:
                    continue
                arcname = f"CinePatchWorkbench/{rel_arc}"
                if rel_arc.lower().endswith(pack_release.UNIX_EXEC_SUFFIXES):
                    raw = src.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                    zi = _make_zip_info(arcname, mtime_ts=src.stat().st_mtime, unix_mode=0o755)
                    zf.writestr(zi, raw)
                else:
                    zf.write(src, arcname)
            zf.writestr(_make_zip_info("CinePatchWorkbench/RELEASE_MANIFEST.json", unix_mode=0o644), manifest_bytes)

        with zipfile.ZipFile(tmp_zip, mode="r") as zf_check:
            bad = zf_check.testzip()
            if bad is not None:
                raise RuntimeError(f"Lightweight update zip CRC failure on {bad}")
            entry_count = len(zf_check.namelist())
        os.replace(tmp_zip, out_zip)
    except Exception:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
        raise

    size_bytes = out_zip.stat().st_size
    digest = sha256_file(out_zip)
    return {
        "installer_path": str(out_zip),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "entries": entry_count,
        "crc_ok": True,
        "sha256": digest,
    }


def cleanup_legacy_dist_and_write_sha256sums(
    dist_dir: Path,
    deliverables: list[tuple[Path, str]],
) -> Path:
    """Remove outdated release archives and write `dist/SHA256SUMS.txt`."""
    keep_names = {p.name for p, _ in deliverables}
    for pattern in (
        "PatchHub_v*.zip",
        "PatchHub_v*.exe",
        "影视补丁工作台_v*.zip",
        "影视补丁工作台_v*.exe",
        "CinePatch_Workbench_v*",
        "CinePatchWorkbench_v*.zip",
        "CinePatchWorkbench_v*.exe",
        "Join_Windows_Setup.cmd",
    ):
        for old_file in sorted(dist_dir.glob(pattern)):
            if old_file.is_file() and old_file.name not in keep_names:
                old_file.unlink(missing_ok=True)

    sums_path = dist_dir / "SHA256SUMS.txt"
    lines = [f"{digest}  {path.name}\n" for path, digest in deliverables]
    sums_path.write_bytes("".join(lines).encode("utf-8"))
    return sums_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build & verify CinePatchWorkbench (影视补丁工作台) native Windows & macOS single-file installers."
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Only normalize Unix LF scripts, build CinePatchWorkbench.icns, and compile Windows C# executables.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run compliance + privacy audits and compile stubs without writing dist/ packages.",
    )
    args = parser.parse_args()

    normalize_unix_scripts_on_disk(PATCHHUB_ROOT)
    icns_report = build_macos_icns(PATCHHUB_ROOT)
    win_bins_report = compile_windows_executables(PATCHHUB_ROOT)

    if args.compile_only:
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "compile_only",
                    "icns": icns_report,
                    "windows_binaries": win_bins_report,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    audit_report = run_preflight_audits(PATCHHUB_ROOT)
    version = str(audit_report["version"])

    if args.verify_only:
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "verify_only",
                    "audit": audit_report,
                    "icns": icns_report,
                    "windows_binaries": win_bins_report,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    manifest_bytes = generate_release_manifest_bytes(PATCHHUB_ROOT, version=version)
    (PATCHHUB_ROOT / "RELEASE_MANIFEST.json").write_bytes(manifest_bytes)

    dist_dir = PATCHHUB_ROOT / "dist"
    win_out = dist_dir / f"CinePatchWorkbench_v{version}_Setup_Windows_x64.exe"
    mac_out = dist_dir / f"CinePatchWorkbench_v{version}_macOS_AppleSilicon.zip"
    upd_zip_out = dist_dir / f"CinePatchWorkbench_v{version}_Update.zip"

    win_pkg = build_windows_setup_exe(PATCHHUB_ROOT, version, manifest_bytes, win_out)
    mac_pkg = build_macos_installer_zip(PATCHHUB_ROOT, version, manifest_bytes, mac_out)
    upd_zip_pkg = build_lightweight_update_zip(PATCHHUB_ROOT, version, manifest_bytes, upd_zip_out)

    sums_path = cleanup_legacy_dist_and_write_sha256sums(
        dist_dir,
        [
            (win_out, str(win_pkg["sha256"])),
            (mac_out, str(mac_pkg["sha256"])),
            (upd_zip_out, str(upd_zip_pkg["sha256"])),
        ],
    )

    summary = {
        "ok": True,
        "version": version,
        "audit": audit_report,
        "lightweight_update_zip": upd_zip_pkg,
        "icns": icns_report,
        "windows_binaries": win_bins_report,
        "windows_installer": win_pkg,
        "macos_installer": mac_pkg,
        "sha256sums_path": str(sums_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
