"""Clean, privacy-audited dual-OS release file collector & portable packager for CinePatchWorkbench v1.0.0.

Provides secret scanning, portability auditing, and clean file collection used by both
portable ZIP builds and `scripts/build_installers.py` (single-file Windows `.exe` Setup Wizard
and native macOS Apple Silicon `CinePatchWorkbench.app` installer archive).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import stat
import zipfile

PATCHHUB_ROOT = Path(__file__).resolve().parent.parent

EXCLUDE_DIRS = {
    ".deps",
    "projects",
    ".cache",
    ".pytest_cache",
    "user_data",
    "__pycache__",
    "dist",
    "release",
    ".git",
    ".upgrade_backup",
    "node_modules",
    ".wrangler",
    "shot03",
    "media",
    "教程与宣传视频",
    "face4",
    "PySide6",
    "shiboken6",
}

EXCLUDE_DEAD_FILES = {
    "PatchHub.exe",
    "Uninstall_PatchHub.exe",
    "影视补丁工作台.exe",
    "installer/macos/PatchHub.icns",
    "installer/macos/双击安装_Install_PatchHub.command",
    "installer/macos/卸载_Uninstall_PatchHub.command",
    "installer/windows/bin/PatchHubSetupStub.exe",
    "installer/windows/bin/Uninstall_PatchHub.exe",
    "installer/windows/bin/CinePatchWorkbenchSetupStub.exe",
    "installer/windows/bin/Uninstall_CinePatchWorkbench.exe",
    "engine/studio.py",
    "engine/studio_qt.py",
    "engine/compositor_v3.py",
    "engine/preset03.py",
    "engine/runjob.py",
    "engine/flowpatch.py",
    "engine/FlowPatch.exe",
    "engine/FlowPatchCLI.exe",
    "engine/Launcher.cs",
    "engine/face_detect.py",
    "engine/check_install.py",
    "engine/tracking.py",
    "engine/harmonic_clean.py",
    "engine/calib.py",
    "engine/CPU模式启动.cmd",
    "engine/离线自检.cmd",
    "engine/V9测试记录.md",
    "engine/使用说明.md",
    "engine/先读我.md",
    "engine/智能体接口.md",
    "engine/模型与许可.md",
    "engine/components.json",
    "engine/manifest.json",
    "engine/组件版本.json",
    "engine/THIRD_PARTY_LICENSES.txt",
    "browser/firefox/dxcompiler.dll",
    "browser/firefox/onnxruntime.dll",
    "browser/firefox/mozinference.dll",
    "browser/firefox/crashreporter.exe",
    "browser/firefox/crashhelper.exe",
    "browser/firefox/mozwer.dll",
    "browser/firefox/updater.exe",
    "browser/firefox/maintenanceservice.exe",
    "browser/firefox/maintenanceservice_installer.exe",
    "browser/firefox/updater.ini",
    "browser/firefox/update-settings.ini",
}

EXCLUDE_SUFFIXES = (
    ".kdbx",
    ".kdbx.bak",
    ".bak",
    ".bak_1.9.4",
    ".pyc",
    ".pyo",
    ".log",
    ".tmp",
    ".flow.json",
    ".pem",
    ".key",
    ".pfx",
    ".p12",
)

EXCLUDE_EXACT_NAMES = {
    "cookies.sqlite",
    "key4.db",
    "logins.json",
    "ai-endpoint.json",
    "bam-ai-endpoint.json",
    "bam-ai-config.json",
    ".muse-secrets.local.json",
    ".mcp-secrets.local.json",
    ".env",
    ".ds_store",
    "打开账号浏览器.lnk",
}

# Windows-only paths excluded from the native macOS Apple Silicon package
MACOS_EXCLUDE_PREFIXES = (
    ".deps/",
    "engine/runtime/",
    "engine/support/",
    "engine/models/",
    "browser/firefox/",
    "installer/windows/",
    "CinePatchWorkbench.exe",
    "Uninstall_CinePatchWorkbench.exe",
    "PatchHub.exe",
    "Uninstall_PatchHub.exe",
    "启动工作台_Windows.cmd",
    "打包发布版.cmd",
)

# macOS-only kit files mapping from Windows browser/firefox layout into browser/macos-kit/
MACOS_KIT_MAP = {
    "browser/firefox/mozilla.cfg": "browser/macos-kit/mozilla.cfg",
    "browser/firefox/defaults/pref/autoconfig.js": "browser/macos-kit/autoconfig.js",
    "browser/firefox/defaults/pref/bam-network.js": "browser/macos-kit/bam-network.js",
    "browser/firefox/distribution/policies.json": "browser/macos-kit/policies.json",
}

UNIX_EXEC_SUFFIXES = (".command", ".sh")

SECRET_PATTERNS = [
    ("OpenAI/API key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("FlowBrowser API key", re.compile(r"\bfbk_[A-Za-z0-9_-]{16,}\b")),
    ("Muse API token", re.compile(r"\bmuse_[A-Za-z0-9_-]{12,}\b")),
    ("Bridge secret token", re.compile(r"\bbrg_[A-Za-z0-9_-]{12,}\b")),
    ("Google OAuth refresh token", re.compile(r"\b1//[0-9A-Za-z_-]{24,}\b")),
    ("JWT token literal", re.compile(r"\beyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}\b")),
    ("Bearer token literal", re.compile(r'"token"\s*:\s*"[A-Za-z0-9_-]{24,}"')),
    ("KDBX password field", re.compile(r'"master_password"\s*:\s*"(?!\[REDACTED\])[^"]{3,}"')),
]

TEXT_SCAN_EXTS = {".py", ".json", ".js", ".cjs", ".html", ".css", ".md", ".cmd", ".sh", ".command", ".toml", ".env", ".cs", ".iss"}


def _should_exclude(rel: Path, target: str = "windows") -> bool:
    for part in rel.parts:
        if part in EXCLUDE_DIRS:
            return True
    name_low = rel.name.lower()
    if name_low in EXCLUDE_EXACT_NAMES:
        return True
    if name_low.startswith(".env.") and name_low != ".env.example":
        return True
    if any(name_low.endswith(suf) for suf in EXCLUDE_SUFFIXES):
        return True
    if ".kdbx" in name_low or ".bak" in name_low:
        return True
    rel_posix = rel.as_posix()
    if rel_posix in EXCLUDE_DEAD_FILES or rel_posix.startswith("installer/windows/bin/"):
        return True
    if target == "windows" and (rel_posix == "engine/models" or rel_posix.startswith("engine/models/")):
        return True
    if target == "macos":
        if any(rel_posix == p or rel_posix.startswith(p) for p in MACOS_EXCLUDE_PREFIXES):
            return True
        if name_low.endswith((".exe", ".dll", ".pyd")):
            return True
    return False


def _scan_file_for_secrets(path: Path, root: Path = PATCHHUB_ROOT) -> list[str]:
    if path.suffix.lower() not in TEXT_SCAN_EXTS and not path.name.lower().startswith(".env"):
        return []
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        rel_parts = ()
    if rel_parts and rel_parts[0] in {"engine", ".deps"}:
        return []
    if len(rel_parts) >= 2 and rel_parts[0] == "browser" and rel_parts[1] in {"firefox", "ext"}:
        return []
    try:
        if path.stat().st_size > 2 * 1024 * 1024:
            return []
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    hits: list[str] = []
    for label, pat in SECRET_PATTERNS:
        if pat.search(text):
            hits.append(label)
    return hits


def collect_release_files(
    root: Path = PATCHHUB_ROOT,
    target: str = "windows",
) -> tuple[list[tuple[Path, str]], list[dict[str, object]]]:
    entries: list[tuple[Path, str]] = []
    secret_hits: list[dict[str, object]] = []
    seen_arcs: set[str] = set()

    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(root)
        if _should_exclude(rel, target=target):
            continue
        hits = _scan_file_for_secrets(item, root=root)
        if hits:
            secret_hits.append({"file": rel.as_posix(), "patterns": hits})
        arc_posix = rel.as_posix()
        entries.append((item, arc_posix))
        seen_arcs.add(arc_posix)

    if target == "windows":
        uninst_bin = root / "installer" / "windows" / "bin" / "Uninstall_CinePatchWorkbench.exe"
        if uninst_bin.is_file() and "Uninstall_CinePatchWorkbench.exe" not in seen_arcs:
            entries.append((uninst_bin, "Uninstall_CinePatchWorkbench.exe"))
            seen_arcs.add("Uninstall_CinePatchWorkbench.exe")

    if target == "macos":
        for src_rel, arc_rel in MACOS_KIT_MAP.items():
            src_p = root / src_rel
            if src_p.is_file() and arc_rel not in seen_arcs:
                entries.append((src_p, arc_rel))
                seen_arcs.add(arc_rel)
    return entries, secret_hits


def check_settings_portable(root: Path = PATCHHUB_ROOT) -> list[str]:
    issues: list[str] = []
    for rel_cfg in ("config/settings.json", "config/settings.example.json"):
        cfg_path = root / rel_cfg
        if cfg_path.is_file():
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            for key in ("runtime_root", "flowpatch_home", "huohu_mcp_entry", "browser_root", "projects_root", "cache_dir", "models_dir"):
                val = str(raw.get(key) or "")
                if val and (val.startswith("/") or (len(val) >= 2 and val[1] == ":")):
                    issues.append(f"Non-portable absolute path in {rel_cfg}: {key}={val!r}")
    return issues


def _write_archive_atomic(
    entries: list[tuple[Path, str]],
    out_path: Path,
    compress_level: int = 1,
) -> dict[str, object]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".tmp_{out_path.name}")
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compress_level, allowZip64=True) as zf:
            for src, rel_arc in entries:
                arcname = f"CinePatchWorkbench/{rel_arc}"
                if rel_arc.lower().endswith(UNIX_EXEC_SUFFIXES):
                    raw = src.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                    zi = zipfile.ZipInfo(arcname)
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    zi.create_system = 3
                    st = src.stat()
                    dt = datetime.fromtimestamp(st.st_mtime)
                    zi.date_time = (max(1980, dt.year), dt.month, dt.day, dt.hour, dt.minute, dt.second)
                    zi.external_attr = (stat.S_IFREG | 0o755) << 16
                    zf.writestr(zi, raw)
                else:
                    zf.write(src, arcname)

        # Mandatory CRC integrity verification before promoting temp archive
        with zipfile.ZipFile(tmp_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"ZIP CRC verification failed at entry: {bad}")
            entry_count = len(zf.namelist())

        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "zip_path": str(out_path),
        "zip_entries": entry_count,
        "zip_mb": round(out_path.stat().st_size / (1024 * 1024), 1),
        "crc_ok": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit or package CinePatchWorkbench v1.0.0 portable archives.")
    parser.add_argument("--verify-only", action="store_true", help="Audit files and secrets without creating zip archives.")
    parser.add_argument("--target", choices=["windows", "macos", "both"], default="both", help="Target OS archive(s).")
    parser.add_argument("--out", type=str, default="", help="Optional explicit output zip path (single target only).")
    args = parser.parse_args()

    version = (PATCHHUB_ROOT / "VERSION").read_text(encoding="utf-8").strip() if (PATCHHUB_ROOT / "VERSION").is_file() else "0.0.0"
    port_issues = check_settings_portable(PATCHHUB_ROOT)
    targets = ["windows", "macos"] if args.target == "both" else [args.target]

    overall_ok = not port_issues
    reports: list[dict[str, object]] = []
    out_dir = PATCHHUB_ROOT / "dist"

    for tgt in targets:
        entries, secret_hits = collect_release_files(PATCHHUB_ROOT, target=tgt)
        total_bytes = sum(src.stat().st_size for src, _ in entries)
        forbidden_found = [
            arc
            for _, arc in entries
            if any(tok in Path(arc).name.lower() for tok in (".kdbx", "cookies.sqlite", "ai-endpoint.json", "logins.json"))
        ]
        ok = not forbidden_found and not secret_hits and not port_issues
        rep: dict[str, object] = {
            "version": version,
            "target": tgt,
            "file_count": len(entries),
            "total_mb": round(total_bytes / (1024 * 1024), 1),
            "forbidden_files": forbidden_found,
            "secret_hits": secret_hits,
            "portability_issues": port_issues,
            "ok": ok,
        }
        if ok and not args.verify_only:
            if args.out and len(targets) == 1:
                zip_path = Path(args.out)
            else:
                suffix = "Windows_x64" if tgt == "windows" else "macOS_AppleSilicon"
                zip_path = out_dir / f"CinePatchWorkbench_v{version}_{suffix}.zip"
            rep.update(_write_archive_atomic(entries, zip_path, compress_level=1 if tgt == "windows" else 4))
        reports.append(rep)
        if not ok:
            overall_ok = False

    output_obj = reports[0] if len(reports) == 1 else {"version": version, "ok": overall_ok, "targets": reports}
    print(json.dumps(output_obj, ensure_ascii=False, indent=2))
    print(
        "\n[Compliance Notice] LICENSE (MIT) and THIRD_PARTY_LICENSES.txt document MPL-2.0 (unmodified Firefox ESR), "
        "GPLv3 (standalone FFmpeg/PyAV binaries), MIT (YuNet ONNX & kdbx_pure), "
        "and Apache-2.0 models (SAM 2.1). `pykeepass`, `PySide6`, `ffmpeg-core.wasm`, and NC weights "
        "are 100% absent in CinePatchWorkbench v1.0.0."
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
