"""Safe in-place upgrader for PatchHub release archives.

Preserves `projects/`, `.cache/`, user-modified `config/settings.json`,
and `%APPDATA%` / `~/Library/Application Support` browser profiles.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import hmac
import json
import os
from pathlib import Path
import shutil
import zipfile

PATCHHUB_ROOT = Path(__file__).resolve().parent.parent

PRESERVE_PREFIXES = (
    "projects/",
    ".cache/",
    "user_data/",
    "config/settings.json",
)

# Zip bomb & special-file safety limits (PatchHub full portable package is ~4.4 GiB)
MAX_ENTRY_BYTES = 2 * 1024 * 1024 * 1024
MAX_TOTAL_BYTES = 14 * 1024 * 1024 * 1024
_COPY_CHUNK_BYTES = 1024 * 1024
_FORBIDDEN_UNIX_MODES = frozenset(
    {
        0o120000,  # symlink
        0o020000,  # char device
        0o060000,  # block device
        0o010000,  # FIFO
        0o140000,  # socket
    }
)


def _validate_archive_entry(info: zipfile.ZipInfo, target_root_resolved: Path) -> tuple[str, Path] | None:
    """Validate a single zip entry against Zip-Slip (incl. Windows drive letters), symlinks, and traversal."""
    raw_name = info.filename
    if "\x00" in raw_name or "\\" in raw_name:
        raise ValueError(f"Unsafe zip entry path rejected: {raw_name!r}")
    if info.is_dir():
        return None

    rel = raw_name
    for prefix in ("CinePatchWorkbench/", "PatchHub/"):
        if rel.startswith(prefix):
            rel = rel[len(prefix) :]
            break
    if not rel or rel.endswith("/"):
        return None
    if rel.startswith("/") or ":" in rel:
        raise ValueError(f"Absolute or drive-anchored zip entry rejected: {raw_name!r}")

    rel_path = Path(rel)
    if rel_path.is_absolute() or bool(rel_path.drive) or ".." in rel_path.parts:
        raise ValueError(f"Path traversal zip entry rejected: {raw_name!r}")

    unix_type = (info.external_attr >> 16) & 0o170000
    if unix_type in _FORBIDDEN_UNIX_MODES:
        raise ValueError(f"Symlink or special zip entry rejected: {raw_name!r}")

    if info.file_size < 0 or info.file_size > MAX_ENTRY_BYTES:
        raise ValueError(f"Zip entry exceeds max allowed size ({MAX_ENTRY_BYTES} bytes): {raw_name!r}")

    dst_candidate = target_root_resolved / rel_path
    cur = dst_candidate
    while cur != target_root_resolved:
        if cur.is_symlink():
            raise ValueError(f"Destination path traverses an existing symlink: {rel!r}")
        parent = cur.parent
        if parent == cur:
            raise ValueError(f"Destination escapes target root: {rel!r}")
        cur = parent

    dst_resolved = dst_candidate.resolve()
    if dst_resolved == target_root_resolved or not dst_resolved.is_relative_to(target_root_resolved):
        raise ValueError(f"Resolved destination escapes target root: {raw_name!r}")

    return rel, dst_resolved


def _parse_release_manifest(raw_bytes: bytes) -> dict[str, str]:
    """Parse optional RELEASE_MANIFEST.json into a normalized `{rel_path: expected_sha256}` map."""
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Malformed RELEASE_MANIFEST.json in upgrade archive") from exc
    if not isinstance(payload, dict):
        raise ValueError("RELEASE_MANIFEST.json root must be a JSON object")

    expected: dict[str, str] = {}

    def _record(raw_rel: object, raw_sha: object) -> None:
        if not isinstance(raw_rel, str) or not raw_rel.strip():
            raise ValueError(f"Invalid file path in RELEASE_MANIFEST.json: {raw_rel!r}")
        if not isinstance(raw_sha, str) or len(raw_sha.strip()) != 64:
            raise ValueError(f"Invalid SHA-256 digest for {raw_rel!r} in RELEASE_MANIFEST.json")
        rel = raw_rel.strip().replace("\\", "/")
        for prefix in ("CinePatchWorkbench/", "PatchHub/"):
            if rel.startswith(prefix):
                rel = rel[len(prefix) :]
                break
        if not rel or rel.startswith("/") or ":" in rel or ".." in Path(rel).parts:
            raise ValueError(f"Unsafe path in RELEASE_MANIFEST.json: {raw_rel!r}")
        digest = raw_sha.strip().lower()
        int(digest, 16)  # validate hex
        expected[rel] = digest

    for key in ("files", "core_files", "checksums", "sha256"):
        section = payload.get(key)
        if section is None:
            continue
        if isinstance(section, dict):
            for k, v in section.items():
                if isinstance(v, str):
                    _record(k, v)
                elif isinstance(v, dict) and "sha256" in v:
                    _record(k, v["sha256"])
                else:
                    raise ValueError(f"Unsupported manifest entry format for {k!r}")
        elif isinstance(section, list):
            for item in section:
                if not isinstance(item, dict):
                    raise ValueError("Manifest file list items must be objects")
                p_val = item.get("path") if "path" in item else item.get("file")
                _record(p_val, item.get("sha256"))
        else:
            raise ValueError(f"Unsupported RELEASE_MANIFEST.json section {key!r}")

    return expected


def _should_mark_executable(info: zipfile.ZipInfo, rel: str) -> bool:
    """Return True if an extracted archive entry should receive Unix mode 0o755."""
    rel_low = rel.lower()
    if rel_low.endswith((".command", ".sh")):
        return True
    if "/Contents/MacOS/" in f"/{rel}":
        return True
    return bool((info.external_attr >> 16) & 0o111)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(_COPY_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def upgrade_from_zip(zip_path: Path, target_root: Path = PATCHHUB_ROOT, *, dry_run: bool = False) -> dict[str, object]:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Release zip not found: {zip_path}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target_root_resolved = target_root.resolve()
    backup_dir = target_root_resolved / ".upgrade_backup" / stamp
    updated: list[str] = []
    skipped: list[str] = []
    chmod_restored: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        # Phase 1: pre-validate every archive entry (and optional RELEASE_MANIFEST.json) before modifying disk
        plan: list[tuple[zipfile.ZipInfo, str, Path]] = []
        declared_total = 0
        manifest_info: zipfile.ZipInfo | None = None
        for info in zf.infolist():
            checked = _validate_archive_entry(info, target_root_resolved)
            if checked is None:
                continue
            rel, dst = checked
            if rel == "RELEASE_MANIFEST.json":
                manifest_info = info
            declared_total += info.file_size
            if declared_total > MAX_TOTAL_BYTES:
                raise ValueError(f"Archive exceeds total extracted size limit ({MAX_TOTAL_BYTES} bytes)")
            if any(rel == p or rel.startswith(p) for p in PRESERVE_PREFIXES) and dst.exists():
                skipped.append(rel)
                continue
            plan.append((info, rel, dst))

        manifest_expected: dict[str, str] = {}
        if manifest_info is not None:
            if manifest_info.file_size > 32 * 1024 * 1024:
                raise ValueError("RELEASE_MANIFEST.json exceeds 32 MiB safety limit")
            manifest_expected = _parse_release_manifest(zf.read(manifest_info))

        # Phase 2: stream-extract with live byte enforcement, SHA-256 tracking, and Unix 0o755 restoration
        actual_total = 0
        extracted_shas: dict[str, str] = {}
        for info, rel, dst in plan:
            updated.append(rel)
            is_exec = _should_mark_executable(info, rel)
            if dry_run:
                if is_exec:
                    chmod_restored.append(rel)
                continue
            if dst.exists() and not rel.startswith("engine/") and not rel.startswith("browser/"):
                b_dst = backup_dir / rel
                b_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, b_dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            entry_bytes = 0
            hasher = hashlib.sha256() if rel in manifest_expected else None
            try:
                with zf.open(info, "r") as src_fp, open(dst, "wb") as dst_fp:
                    while True:
                        chunk = src_fp.read(_COPY_CHUNK_BYTES)
                        if not chunk:
                            break
                        entry_bytes += len(chunk)
                        actual_total += len(chunk)
                        if entry_bytes > MAX_ENTRY_BYTES or actual_total > MAX_TOTAL_BYTES:
                            raise ValueError(f"Extracted payload exceeded size limit for {rel!r}")
                        if hasher is not None:
                            hasher.update(chunk)
                        dst_fp.write(chunk)
                if hasher is not None:
                    actual_sha = hasher.hexdigest()
                    extracted_shas[rel] = actual_sha
                    if not hmac.compare_digest(actual_sha, manifest_expected[rel]):
                        raise ValueError(
                            f"Release manifest SHA-256 mismatch for {rel!r}: "
                            f"expected {manifest_expected[rel]}, got {actual_sha}"
                        )
            except Exception:
                dst.unlink(missing_ok=True)
                raise

            if is_exec:
                chmod_restored.append(rel)
                try:
                    os.chmod(dst, 0o755)
                except OSError:
                    pass

        # Phase 3: verify all core files listed in RELEASE_MANIFEST.json exist and match SHA-256 on disk
        manifest_verified_count = 0
        if manifest_info is not None and not dry_run:
            skipped_set = set(skipped)
            for m_rel, exp_sha in manifest_expected.items():
                if m_rel in skipped_set or m_rel == "RELEASE_MANIFEST.json":
                    continue
                m_dst = target_root_resolved / Path(m_rel)
                if m_dst.is_symlink() or not m_dst.is_file():
                    raise ValueError(f"Release manifest core file missing after extraction: {m_rel!r}")
                disk_sha = extracted_shas.get(m_rel) or _sha256_file(m_dst)
                if not hmac.compare_digest(disk_sha, exp_sha):
                    raise ValueError(
                        f"Release manifest SHA-256 mismatch for {m_rel!r}: expected {exp_sha}, got {disk_sha}"
                    )
                manifest_verified_count += 1

    return {
        "ok": True,
        "zip_path": str(zip_path),
        "target_root": str(target_root),
        "dry_run": dry_run,
        "updated_count": len(updated),
        "preserved_count": len(skipped),
        "executable_restored_count": len(chmod_restored),
        "manifest_present": manifest_info is not None,
        "manifest_verified_count": manifest_verified_count,
        "backup_dir": str(backup_dir) if (not dry_run and backup_dir.exists()) else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Upgrade PatchHub in place from a release zip.")
    parser.add_argument("zip_path", help="Path to CinePatchWorkbench_v*_Update.zip")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    import json

    res = upgrade_from_zip(Path(args.zip_path), PATCHHUB_ROOT, dry_run=args.dry_run)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
