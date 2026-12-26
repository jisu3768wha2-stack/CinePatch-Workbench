"""Security helpers: safe media path validation, secret redaction, and KDBX rate limiting."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import re
import threading
import time

ALLOWED_MEDIA_EXTS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".mov",
        ".mkv",
        ".avi",
        ".webm",
        ".mxf",
        ".m4v",
        ".ts",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
        ".exr",
        ".wav",
        ".mp3",
        ".m4a",
        ".aac",
        ".flac",
    }
)

FORBIDDEN_EXACT_NAMES: frozenset[str] = frozenset(
    {
        "cookies.sqlite",
        "key4.db",
        "logins.json",
        "ai-endpoint.json",
        "bam-ai-endpoint.json",
        "bam-ai-config.json",
        ".env",
        "id_rsa",
        "id_ed25519",
    }
)

FORBIDDEN_SUFFIXES: tuple[str, ...] = (
    ".kdbx",
    ".kdbx.bak",
    ".pem",
    ".key",
    ".pfx",
    ".p12",
)

_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")

_WINDOWS_RESERVED_DEVICE_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bfbk_[A-Za-z0-9_-]{8,}\b"), "fbk_[REDACTED]"),
    (re.compile(r"\bmuse_[A-Za-z0-9_-]{12,}\b"), "muse_[REDACTED]"),
    (re.compile(r"\bbrg_[A-Za-z0-9_-]{12,}\b"), "brg_[REDACTED]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "AIza[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "sk-[REDACTED]"),
    (re.compile(r"\b1//[0-9A-Za-z_-]{20,}\b"), "1//[REDACTED]"),
    (re.compile(r'(?i)"master_password"\s*:\s*"[^"]*"'), '"master_password":"[REDACTED]"'),
    (re.compile(r'(?i)"token"\s*:\s*"[^"]*"'), '"token":"[REDACTED]"'),
)


def _reject_unsafe_os_path(raw_path: str, *, label: str = "path") -> Path:
    """Reject empty strings, NUL bytes, URI schemes, NTFS ADS, reserved device names, and UNC paths."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"{label} must not be empty")
    if "\x00" in raw_path:
        raise ValueError(f"Invalid NUL byte in {label}")

    cleaned = raw_path.strip()
    if _URI_SCHEME_RE.match(cleaned):
        raise ValueError(f"URI scheme is not allowed in {label}")
    if cleaned.startswith("\\\\") or cleaned.startswith("//"):
        raise PermissionError(f"UNC / network or device paths are forbidden: {label}")

    has_win_drive = (
        len(cleaned) >= 2
        and cleaned[0].isascii()
        and cleaned[0].isalpha()
        and cleaned[1] == ":"
    )
    rest_after_drive = cleaned[2:] if has_win_drive else cleaned
    if ":" in rest_after_drive:
        raise PermissionError(f"NTFS Alternate Data Streams are forbidden in {label}")

    for comp in re.split(r"[\\/]+", rest_after_drive):
        if not comp or comp in {".", ".."}:
            continue
        stem_upper = Path(comp).stem.rstrip(" .").upper()
        first_stem_upper = comp.split(".", 1)[0].rstrip(" .").upper()
        if stem_upper in _WINDOWS_RESERVED_DEVICE_NAMES or first_stem_upper in _WINDOWS_RESERVED_DEVICE_NAMES:
            raise PermissionError(f"Windows reserved device name is forbidden in {label}: {comp}")

    p = Path(cleaned).expanduser()
    drive = p.drive
    if drive.startswith("\\\\") or drive.startswith("//"):
        raise PermissionError(f"UNC / network or device paths are forbidden: {label}")

    expanded_str = str(p)
    exp_has_drive = (
        len(expanded_str) >= 2
        and expanded_str[0].isascii()
        and expanded_str[0].isalpha()
        and expanded_str[1] == ":"
    )
    exp_rest = expanded_str[2:] if exp_has_drive else expanded_str
    if ":" in exp_rest:
        raise PermissionError(f"NTFS Alternate Data Streams are forbidden in {label}")

    for part in p.parts:
        if not part or part in {"/", "\\", ".", ".."} or (len(part) >= 2 and part[1] == ":"):
            continue
        stem_upper = Path(part).stem.rstrip(" .").upper()
        first_stem_upper = part.split(".", 1)[0].rstrip(" .").upper()
        if stem_upper in _WINDOWS_RESERVED_DEVICE_NAMES or first_stem_upper in _WINDOWS_RESERVED_DEVICE_NAMES:
            raise PermissionError(f"Windows reserved device name is forbidden in {label}: {part}")

    return p


def validate_safe_media_path(raw_path: str) -> Path:
    """Validate a local media path against UNC/network paths, credential files, and bad extensions."""
    p = _reject_unsafe_os_path(raw_path, label="Media path")
    name_low = p.name.lower()
    if name_low in FORBIDDEN_EXACT_NAMES or any(name_low.endswith(suf) for suf in FORBIDDEN_SUFFIXES):
        raise PermissionError(f"Access to credential or sensitive file is forbidden: {p.name}")
    if ".kdbx" in name_low:
        raise PermissionError(f"Access to KeePass vault file is forbidden: {p.name}")

    ext = p.suffix.lower()
    if ext not in ALLOWED_MEDIA_EXTS:
        raise ValueError(f"Unsupported media file extension: {ext or '(none)'}")
    return p


def validate_safe_kdbx_path(raw_path: str) -> Path:
    """Validate a local KeePass vault path against UNC/network paths and invalid suffixes."""
    p = _reject_unsafe_os_path(raw_path, label="KDBX path")
    if p.suffix.lower() != ".kdbx":
        raise ValueError("Only local .kdbx vault files are supported")
    return p


def redact_secrets(text: str) -> str:
    """Scrub tokens, API keys, refresh tokens, and password JSON fields from logs/output."""
    out = str(text or "")
    for pat, repl in _REDACTION_PATTERNS:
        out = pat.sub(repl, out)
    return out


class KdbxRateLimiter:
    """Thread-safe sliding-window failure limiter to mitigate brute-force KDBX guesses."""

    def __init__(self, max_failures: int = 5, window_sec: float = 60.0) -> None:
        self.max_failures = int(max_failures)
        self.window_sec = float(window_sec)
        self._failures: deque[float] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._failures and self._failures[0] <= cutoff:
            self._failures.popleft()

    def check(self) -> tuple[bool, int]:
        """Return `(allowed, retry_after_sec)`."""
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            if len(self._failures) >= self.max_failures:
                retry_after = max(1, int(round(self.window_sec - (now - self._failures[0]))))
                return False, retry_after
            return True, 0

    def record_failure(self) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            self._failures.append(now)

    def record_success(self) -> None:
        with self._lock:
            self._failures.clear()
