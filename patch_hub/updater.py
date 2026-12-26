"""Secure remote version checker and user-controlled updater for 影视补丁工作台 (PatchHub).

Security invariants:
- NEVER downloads or installs updates automatically without explicit user action.
- Strictly enforces HTTPS with full TLS certificate verification.
- Blocks SSRF to private/loopback/link-local addresses and enforces host allowlists
  on every redirect hop.
- Mandatory SHA-256 verification against `SHA256SUMS.txt` (or signed manifest digest)
  before exposing any downloaded package for installation; mismatched files are deleted.
- ZIP updates are applied exclusively via `scripts.upgrade_app.upgrade_from_zip`
  (Zip-Slip, symlink, and `RELEASE_MANIFEST.json` verified); Windows `.exe` setups
  are verified via `/VERIFY` before launching the graphical lossless upgrade wizard.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import ipaddress
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from patch_hub import __version__
from patch_hub.bootstrap import PATCHHUB_ROOT
from patch_hub.config import DEFAULT_CONFIG_PATH, Settings

GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
SAFE_ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9._\u4e00-\u9fff-]{1,180}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

GITHUB_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "api.github.com",
        "raw.githubusercontent.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
        "codeload.github.com",
    }
)

MAX_API_JSON_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_CHECKSUMS_BYTES = 512 * 1024  # 512 KiB
MAX_UPDATE_FILE_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
USER_AGENT = f"CinePatch-Workbench-Updater/{__version__}"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_semver(raw: str) -> tuple[int, int, int, int, str]:
    """Parse SemVer string into comparable tuple `(major, minor, patch, is_stable, pre)`."""
    s = str(raw or "").strip()
    if s.lower().startswith("v"):
        s = s[1:]
    if "+" in s:
        s = s.split("+", 1)[0]
    pre = ""
    if "-" in s:
        s, pre = s.split("-", 1)
    parts = s.split(".")
    nums: list[int] = []
    for p in parts[:3]:
        m = re.match(r"^(\d+)", p.strip())
        nums.append(int(m.group(1)) if m else 0)
    while len(nums) < 3:
        nums.append(0)
    is_stable = 0 if pre else 1
    return (nums[0], nums[1], nums[2], is_stable, pre.lower())


def is_newer_version(latest: str, current: str = __version__) -> bool:
    """Return True strictly when `latest` > `current` under SemVer ordering."""
    if not str(latest or "").strip():
        return False
    return parse_semver(latest) > parse_semver(current)


def validate_github_repo(repo: str) -> str:
    cleaned = str(repo or "").strip().strip("/")
    if cleaned.startswith("https://github.com/"):
        cleaned = cleaned[len("https://github.com/") :].strip("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    if not cleaned:
        return ""
    if not GITHUB_REPO_RE.match(cleaned) or ".." in cleaned:
        raise ValueError("GitHub 仓库格式无效，请填写如 owner/repo（仅允许字母、数字、._-）")
    return cleaned


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_remote_https_url(
    raw_url: str,
    *,
    allowed_hosts: frozenset[str] | set[str] | None = None,
    resolve_dns: bool = True,
) -> str:
    """Validate an HTTPS update URL against SSRF, plaintext HTTP, and disallowed hosts."""
    u = str(raw_url or "").strip()
    parsed = urllib.parse.urlparse(u)
    if parsed.scheme.lower() != "https":
        raise ValueError("安全拦截：远端更新地址必须使用 HTTPS 加密协议")
    if parsed.username or parsed.password:
        raise ValueError("安全拦截：更新 URL 禁止嵌入凭据")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "127.0.0.1", "::1"} or host.endswith((".local", ".internal")):
        raise ValueError(f"安全拦截：禁止连接本机或内网地址 ({host or 'empty'})")

    try:
        ip = ipaddress.ip_address(host)
        if _is_forbidden_ip(str(ip)):
            raise ValueError(f"安全拦截：禁止连接私网或保留 IP ({host})")
    except ValueError as exc:
        if "安全拦截" in str(exc):
            raise

    if allowed_hosts is not None and host not in {h.lower() for h in allowed_hosts}:
        raise ValueError(f"安全拦截：不允许的更新下载域名 ({host})")

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
            for info in infos:
                addr = info[4][0]
                if _is_forbidden_ip(addr):
                    raise ValueError(f"安全拦截：域名 {host} 解析到内网/回环 IP ({addr})")
        except socket.gaierror:
            pass

    return u


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every HTTP 30x redirect target against HTTPS, host allowlist, and SSRF."""

    def __init__(self, allowed_hosts: frozenset[str] | set[str] | None) -> None:
        super().__init__()
        self._allowed_hosts = allowed_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validate_remote_https_url(resolved, allowed_hosts=self._allowed_hosts, resolve_dns=True)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _open_https(
    url: str,
    *,
    allowed_hosts: frozenset[str] | set[str] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
):
    safe_url = validate_remote_https_url(url, allowed_hosts=allowed_hosts, resolve_dns=True)
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(safe_url, headers=req_headers, method="GET")
    opener = urllib.request.build_opener(_SafeRedirectHandler(allowed_hosts))
    return opener.open(req, timeout=timeout)


def _read_bounded_bytes(resp: Any, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"远端响应超过体积上限 ({max_bytes} bytes)")
        chunks.append(chunk)
    return b"".join(chunks)


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse standard `SHA256SUMS.txt` (`<64-hex>  <filename>`) into `{basename: lower_hex}`."""
    out: dict[str, str] = {}
    for line in str(text or "").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", s)
        if not m:
            continue
        digest = m.group(1).lower()
        raw_name = m.group(2).strip().replace("\\", "/")
        leaf = raw_name.split("/")[-1].strip()
        if leaf:
            out[leaf] = digest
    return out


def _select_platform_asset(
    assets: list[dict[str, Any]],
    platform_name: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Select `(best_package_asset, checksums_asset)` for the current OS."""
    plat = (platform_name or sys.platform).lower()
    checksum_asset: dict[str, Any] | None = None
    candidates: list[tuple[int, dict[str, Any]]] = []

    for a in assets:
        if not isinstance(a, dict):
            continue
        name = str(a.get("name") or "").strip()
        dl = str(a.get("browser_download_url") or a.get("url") or "").strip()
        if not name or not dl:
            continue
        low = name.lower()
        if low in {"sha256sums.txt", "checksums.txt"}:
            checksum_asset = {
                "name": name,
                "url": dl,
                "size": int(a.get("size") or 0),
            }
            continue

        score = -1
        if plat == "win32" or plat.startswith("win"):
            if low.endswith(".zip") and ("轻量更新" in name or "update" in low):
                score = 100  # Fast incremental verified code update zip
            elif low.endswith(".exe") and ("setup" in low or "windows" in low):
                score = 90
            elif low.endswith(".zip") and ("windows" in low or "绿色" in name):
                score = 80
        elif plat == "darwin" or "mac" in plat:
            if low.endswith(".zip") and ("轻量更新" in name or "update" in low):
                score = 100
            elif low.endswith(".zip") and ("macos" in low or "applesilicon" in low):
                score = 90
            elif low.endswith(".dmg"):
                score = 70
        else:
            if low.endswith(".zip") and ("轻量更新" in name or "update" in low):
                score = 90

        if score >= 0:
            raw_digest = str(a.get("sha256") or a.get("digest") or "").strip().lower()
            if raw_digest.startswith("sha256:"):
                raw_digest = raw_digest[len("sha256:") :].strip()
            candidates.append(
                (
                    score,
                    {
                        "name": name,
                        "url": dl,
                        "size": int(a.get("size") or 0),
                        "sha256": raw_digest if SHA256_HEX_RE.match(raw_digest) else "",
                    },
                )
            )

    candidates.sort(key=lambda item: item[0], reverse=True)
    best = candidates[0][1] if candidates else None
    return best, checksum_asset


def _sanitize_asset_filename(name: str) -> str:
    leaf = str(name or "").strip().replace("\\", "/").split("/")[-1]
    if not leaf or ".." in leaf or not SAFE_ASSET_NAME_RE.match(leaf):
        raise ValueError(f"安全拦截：远端安装包文件名不合法 ({name!r})")
    if Path(leaf).suffix.lower() not in {".zip", ".exe", ".dmg"}:
        raise ValueError(f"安全拦截：不支持的更新包扩展名 ({leaf!r})")
    return leaf


class UpdateManager:
    """Thread-safe remote release checker, SHA-256 verified downloader, and installer trigger."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._last_check: dict[str, Any] | None = None
        self._download_state: dict[str, Any] = {
            "status": "idle",  # idle | downloading | verifying | ready | applying | applied | error
            "version": None,
            "filename": None,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "percent": 0.0,
            "sha256_verified": False,
            "sha256": None,
            "local_path": None,
            "error": None,
            "updated_at": None,
        }

    @property
    def updates_dir(self) -> Path:
        d = self.settings.resolved_cache_dir / "updates"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def state_file(self) -> Path:
        return self.settings.resolved_cache_dir / "update_state.json"

    def _read_persisted_state(self) -> dict[str, Any]:
        if not self.state_file.is_file():
            return {}
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_persisted_state(self, patch: dict[str, Any]) -> dict[str, Any]:
        cur = self._read_persisted_state()
        cur.update(patch)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(
            json.dumps(cur, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return cur

    def get_source_config(self) -> dict[str, Any]:
        persisted = self._read_persisted_state()
        repo = str(persisted.get("update_repo") or self.settings.update_repo or "").strip()
        manifest_url = str(
            persisted.get("update_manifest_url") or self.settings.update_manifest_url or ""
        ).strip()
        enabled = (
            bool(persisted["update_check_enabled"])
            if "update_check_enabled" in persisted
            else bool(self.settings.update_check_enabled)
        )
        return {
            "update_repo": repo,
            "update_manifest_url": manifest_url,
            "update_check_enabled": enabled,
            "skipped_version": str(persisted.get("skipped_version") or ""),
        }

    def save_source_config(
        self,
        *,
        update_repo: str | None = None,
        update_manifest_url: str | None = None,
        update_check_enabled: bool | None = None,
    ) -> dict[str, Any]:
        patch: dict[str, Any] = {}
        if update_repo is not None:
            patch["update_repo"] = validate_github_repo(update_repo)
        if update_manifest_url is not None:
            cleaned_url = str(update_manifest_url).strip()
            if cleaned_url:
                validate_remote_https_url(cleaned_url, resolve_dns=False)
            patch["update_manifest_url"] = cleaned_url
        if update_check_enabled is not None:
            patch["update_check_enabled"] = bool(update_check_enabled)

        self._write_persisted_state(patch)

        # Persist into config/settings.json only when running against the real app root (not isolated test caches)
        try:
            cache_resolved = self.settings.resolved_cache_dir.resolve()
            root_resolved = PATCHHUB_ROOT.resolve()
            cfg_path = DEFAULT_CONFIG_PATH
            if cache_resolved.is_relative_to(root_resolved) and cfg_path.is_file():
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    raw.update(patch)
                    cfg_path.write_text(
                        json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
        except Exception:
            pass

        return self.get_source_config()

    def skip_version(self, version: str) -> dict[str, Any]:
        v = str(version or "").strip()
        if not v:
            raise ValueError("version 不能为空")
        self._write_persisted_state({"skipped_version": v})
        with self._lock:
            if self._last_check and self._last_check.get("latest_version") == v:
                self._last_check["skipped"] = True
        return {"ok": True, "skipped_version": v}

    def get_status(self) -> dict[str, Any]:
        src = self.get_source_config()
        with self._lock:
            return {
                "current_version": __version__,
                "config": src,
                "last_check": dict(self._last_check) if self._last_check else None,
                "download": dict(self._download_state),
            }

    def check_for_updates(self, *, force: bool = False) -> dict[str, Any]:
        """Check GitHub Releases or custom HTTPS manifest without downloading any package."""
        src = self.get_source_config()
        repo = src["update_repo"]
        manifest_url = src["update_manifest_url"]
        skipped_ver = src["skipped_version"]

        if not src["update_check_enabled"] and not force:
            return {
                "ok": True,
                "configured": bool(repo or manifest_url),
                "enabled": False,
                "current_version": __version__,
                "has_update": False,
                "message": "自动检查更新已关闭",
            }

        if not repo and not manifest_url:
            res = {
                "ok": True,
                "configured": False,
                "enabled": src["update_check_enabled"],
                "current_version": __version__,
                "latest_version": __version__,
                "has_update": False,
                "skipped": False,
                "message": "尚未配置远端更新仓库（点击「更新源设置」填入 GitHub 仓库 owner/repo 即可启用）",
                "checked_at": _utc_now_iso(),
            }
            with self._lock:
                self._last_check = res
            return res

        if manifest_url:
            res = self._check_custom_manifest(manifest_url, skipped_ver)
        else:
            res = self._check_github_release(repo, skipped_ver)

        with self._lock:
            self._last_check = res
        return res

    def _check_github_release(self, repo: str, skipped_ver: str) -> dict[str, Any]:
        safe_repo = validate_github_repo(repo)
        api_url = f"https://api.github.com/repos/{safe_repo}/releases/latest"
        try:
            with _open_https(
                api_url,
                allowed_hosts=GITHUB_DOWNLOAD_HOSTS,
                headers={"Accept": "application/vnd.github+json"},
                timeout=12.0,
            ) as resp:
                payload = json.loads(_read_bounded_bytes(resp, MAX_API_JSON_BYTES).decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {
                    "ok": True,
                    "configured": True,
                    "source": "github",
                    "repo": safe_repo,
                    "current_version": __version__,
                    "latest_version": __version__,
                    "has_update": False,
                    "skipped": False,
                    "message": f"仓库 {safe_repo} 尚未发布正式 Release 版本",
                    "checked_at": _utc_now_iso(),
                }
            raise RuntimeError(f"GitHub Release 检查失败 (HTTP {exc.code})") from exc

        tag = str(payload.get("tag_name") or "").strip()
        latest_ver = tag.lstrip("vV") or __version__
        assets = payload.get("assets") if isinstance(payload.get("assets"), list) else []
        best_asset, checksum_asset = _select_platform_asset(assets)
        has_upd = is_newer_version(latest_ver, __version__)

        return {
            "ok": True,
            "configured": True,
            "source": "github",
            "repo": safe_repo,
            "current_version": __version__,
            "latest_version": latest_ver,
            "tag_name": tag,
            "release_name": str(payload.get("name") or tag or latest_ver),
            "release_notes": str(payload.get("body") or "")[:8000],
            "release_url": str(payload.get("html_url") or f"https://github.com/{safe_repo}/releases"),
            "published_at": str(payload.get("published_at") or ""),
            "has_update": has_upd,
            "skipped": bool(skipped_ver and parse_semver(skipped_ver) == parse_semver(latest_ver)),
            "asset": best_asset,
            "checksum_asset": checksum_asset,
            "sha256_available": bool(checksum_asset or (best_asset and best_asset.get("sha256"))),
            "checked_at": _utc_now_iso(),
        }

    def _check_custom_manifest(self, manifest_url: str, skipped_ver: str) -> dict[str, Any]:
        safe_url = validate_remote_https_url(manifest_url, resolve_dns=True)
        origin_host = (urllib.parse.urlparse(safe_url).hostname or "").lower()
        allowed = set(GITHUB_DOWNLOAD_HOSTS) | {origin_host}

        with _open_https(safe_url, allowed_hosts=allowed, timeout=12.0) as resp:
            payload = json.loads(_read_bounded_bytes(resp, MAX_API_JSON_BYTES).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("远端更新清单格式无效（根节点必须为 JSON 对象）")

        latest_ver = str(payload.get("version") or "").strip().lstrip("vV")
        if not latest_ver:
            raise ValueError("远端更新清单缺少 version 字段")

        plat_key = "windows" if sys.platform == "win32" else ("macos" if sys.platform == "darwin" else "linux")
        platforms = payload.get("platforms") if isinstance(payload.get("platforms"), dict) else {}
        plat_spec = platforms.get(plat_key) or platforms.get("universal")
        asset = None
        if isinstance(plat_spec, dict) and plat_spec.get("url"):
            asset_url = str(plat_spec["url"]).strip()
            name = str(plat_spec.get("filename") or Path(urllib.parse.urlparse(asset_url).path).name)
            asset = {
                "name": name,
                "url": asset_url,
                "size": int(plat_spec.get("size") or 0),
                "sha256": str(plat_spec.get("sha256") or "").strip().lower(),
            }

        has_upd = is_newer_version(latest_ver, __version__)
        return {
            "ok": True,
            "configured": True,
            "source": "manifest",
            "manifest_url": safe_url,
            "current_version": __version__,
            "latest_version": latest_ver,
            "release_name": str(payload.get("name") or f"v{latest_ver}"),
            "release_notes": str(payload.get("notes") or payload.get("release_notes") or "")[:8000],
            "release_url": str(payload.get("release_url") or ""),
            "published_at": str(payload.get("published_at") or ""),
            "has_update": has_upd,
            "skipped": bool(skipped_ver and parse_semver(skipped_ver) == parse_semver(latest_ver)),
            "asset": asset,
            "checksum_asset": None,
            "sha256_available": bool(asset and SHA256_HEX_RE.match(str(asset.get("sha256") or ""))),
            "checked_at": _utc_now_iso(),
        }

    def _resolve_expected_sha256(
        self,
        check_info: dict[str, Any],
        asset: dict[str, Any],
        allowed_hosts: set[str],
    ) -> str:
        inline_sha = str(asset.get("sha256") or "").strip().lower()
        if SHA256_HEX_RE.match(inline_sha):
            return inline_sha
        cs_asset = check_info.get("checksum_asset")
        if isinstance(cs_asset, dict) and cs_asset.get("url"):
            with _open_https(str(cs_asset["url"]), allowed_hosts=allowed_hosts, timeout=15.0) as resp:
                text = _read_bounded_bytes(resp, MAX_CHECKSUMS_BYTES).decode("utf-8", errors="replace")
            sums = parse_sha256sums(text)
            found = sums.get(str(asset["name"]))
            if found and SHA256_HEX_RE.match(found):
                return found
        return ""

    def start_download(self) -> dict[str, Any]:
        """Begin user-requested asynchronous download & mandatory SHA-256 verification."""
        with self._lock:
            if self._download_state["status"] in {"downloading", "verifying"}:
                return dict(self._download_state)
            check_info = dict(self._last_check) if self._last_check else None

        if check_info is None or not check_info.get("asset"):
            check_info = self.check_for_updates(force=True)
        asset = check_info.get("asset")
        if not isinstance(asset, dict) or not asset.get("url"):
            raise ValueError("当前版本没有找到匹配本系统的可下载更新包")

        safe_name = _sanitize_asset_filename(str(asset["name"]))
        dl_url = str(asset["url"]).strip()
        allowed_hosts = set(GITHUB_DOWNLOAD_HOSTS)
        if check_info.get("manifest_url"):
            mh = (urllib.parse.urlparse(str(check_info["manifest_url"])).hostname or "").lower()
            if mh:
                allowed_hosts.add(mh)
        validate_remote_https_url(dl_url, allowed_hosts=allowed_hosts, resolve_dns=True)

        with self._lock:
            self._download_state = {
                "status": "downloading",
                "version": check_info.get("latest_version"),
                "filename": safe_name,
                "downloaded_bytes": 0,
                "total_bytes": int(asset.get("size") or 0),
                "percent": 0.0,
                "sha256_verified": False,
                "sha256": None,
                "local_path": None,
                "error": None,
                "updated_at": _utc_now_iso(),
            }

        def _worker() -> None:
            part_path = self.updates_dir / f"{safe_name}.part"
            final_path = self.updates_dir / safe_name
            try:
                expected_sha = self._resolve_expected_sha256(check_info, asset, allowed_hosts)
                if not expected_sha:
                    raise ValueError(
                        "安全拦截：远端发布未提供该安装包的 SHA-256 校验值 (SHA256SUMS.txt)，已拒绝自动下载安装"
                    )

                hasher = hashlib.sha256()
                downloaded = 0
                with _open_https(dl_url, allowed_hosts=allowed_hosts, timeout=60.0) as resp:
                    cl_hdr = resp.headers.get("Content-Length")
                    total = int(cl_hdr) if (cl_hdr and cl_hdr.isdigit()) else int(asset.get("size") or 0)
                    if total > MAX_UPDATE_FILE_BYTES:
                        raise ValueError("安全拦截：远端更新包体积超过 4 GiB 上限")
                    with open(part_path, "wb") as fp:
                        last_tick = time.monotonic()
                        while True:
                            chunk = resp.read(262144)
                            if not chunk:
                                break
                            downloaded += len(chunk)
                            if downloaded > MAX_UPDATE_FILE_BYTES:
                                raise ValueError("安全拦截：下载字节数超过 4 GiB 上限")
                            fp.write(chunk)
                            hasher.update(chunk)
                            now_t = time.monotonic()
                            if now_t - last_tick >= 0.2:
                                pct = round((downloaded * 100.0 / total), 1) if total > 0 else 0.0
                                with self._lock:
                                    self._download_state["downloaded_bytes"] = downloaded
                                    self._download_state["total_bytes"] = total
                                    self._download_state["percent"] = min(99.9, pct)
                                    self._download_state["updated_at"] = _utc_now_iso()
                                last_tick = now_t

                with self._lock:
                    self._download_state["status"] = "verifying"
                    self._download_state["downloaded_bytes"] = downloaded
                    self._download_state["percent"] = 100.0
                    self._download_state["updated_at"] = _utc_now_iso()

                actual_sha = hasher.hexdigest().lower()
                if not hmac.compare_digest(actual_sha, expected_sha):
                    part_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"安全拦截：SHA-256 校验不匹配（期望 {expected_sha[:16]}...，实际 {actual_sha[:16]}...），已自动删除受损文件"
                    )

                part_path.replace(final_path)
                with self._lock:
                    self._download_state.update(
                        {
                            "status": "ready",
                            "sha256_verified": True,
                            "sha256": actual_sha,
                            "local_path": str(final_path),
                            "error": None,
                            "updated_at": _utc_now_iso(),
                        }
                    )
            except Exception as exc:
                part_path.unlink(missing_ok=True)
                with self._lock:
                    self._download_state.update(
                        {
                            "status": "error",
                            "sha256_verified": False,
                            "error": str(exc),
                            "updated_at": _utc_now_iso(),
                        }
                    )

        threading.Thread(target=_worker, name="patchhub-update-download", daemon=True).start()
        with self._lock:
            return dict(self._download_state)

    def apply_downloaded_update(self) -> dict[str, Any]:
        """Apply a SHA-256 verified downloaded update upon explicit user confirmation."""
        with self._lock:
            st = dict(self._download_state)
        if st.get("status") != "ready" or not st.get("sha256_verified") or not st.get("local_path"):
            raise ValueError("尚未有通过 SHA-256 校验的就绪更新包，请先点击「下载更新」")

        pkg_path = Path(str(st["local_path"])).resolve()
        if not pkg_path.is_file() or not pkg_path.is_relative_to(self.updates_dir.resolve()):
            raise PermissionError("安全拦截：更新包路径不在受控缓存目录内")

        ext = pkg_path.suffix.lower()
        with self._lock:
            self._download_state["status"] = "applying"
            self._download_state["updated_at"] = _utc_now_iso()

        try:
            if ext == ".zip":
                # Check if macOS .app installer archive vs in-place PatchHub code/portable zip
                import zipfile

                with zipfile.ZipFile(pkg_path, "r") as zf:
                    names = zf.namelist()
                is_macos_bundle = any(
                    ("CinePatchWorkbench.app/" in n or "PatchHub.app/" in n) for n in names
                )
                if is_macos_bundle and sys.platform == "darwin":
                    subprocess.Popen(["open", "-R", str(pkg_path)])
                    result: dict[str, Any] = {
                        "ok": True,
                        "mode": "macos_reveal_installer",
                        "package": str(pkg_path),
                        "message": "已在访达中定位已校验的 macOS 更新包，请解压后双击 Install_CinePatchWorkbench.command 完成无损升级。",
                    }
                else:
                    from scripts.upgrade_app import upgrade_from_zip

                    upg = upgrade_from_zip(pkg_path, PATCHHUB_ROOT, dry_run=False)
                    result = {
                        "ok": True,
                        "mode": "inplace_zip_upgrade",
                        "restart_required": True,
                        "upgrade": upg,
                        "message": f"已完成原地无损升级（更新 {upg['updated_count']} 个文件，保留用户工程与配置），请关闭并重新打开「影视补丁工作台」生效。",
                    }
            elif ext == ".exe" and sys.platform == "win32":
                # Verify embedded ZIP64 integrity before launching Setup wizard
                verify_proc = subprocess.run(
                    [str(pkg_path), "/VERIFY"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if verify_proc.returncode != 0 or "VERIFY_OK" not in (verify_proc.stdout + verify_proc.stderr):
                    raise RuntimeError("安全拦截：安装包 /VERIFY 自检未通过，已取消运行")
                subprocess.Popen([str(pkg_path)], cwd=str(pkg_path.parent))
                result = {
                    "ok": True,
                    "mode": "windows_setup_launched",
                    "package": str(pkg_path),
                    "message": "已通过完整性自检并启动新版图形化无损升级向导，请按向导提示点击安装（自动保留工程与配置）。",
                }
            else:
                raise ValueError(f"当前系统不支持直接执行 {ext} 更新包，文件已保存至: {pkg_path}")

            with self._lock:
                self._download_state["status"] = "applied"
                self._download_state["updated_at"] = _utc_now_iso()
            return result
        except Exception as exc:
            with self._lock:
                self._download_state["status"] = "error"
                self._download_state["error"] = str(exc)
                self._download_state["updated_at"] = _utc_now_iso()
            raise
