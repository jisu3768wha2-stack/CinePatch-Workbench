"""Regression tests for security audit fixes and remote user-controlled updater."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from patch_hub import __version__
from patch_hub.config import Settings
from patch_hub.integrations.huohu_client import HuohuClient
from patch_hub.server import create_app
from patch_hub.state import JobStore
from patch_hub.updater import (
    GITHUB_DOWNLOAD_HOSTS,
    UpdateManager,
    is_newer_version,
    parse_semver,
    parse_sha256sums,
    validate_github_repo,
    validate_remote_https_url,
)

PATCHHUB_ROOT = Path(__file__).resolve().parent.parent


def test_job_store_strict_job_id_blocks_drive_ads_and_reserved_names(tmp_path: Path) -> None:
    store = JobStore(projects_root=tmp_path / "projects")
    for bad in ("", ".", "..", "C:", "C:foo", "job:ads", "NUL", "CON", "COM1.txt", "../escape", "a/b", "a\\b", ".hidden"):
        with pytest.raises(ValueError):
            store.job_dir(bad)
    ok_dir = store.job_dir("job_abc123-test.1")
    assert ok_dir.parent == store.projects_root


def test_compliance_get_is_strictly_readonly(isolated_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    clean_cfg = isolated_settings.model_copy(update={"update_repo": "", "update_manifest_url": ""})
    app = create_app(settings=clean_cfg)
    client = TestClient(app)

    calls: list[bool] = []
    import scripts.audit_compliance as ac

    orig = ac.run_compliance_audit

    def _spy(root, write_sbom=True):
        calls.append(bool(write_sbom))
        return {"ok": True, "first_party_license": "MIT", "version": __version__}

    monkeypatch.setattr(ac, "run_compliance_audit", _spy)
    r = client.get("/api/compliance?write_sbom=true")
    assert r.status_code == 200
    assert calls == [False]
    monkeypatch.setattr(ac, "run_compliance_audit", orig)


def test_huohu_probe_blocks_plaintext_non_loopback_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BAM_API_URL", "http://evil.attacker.example:19774")
    monkeypatch.setenv("BAM_API_TOKEN", "fake_local_token_12345678")
    client = HuohuClient()
    res = client.probe_local_http(timeout_s=0.5)
    assert res["browser_online"] is False
    assert "安全限制" in str(res.get("error") or "")


def test_static_security_hardening_in_worker_mcp_uninstaller_and_macos() -> None:
    review_js = (PATCHHUB_ROOT / "browser" / "tools" / "mcp-worker" / "review-hub-module.js").read_text(encoding="utf-8")
    assert "review-fallback-secret" not in review_js
    assert "timingSafeEq" in review_js
    assert "sanitizeMediaMime" in review_js
    assert "verifyMediaSig" in review_js

    worker_js = (PATCHHUB_ROOT / "browser" / "tools" / "mcp-worker" / "worker.js").read_text(encoding="utf-8")
    assert "sanitizeReviewMime" in worker_js
    assert "default-src 'none'; sandbox" in worker_js

    setup_cf = (PATCHHUB_ROOT / "browser" / "tools" / "mcp-worker" / "setup-cloudflare.cjs").read_text(encoding="utf-8")
    assert "BAM_MUSE_BRIDGE_SECRET" in setup_cf
    assert "'--secret', sec.BRIDGE_SECRET" not in setup_cf

    bam_js = (PATCHHUB_ROOT / "browser" / "tools" / "bam-mcp-server.cjs").read_text(encoding="utf-8")
    assert "code_challenge_methods_supported: ['S256']" in bam_js
    assert "checkOAuthRateLimit" in bam_js
    assert "frame-ancestors 'none'" in bam_js

    uninst_cs = (PATCHHUB_ROOT / "installer" / "windows" / "PatchHubUninstall.cs").read_text(encoding="utf-8")
    assert 'FileName = "cmd.exe"' not in uninst_cs
    assert "/c ping 127.0.0.1" not in uninst_cs
    assert "PATCHHUB_DEL_EXE" in uninst_cs
    assert "FileAttributes.ReparsePoint" in uninst_cs

    for mac_script in (
        PATCHHUB_ROOT / "installer" / "macos" / "双击安装_Install_PatchHub.command",
        PATCHHUB_ROOT / "安装与启动_macOS.command",
    ):
        raw = mac_script.read_bytes()
        assert b"\r\n" not in raw
        txt = raw.decode("utf-8")
        assert "/tmp/patchhub_firefox_esr.dmg" not in txt
        assert "mktemp -d" in txt


def test_updater_semver_ssrf_checksums_and_api(isolated_settings: Settings) -> None:
    assert parse_semver("v1.0.1") > parse_semver("1.0.0")
    assert is_newer_version("1.1.0", "1.0.0") is True
    assert is_newer_version("1.0.0", "1.0.0") is False
    assert is_newer_version("1.0.0-beta.1", "1.0.0") is False

    assert validate_github_repo("https://github.com/myorg/cinepatch.git") == "myorg/cinepatch"
    with pytest.raises(ValueError):
        validate_github_repo("../evil/repo")

    with pytest.raises(ValueError):
        validate_remote_https_url("http://github.com/a/b", allowed_hosts=GITHUB_DOWNLOAD_HOSTS, resolve_dns=False)
    with pytest.raises(ValueError):
        validate_remote_https_url("https://127.0.0.1/payload.zip", resolve_dns=False)
    with pytest.raises(ValueError):
        validate_remote_https_url("https://169.254.169.254/latest", resolve_dns=False)
    with pytest.raises(ValueError):
        validate_remote_https_url("https://evil.example/a.zip", allowed_hosts=GITHUB_DOWNLOAD_HOSTS, resolve_dns=False)

    good_sha = hashlib.sha256(b"demo").hexdigest()
    parsed_sums = parse_sha256sums(f"{good_sha}  dist/影视补丁工作台_v1.0.1_轻量更新包.zip\n")
    assert parsed_sums["影视补丁工作台_v1.0.1_轻量更新包.zip"] == good_sha

    clean_cfg = isolated_settings.model_copy(update={"update_repo": "", "update_manifest_url": ""})
    app = create_app(settings=clean_cfg)
    client = TestClient(app)
    tok = app.state.session_token

    r_chk = client.get("/api/update/check")
    assert r_chk.status_code == 200
    assert r_chk.json()["configured"] is False
    assert r_chk.json()["has_update"] is False

    # CSRF check on mutating update config endpoint
    r_bad_origin = client.post(
        "/api/update/config",
        json={"update_repo": "demo/repo"},
        headers={"Origin": "https://evil.example"},
    )
    assert r_bad_origin.status_code == 403

    r_cfg = client.post(
        "/api/update/config",
        json={"update_repo": "demo-org/cinepatch", "update_check_enabled": True},
        headers={"X-PatchHub-Token": tok},
    )
    assert r_cfg.status_code == 200
    assert r_cfg.json()["config"]["update_repo"] == "demo-org/cinepatch"

    r_skip = client.post(
        "/api/update/skip",
        json={"version": "1.0.1"},
        headers={"X-PatchHub-Token": tok},
    )
    assert r_skip.status_code == 200
    assert r_skip.json()["skipped_version"] == "1.0.1"

    # Applying without a verified downloaded package must fail cleanly
    r_apply = client.post("/api/update/apply", headers={"X-PatchHub-Token": tok})
    assert r_apply.status_code == 400
