"""Regression tests for security audit fixes in PatchHub."""

from __future__ import annotations

from pathlib import Path
import zipfile

from fastapi.testclient import TestClient
import pytest

from patch_hub.config import Settings
from patch_hub.integrations.kdbx_vault import inspect_kdbx
from patch_hub.pipeline import PatchPipeline
from patch_hub.security import (
    redact_secrets,
    validate_safe_kdbx_path,
    validate_safe_media_path,
)
from patch_hub.server import create_app
from scripts import pack_release, upgrade_app


def test_upgrader_blocks_windows_drive_slip_traversal_symlink_and_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "app"
    target.mkdir()

    # 1. Valid archive extracts cleanly
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("PatchHub/README.txt", "hello")
    res = upgrade_app.upgrade_from_zip(good_zip, target)
    assert res["ok"] is True
    assert (target / "README.txt").read_text(encoding="utf-8") == "hello"

    # 2. Windows drive-letter zip-slip rejected before writing anything
    for bad_name in (
        "C:/evil.bat",
        "PatchHub/D:/evil.dll",
        "PatchHub/..\\evil.txt",
        "PatchHub/../escape.txt",
        "PatchHub/sub/../../escape.txt",
        "/etc/cron.d/pwn",
    ):
        bad_zip = tmp_path / "bad.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("PatchHub/innocent.txt", "should-not-exist")
            zf.writestr(bad_name, "pwn")
        with pytest.raises(ValueError, match=r".+"):
            upgrade_app.upgrade_from_zip(bad_zip, target)
        assert not (target / "innocent.txt").exists(), f"Wrote file on {bad_name!r}"

    # Python zipfile truncates NUL bytes on readback, so verify the validator directly too
    zi_nul = zipfile.ZipInfo("placeholder")
    zi_nul.filename = "PatchHub/bad\x00.txt"
    with pytest.raises(ValueError, match="Unsafe zip entry"):
        upgrade_app._validate_archive_entry(zi_nul, target.resolve())

    # 3. Symlink entry rejected
    sym_zip = tmp_path / "sym.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("PatchHub/link.txt")
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError):
        upgrade_app.upgrade_from_zip(sym_zip, target)

    # 4. Entry size limit enforced (both declared and actual)
    monkeypatch.setattr(upgrade_app, "MAX_ENTRY_BYTES", 16)
    big_zip = tmp_path / "big.zip"
    with zipfile.ZipFile(big_zip, "w") as zf:
        zf.writestr("PatchHub/big.bin", b"A" * 64)
    with pytest.raises(ValueError):
        upgrade_app.upgrade_from_zip(big_zip, target)
    assert not (target / "big.bin").exists()


def test_unc_and_uri_paths_blocked_across_helpers_pipeline_and_http(
    isolated_settings: Settings,
) -> None:
    unc_media_paths = (
        r"\\10.0.0.1\share\clip.mp4",
        "//10.0.0.1/share/clip.mp4",
        r"\\?\UNC\10.0.0.1\share\clip.mp4",
        r"\\.\pipe\something.mp4",
    )
    for bad in unc_media_paths:
        with pytest.raises(PermissionError):
            validate_safe_media_path(bad)

    with pytest.raises(ValueError):
        validate_safe_media_path("file:///C:/videos/demo.mp4")
    with pytest.raises(ValueError):
        validate_safe_media_path("https://example.com/demo.mp4")

    for bad_kdbx in (
        r"\\10.0.0.1\share\vault.kdbx",
        "//10.0.0.1/share/vault.kdbx",
    ):
        with pytest.raises(PermissionError):
            validate_safe_kdbx_path(bad_kdbx)
        with pytest.raises(PermissionError):
            inspect_kdbx(bad_kdbx, "pw")

    with pytest.raises(ValueError):
        validate_safe_kdbx_path("file:///C:/vault.kdbx")
    with pytest.raises(ValueError):
        validate_safe_kdbx_path("C:/vault.txt")

    # Direct pipeline call (used by MCP & CLI) enforces safe media validation too
    pipe = PatchPipeline(settings=isolated_settings)
    with pytest.raises(PermissionError):
        pipe.create_job(master_path=r"\\10.0.0.1\share\clip.mp4")
    with pytest.raises(PermissionError):
        pipe.create_job(master_path="C:/secret/测试账号.kdbx")

    app = create_app(settings=isolated_settings, pipeline=pipe)
    client = TestClient(app)

    r_job = client.post("/api/jobs", json={"master_path": r"\\10.0.0.1\share\clip.mp4"})
    assert r_job.status_code == 403
    r_probe = client.post("/api/probe-frame", json={"path": "//10.0.0.1/share/clip.mp4"})
    assert r_probe.status_code == 403
    dummy_pw = "dummy"
    r_kdbx = client.post(
        "/api/kdbx/inspect",
        json={"kdbx_path": r"\\10.0.0.1\share\vault.kdbx", "master_password": dummy_pw},
    )
    assert r_kdbx.status_code == 403


def test_host_header_and_cross_site_get_blocked_against_dns_rebinding(
    isolated_settings: Settings,
) -> None:
    app = create_app(settings=isolated_settings)
    client = TestClient(app)

    r_get_rebind = client.get("/api/doctor", headers={"Host": "evil.attacker.example:19880"})
    assert r_get_rebind.status_code == 403

    r_post_rebind = client.post(
        "/api/jobs",
        json={"master_path": "demo.mp4"},
        headers={"Host": "evil.attacker.example:19880"},
    )
    assert r_post_rebind.status_code == 403

    r_cross_site_get = client.get("/api/accounts", headers={"Sec-Fetch-Site": "cross-site"})
    assert r_cross_site_get.status_code == 403

    r_ok_local = client.get("/api/doctor", headers={"Host": f"127.0.0.1:{isolated_settings.web_port}"})
    assert r_ok_local.status_code == 200


def test_redact_secrets_and_packager_exclusions() -> None:
    muse_tok = "muse_" + "a1b2c3d4e5f6g7h8"
    brg_tok = "brg_" + "z9y8x7w6v5u4t3s2"
    scrubbed = redact_secrets(f"m={muse_tok} b={brg_tok}")
    assert muse_tok not in scrubbed
    assert brg_tok not in scrubbed
    assert "muse_[REDACTED]" in scrubbed
    assert "brg_[REDACTED]" in scrubbed

    for excluded in (
        Path("browser/tools/mcp-worker/.muse-secrets.local.json"),
        Path("browser/tools/mcp-worker/.mcp-secrets.local.json"),
        Path(".env"),
        Path(".env.local"),
        Path(".env.production"),
        Path("打开账号浏览器.lnk"),
        Path(".upgrade_backup/20261222/foo.py"),
        Path("browser/tools/mcp-worker/node_modules/wrangler/index.js"),
        Path("certs/private.pem"),
        Path("certs/server.key"),
    ):
        assert pack_release._should_exclude(excluded) is True, f"Should exclude {excluded}"

    for kept in (
        Path(".env.example"),
        Path("config/settings.example.json"),
        Path("browser/tools/mcp-worker/setup-cloudflare.cjs"),
    ):
        assert pack_release._should_exclude(kept) is False, f"Should keep {kept}"


def test_file_dialog_base64_utf8_chinese_path_decoding() -> None:
    import base64
    from patch_hub.server import _decode_b64_utf8

    expected = r"F:\一件套工具\测试视频\hf_20261220_165404_demo.mp4"
    encoded = base64.b64encode(expected.encode("utf-8")).decode("ascii")
    assert _decode_b64_utf8(encoded + "\r\n") == expected
    assert _decode_b64_utf8("") is None
    assert _decode_b64_utf8("!!!not-b64!!!") is None
