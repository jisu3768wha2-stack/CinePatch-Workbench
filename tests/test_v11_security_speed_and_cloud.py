"""Tests for PatchHub v1.1.0 security hardening, speed upgrades, cloud & UX APIs."""

from __future__ import annotations

from pathlib import Path
import re

from fastapi.testclient import TestClient
import pytest

from patch_hub.config import Settings
from patch_hub.core.mv_compositor import detect_fast_hevc10_encoder
from patch_hub.security import KdbxRateLimiter, redact_secrets, validate_safe_media_path
from patch_hub.server import create_app
from patch_hub.state import JobStore


def test_secret_redaction_and_job_log_scrubbing(isolated_settings: Settings) -> None:
    tok_b = "abcdef1234567890"
    tok_f = "fbk_" + "secret1234567890"
    tok_g = "AIza" + "SyD1234567890abcdefghij"
    tok_s = "sk-" + "1234567890abcdefghij"
    tok_r = "1//" + "0gAbCdEfGhIjKlMnOpQrStUvWxYz"
    tok_p = "pw" + "123"
    tok_t = "tok_" + "secret_value"
    import json as _json

    raw = f"Bearer {tok_b} {tok_f} {tok_g} {tok_s} {tok_r} " + _json.dumps(
        {"master_password": tok_p, "token": tok_t}
    )
    scrubbed = redact_secrets(raw)
    for leak in (tok_b, tok_f, tok_g, tok_s, tok_r, tok_p, tok_t):
        assert leak not in scrubbed

    store = JobStore(settings=isolated_settings)
    job = store.create_job(master_path="demo.mp4")
    log_p = store.append_log(job.job_id, f"api call with {raw}")
    written = log_p.read_text(encoding="utf-8")
    assert tok_f not in written
    assert tok_p not in written
    assert "[REDACTED]" in written


def test_validate_safe_media_path_blocks_credentials_and_bad_exts() -> None:
    ok_p = validate_safe_media_path("F:/videos/sample.mp4")
    assert ok_p.suffix.lower() == ".mp4"

    for bad_cred in (
        "C:/secret/测试账号.kdbx",
        "C:/secret/cookies.sqlite",
        "C:/secret/ai-endpoint.json",
        "C:/secret/.env",
        "C:/secret/id_rsa",
    ):
        with pytest.raises(PermissionError):
            validate_safe_media_path(bad_cred)

    with pytest.raises(ValueError):
        validate_safe_media_path("C:/docs/notes.txt")
    with pytest.raises(ValueError):
        validate_safe_media_path("C:/bad\x00file.mp4")


def test_csrf_origin_token_headers_and_kdbx_rate_limit(
    isolated_settings: Settings,
    make_test_mp4,
    tmp_path: Path,
) -> None:
    app = create_app(settings=isolated_settings)
    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert r_idx.headers.get("X-Frame-Options") == "DENY"
    assert r_idx.headers.get("X-Content-Type-Options") == "nosniff"
    assert "default-src 'self'" in (r_idx.headers.get("Content-Security-Policy") or "")
    m = re.search(r'<meta name="patchhub-token" content="([^"]+)"', r_idx.text)
    assert m is not None
    tok = m.group(1)

    master = make_test_mp4("sec_master.mp4", width=128, height=128, frames=6)

    # Cross-site / disallowed Origin blocked with 403
    r_evil = client.post(
        "/api/probe-frame",
        json={"path": str(master)},
        headers={"Origin": "https://evil.example"},
    )
    assert r_evil.status_code == 403

    # Allowed Origin without token blocked with 403
    r_notok = client.post(
        "/api/probe-frame",
        json={"path": str(master)},
        headers={"Origin": f"http://127.0.0.1:{isolated_settings.web_port}"},
    )
    assert r_notok.status_code == 403

    # Allowed Origin WITH valid token succeeds
    r_ok = client.post(
        "/api/probe-frame",
        json={"path": str(master)},
        headers={
            "Origin": f"http://127.0.0.1:{isolated_settings.web_port}",
            "X-PatchHub-Token": tok,
        },
    )
    assert r_ok.status_code == 200

    # Forbidden credential file rejected on /api/probe-frame and /api/jobs
    r_kdbx_probe = client.post("/api/probe-frame", json={"path": str(tmp_path / "vault.kdbx")})
    assert r_kdbx_probe.status_code == 403
    r_kdbx_job = client.post("/api/jobs", json={"master_path": str(tmp_path / "cookies.sqlite")})
    assert r_kdbx_job.status_code == 403

    # KDBX rate limiter locks out after 5 failures
    limiter = KdbxRateLimiter(max_failures=5, window_sec=60.0)
    for _ in range(5):
        allowed, _ = limiter.check()
        assert allowed
        limiter.record_failure()
    allowed_after, retry_s = limiter.check()
    assert not allowed_after and retry_s >= 1


def test_cloud_accounts_masking_and_logs_api(
    isolated_settings: Settings,
    make_test_mp4,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(settings=isolated_settings)
    client = TestClient(app)
    pipe = app.state.pipeline

    monkeypatch.setattr(
        pipe.huohu,
        "list_accounts",
        lambda platform="flow", include_disabled=False: {
            "ok": True,
            "flow": [
                {
                    "id": "c-1",
                    "name": "FlowTest",
                    "email": "alice.smith@gmail.com",
                    "enabled": True,
                    "status": "ok",
                    "credits": 42,
                    "busy": False,
                }
            ],
        },
    )
    monkeypatch.setattr(
        pipe.huohu,
        "get_status",
        lambda: {"ok": True, "googleDrive": {"configured": False}},
    )

    r_acc = client.get("/api/accounts?platform=flow")
    assert r_acc.status_code == 200
    data = r_acc.json()
    assert data["total_credits"] == 42
    assert data["accounts"][0]["email_masked"] == "al***@gmail.com"
    assert "alice.smith@gmail.com" not in r_acc.text

    r_cld = client.get("/api/cloud/status")
    assert r_cld.status_code == 200
    assert "google_drive_configured" in r_cld.json()

    master = make_test_mp4("log_master.mp4", width=128, height=128, frames=6)
    j = client.post("/api/jobs", json={"master_path": str(master)}).json()
    pipe.store.append_log(j["job_id"], "secret Bearer mysecretTOKEN123456")
    r_logs = client.get(f"/api/jobs/{j['job_id']}/logs")
    assert r_logs.status_code == 200
    joined = "\n".join(r_logs.json()["lines"])
    assert "mysecretTOKEN123456" not in joined
    assert "[REDACTED]" in joined


def test_detect_fast_hevc10_encoder_returns_valid_name() -> None:
    from core.media_probe import require_ffmpeg_bin

    enc = detect_fast_hevc10_encoder(require_ffmpeg_bin())
    assert enc in {"hevc_nvenc", "hevc_videotoolbox", "libx265"}
