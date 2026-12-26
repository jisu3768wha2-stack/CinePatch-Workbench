"""Regression & compliance tests for PatchHub v1.2.0 upgrades."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import zipfile

from fastapi.testclient import TestClient
import pytest

from patch_hub import __version__
from patch_hub.config import Settings
from patch_hub.core.mv_prompt_spec import ensure_clarity_and_audio_prompt
from patch_hub.core.prep_engine import PrepEngine
from patch_hub.integrations.huohu_client import HuohuClient, HumanActionRequired, build_huohu_payload
from patch_hub.integrations.kdbx_pure import create_kdbx_v4, read_kdbx_entries
from patch_hub.models import JobStatus, PatchMode, RoiRect
from patch_hub.pipeline import PatchPipeline, _colocate_zb_deliverable
from patch_hub.security import validate_safe_media_path
from patch_hub.server import create_app

PATCHHUB_ROOT = Path(__file__).resolve().parent.parent


def test_v12_version_and_no_gpl_pykeepass_dependency() -> None:
    assert __version__ == "1.0.0"
    assert (PATCHHUB_ROOT / "VERSION").read_text(encoding="utf-8").strip() == __version__
    pyproject = (PATCHHUB_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    assert "pykeepass" not in pyproject
    setup_deps = (PATCHHUB_ROOT / "scripts" / "setup_deps.py").read_text(encoding="utf-8").lower()
    assert "pykeepass" not in setup_deps
    deps_dir = PATCHHUB_ROOT / ".deps"
    if deps_dir.is_dir():
        bad = [p.name for p in deps_dir.iterdir() if p.name.lower().startswith(("pykeepass", "pycryptodomex", "cryptodome"))]
        assert bad == [], f"Unexpected GPL/removed deps left in .deps: {bad}"


def test_kdbx_pure_roundtrip_and_zero_secret_leak(tmp_path: Path) -> None:
    vault = tmp_path / "pure_test.kdbx"
    pw = "MasterPass_v12_Test!"
    create_kdbx_v4(
        vault,
        pw,
        [
            {
                "title": "FlowAccount01",
                "username": "demo@example.com",
                "password": "TOP_SECRET_ENTRY_PW_999",
                "url": "https://labs.google",
                "totp": "BASE32SECRETXYZ",
            }
        ],
    )
    entries = read_kdbx_entries(vault, pw)
    assert len(entries) == 1
    assert entries[0]["title"] == "FlowAccount01"
    assert entries[0]["username"] == "demo@example.com"
    assert entries[0]["has_totp"] is True
    blob = json.dumps(entries)
    assert "TOP_SECRET_ENTRY_PW_999" not in blob
    assert "BASE32SECRETXYZ" not in blob
    with pytest.raises(ValueError):
        read_kdbx_entries(vault, "WrongPassword!")


def test_unified_xpi_v1911_and_no_external_update_feed() -> None:
    xpi1 = PATCHHUB_ROOT / "browser" / "ext" / "flow-ext.xpi"
    xpi2 = (
        PATCHHUB_ROOT
        / "browser"
        / "firefox"
        / "distribution"
        / "extensions"
        / "browser-multi-account-manager-rebuild@local.dev.xpi"
    )
    assert xpi1.is_file() and xpi2.is_file()
    h1 = hashlib.sha256(xpi1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(xpi2.read_bytes()).hexdigest()
    assert h1 == h2, "Bundled flow-ext.xpi and distribution XPI must be byte-identical"
    with zipfile.ZipFile(xpi1, "r") as zf:
        assert zf.testzip() is None
        mf = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert mf["version"] in {"2.0.0", "2.0.1", "2.1.0", "2.1.1", "2.1.2"}
        mb = zf.read("src/mcp-bridge.js").decode("utf-8")
        assert "const DEFAULT_UPDATE_FEED_URL = '';" in mb
        assert "fb-muse-dad32d.workers.dev" not in mb
        fs = zf.read("src/flow-submit.js").decode("utf-8")
        assert "keepAgent" in fs


def test_setup_cloudflare_worker_name_and_no_cli_secret() -> None:
    sc = (PATCHHUB_ROOT / "browser" / "tools" / "mcp-worker" / "setup-cloudflare.cjs").read_text(encoding="utf-8")
    assert "readWranglerWorkerName" in sc
    assert "flowbrowser-muse" not in sc
    assert "$si = [CimClass]::new" not in sc
    assert "cloud-bridge --worker" not in sc
    assert "pbcopy" in sc


def test_huohu_client_loginfailed_credit_cap_and_prompt_clarity(monkeypatch: pytest.MonkeyPatch) -> None:
    assert HuohuClient._account_is_ready({"enabled": True, "status": "loginFailed"}) is False
    assert HuohuClient._account_is_ready({"enabled": True, "status": "ok"}) is True

    # Auto duration capped at 10s for free accounts
    p = build_huohu_payload(
        platform="flow",
        prompt="test",
        keyframes=["a.png"],
        prep_segments=[{"index": 0, "duration_sec": 12.6, "keyframes": ["a.png"]}],
        keep_agent=True,
    )
    assert p["segments"][0]["duration"] == "10秒"
    assert p["keepAgent"] is True
    assert p["segments"][0]["keepAgent"] is True
    assert HuohuClient.estimate_flow_credits(p) == 30

    # Credit pre-check blocks insufficient accounts before wasting dispatch cycles
    hc = HuohuClient()
    monkeypatch.setattr(
        hc,
        "list_accounts",
        lambda platform="flow", include_disabled=False: {
            "ok": True,
            "flow": [{"id": "1", "name": "Free1", "enabled": True, "status": "ok", "credits": 24}],
        },
    )
    with pytest.raises(HumanActionRequired) as exc_info:
        hc.ensure_ready_accounts("flow", min_credits=30)
    assert exc_info.value.failure_code == "insufficient_credits"

    # Prompt clarity + original-audio enforcement
    enriched = ensure_clarity_and_audio_prompt("把多余的手去掉")
    assert "清晰" in enriched and "原音频" in enriched

    # Soonest upcoming credit refresh sorting
    import datetime as _dt
    now_ts = _dt.datetime(2026, 12, 24, 12, 0, 0).timestamp()
    sorted_accts = HuohuClient.sort_accounts_by_soonest_refresh(
        [
            {"id": "later", "name": "Flow 12.28", "credits": 50, "lastUsed": 0},
            {"id": "soon", "name": "Flow 12.25", "credits": 50, "lastUsed": 100},
            {"id": "none", "name": "Flow plain", "credits": 50, "lastUsed": 0},
            {"id": "rpc", "name": "Flow RPC", "credits": 50, "nextRefreshAt": (now_ts + 3600) * 1000, "lastUsed": 500},
        ],
        now_ts=now_ts,
        min_credits=30,
    )
    assert [a["id"] for a in sorted_accts] == ["rpc", "soon", "later", "none"]


def test_clean_lead_blur_fps24_decimate_and_audio_ext(
    isolated_settings: Settings,
    make_test_mp4,
    tmp_path: Path,
) -> None:
    assert validate_safe_media_path("C:/audio/master_mix.wav").suffix == ".wav"
    assert validate_safe_media_path("C:/audio/track.mp3").suffix == ".mp3"

    master_30 = make_test_mp4("m30.mp4", width=160, height=120, frames=30, fps=30)
    pipe = PatchPipeline(settings=isolated_settings)
    job = pipe.create_job(
        master_path=str(master_30),
        patch_mode=PatchMode.CLEAN_LEAD_BLUR,
        roi=RoiRect(x=0.25, y=0.25, w=0.5, h=0.5, normalized=True),
        fps_24_decimate=True,
        blur_sigma=8.0,
        shot_label="demo30",
        colocate_output=True,
    )
    prep = PrepEngine.prepare(job, isolated_settings)
    assert prep.segments and prep.segments[0].metadata.get("decimated_24fps") is True
    assert Path(prep.segments[0].video_path).is_file()

    # Co-located ZB deliverable next to source master
    co = _colocate_zb_deliverable(job, master_30, target_res="native")
    co_out = Path(co["colocated_output"])
    assert co_out.is_file()
    assert co_out.parent == master_30.parent
    assert re.match(r"^ZB_\d{8}_demo30_V01\.mp4$", co_out.name)


def test_api_token_enforced_for_null_origin_and_require_token_env(
    isolated_settings: Settings,
    make_test_mp4,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATCHHUB_REQUIRE_TOKEN", "1")
    app = create_app(settings=isolated_settings)
    client = TestClient(app)
    master = make_test_mp4("tok_check.mp4", width=128, height=128, frames=6)

    # Origin: null must be blocked
    r_null = client.post("/api/probe-frame", json={"path": str(master)}, headers={"Origin": "null"})
    assert r_null.status_code == 403

    # Missing token with PATCHHUB_REQUIRE_TOKEN=1 must be blocked even without Origin header
    r_notok = client.post("/api/probe-frame", json={"path": str(master)})
    assert r_notok.status_code == 403

    # Valid session token succeeds
    r_idx = client.get("/")
    tok = re.search(r'<meta name="patchhub-token" content="([^"]+)"', r_idx.text).group(1)
    r_ok = client.post("/api/probe-frame", json={"path": str(master)}, headers={"X-PatchHub-Token": tok})
    assert r_ok.status_code == 200
