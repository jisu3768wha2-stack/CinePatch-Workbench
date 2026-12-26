"""Acceptance tests for FastAPI Web/REST server and `patch-hub` MCP server."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from patch_hub import mcp_server
from patch_hub.config import Settings
from patch_hub.integrations.huohu_client import HumanActionRequired
from patch_hub.server import create_app
from tests.conftest import create_temp_kdbx


def test_fastapi_endpoints_lifecycle_traversal_and_kdbx_redaction(
    isolated_settings: Settings,
    make_test_mp4,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(settings=isolated_settings)
    client = TestClient(app)

    # Static & UI routes
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "text/html" in r_index.headers.get("content-type", "")

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200

    # Doctor
    r_doc = client.get("/api/doctor")
    assert r_doc.status_code == 200
    doc_data = r_doc.json()
    for key in ("platform", "compute", "flowpatch", "xiufu", "huohu", "depth_anything_v2_small"):
        assert key in doc_data

    # Create & list & get job
    master = make_test_mp4("srv_master.mp4", width=128, height=128, frames=12)
    r_create = client.post(
        "/api/jobs",
        json={
            "master_path": str(master),
            "patch_mode": "green_box",
            "roi": {"x": 16, "y": 16, "w": 48, "h": 48},
            "confirm_before_generate": True,
            "confirm_before_master": True,
        },
    )
    assert r_create.status_code == 200
    job_data = r_create.json()
    job_id = job_data["job_id"]
    assert job_data["status"] == "created"

    r_list = client.get("/api/jobs")
    assert r_list.status_code == 200
    assert any(j["job_id"] == job_id for j in r_list.json()["jobs"])

    r_get = client.get(f"/api/jobs/{job_id}")
    assert r_get.status_code == 200
    assert r_get.json()["job_id"] == job_id

    # Prepare job
    r_prep = client.post(f"/api/jobs/{job_id}/prepare")
    assert r_prep.status_code == 200
    prep_job = r_prep.json()
    assert prep_job["status"] == "prepared"
    kf_name = Path(prep_job["prep_result"]["keyframes"][0]).name

    # Valid media fetch works
    r_media_ok = client.get(f"/api/jobs/{job_id}/media/keyframes/{kf_name}")
    assert r_media_ok.status_code == 200
    assert len(r_media_ok.content) > 0

    # Path traversal & invalid media kind rejections
    for bad_path in (
        f"/api/jobs/{job_id}/media/keyframes/..%5Cjob.json",
        f"/api/jobs/{job_id}/media/keyframes/..%2Fjob.json",
        f"/api/jobs/{job_id}/media/keyframes/../../job.json",
        f"/api/jobs/{job_id}/media/unknown_kind/{kf_name}",
        f"/api/jobs/{job_id}/media/keyframes/nonexistent.png",
    ):
        r_bad = client.get(bad_path)
        assert r_bad.status_code in (400, 403, 404)

    # Confirm gate: generate pauses at awaiting_generate_confirm, then confirm -> mocked Huohu pause -> resume
    r_gen_gate = client.post(f"/api/jobs/{job_id}/generate", json={"auto_confirm": False})
    assert r_gen_gate.status_code == 200
    assert r_gen_gate.json()["status"] == "awaiting_generate_confirm"

    pipe = app.state.pipeline
    monkeypatch.setattr(
        pipe.huohu,
        "probe_local_http",
        lambda timeout_s=2.0: {"has_token": True, "browser_online": True},
    )

    state = {"step": 0}

    def _mock_ready(platform: str):
        if state["step"] == 0:
            state["step"] += 1
            raise HumanActionRequired("2FA required in browser")
        return [{"id": "acct-1", "status": "ready"}]

    monkeypatch.setattr(pipe.huohu, "ensure_ready_accounts", _mock_ready)
    monkeypatch.setattr(
        pipe.huohu,
        "submit_tasks",
        lambda payload: {"batchId": "b_srv_1", "taskIds": ["t_srv_1"]},
    )
    monkeypatch.setattr(
        pipe.huohu,
        "poll_until_complete",
        lambda **kw: {
            "tasks": [{"id": "t_srv_1", "status": "done", "resultFile": str(master)}]
        },
    )

    r_confirm = client.post(
        f"/api/jobs/{job_id}/confirm",
        json={"stage": "generate", "approved": True, "auto_continue": True},
    )
    assert r_confirm.status_code == 200
    assert r_confirm.json()["status"] == "paused_human_action"

    r_resume = client.post(
        f"/api/jobs/{job_id}/resume",
        json={"action": "retry", "note": "2FA finished"},
    )
    assert r_resume.status_code == 200
    assert r_resume.json()["status"] == "downloaded"

    # /api/kdbx/inspect with temporary .kdbx and dummy password
    dummy_pw = "dummy-test-pass-123"
    entry_pw = "HiddenKdbxEntrySecret_999"
    kdbx_path = create_temp_kdbx(
        tmp_path / "srv_vault.kdbx",
        password=dummy_pw,
        entries=[
            {
                "title": "ServerTestGoogle",
                "username": "server.user@gmail.com",
                "password": entry_pw,
                "url": "https://accounts.google.com",
                "totp": "TOTP_SECRET_DO_NOT_LEAK",
            }
        ],
    )
    r_kdbx = client.post(
        "/api/kdbx/inspect",
        json={"kdbx_path": str(kdbx_path), "master_password": dummy_pw},
    )
    assert r_kdbx.status_code == 200
    kdbx_json = r_kdbx.json()
    assert kdbx_json["account_count"] == 1
    assert kdbx_json["accounts"][0]["username_masked"] == "se***@gmail.com"
    assert kdbx_json["accounts"][0]["has_totp"] is True

    raw_text = json.dumps(kdbx_json, ensure_ascii=False)
    for secret in (dummy_pw, entry_pw, "TOTP_SECRET_DO_NOT_LEAK", "server.user@gmail.com"):
        assert secret not in raw_text


def test_mcp_server_registers_all_seven_tools_and_executes(
    isolated_settings: Settings,
    make_test_mp4,
) -> None:
    expected_tools = {
        "hub_doctor",
        "hub_create_and_prepare",
        "hub_generate",
        "hub_compose",
        "hub_confirm",
        "hub_verify",
        "hub_jobs",
    }
    tools = asyncio.run(mcp_server.mcp.list_tools())
    registered_names = {t.name for t in tools}
    assert registered_names == expected_tools

    # Bind singleton pipeline to isolated settings inside tmp_path
    pipe = mcp_server.get_pipeline(isolated_settings)
    assert pipe.settings.resolved_projects_root == isolated_settings.resolved_projects_root

    doc_res = mcp_server.hub_doctor()
    assert isinstance(doc_res, dict)
    assert "platform" in doc_res
    assert "flowpatch" in doc_res

    master = make_test_mp4("mcp_master.mp4", width=128, height=128, frames=12)
    prep_res = mcp_server.hub_create_and_prepare(
        master_path=str(master),
        patch_mode="black_box",
        roi={"x": 16, "y": 16, "w": 48, "h": 48},
    )
    job_id = prep_res["job_id"]
    assert prep_res["status"] == "prepared"

    jobs_list = mcp_server.hub_jobs()
    assert any(j["job_id"] == job_id for j in jobs_list["jobs"])

    single_job = mcp_server.hub_jobs(job_id=job_id)
    assert single_job["job_id"] == job_id
