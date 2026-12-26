"""Strict validation tests for all 7 Huohu platforms and HumanActionRequired detection."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from patch_hub.integrations.huohu_client import (
    HumanActionRequired,
    HuohuClient,
    build_huohu_payload,
    detect_human_action_signal,
)
from patch_hub.models import PatchMode, PrepSegment, RoiRect, validate_huohu_payload
from patch_hub.pipeline import PatchPipeline


def test_all_seven_platforms_valid_payloads() -> None:
    valid_cases = [
        {
            "platform": "flow",
            "model": "Omni 1.2 Flash",
            "aspect": "9:16",
            "resolution": "720p",
            "duration": "8秒",
            "footage": "帧",
            "copies": 1,
            "prompt": "refine face",
            "images": ["kf1.png", "kf2.png"],
        },
        {
            "platform": "nanobanana",
            "model": "Nano Banana 3",
            "resolution": "2k",
            "aspect": "16:9",
            "copies": 2,
            "prompt": "clean portrait",
            "images": ["kf1.png"],
        },
        {
            "platform": "dreamina",
            "model": "seedance_26_flash",
            "unlimited": False,
            "aspect": "9:16",
            "resolution": "1080p",
            "duration": 10,
            "copies": 1,
            "prompt": "natural smile",
            "images": ["kf1.png"],
        },
        {
            "platform": "colab",
            "module": "mv",
            "res": 1.0,
            "duration": 12,
            "aspect": "9:16",
            "opt": True,
            "images": ["kf1.png", "kf2.png"],
            "audio": "voice.wav",
            "prompt": "singing",
        },
        {
            "platform": "runninghub",
            "module": "inf",
            "res": 1.2,
            "duration": 8.5,
            "aspect": "16:9",
            "opt": True,
            "plus": False,
            "images": ["kf1.png"],
            "tts": {"text": "hello"},
        },
        {
            "platform": "muses",
            "duration": 8,
            "aspect": "9:16",
            "images": ["kf1.png"],
            "prompt": "portrait",
        },
        {
            "platform": "gpt",
            "aspect": "自动",
            "copies": 1,
            "images": ["kf1.png"],
            "prompt": "neutral face",
        },
    ]

    for payload in valid_cases:
        parsed = validate_huohu_payload(payload)
        assert parsed.platform == payload["platform"]


@pytest.mark.parametrize(
    "bad_payload",
    [
        # Flow rejecting NanoBanana / Dreamina / Colab / illegal fields
        {"platform": "flow", "resolution": "720", "prompt": "x"},
        {"platform": "flow", "resolution": "2k", "prompt": "x"},
        {"platform": "flow", "products": ["p1"], "prompt": "x"},
        {"platform": "flow", "module": "multi", "prompt": "x"},
        {"platform": "flow", "res": 1.0, "prompt": "x"},
        {"platform": "flow", "plus": True, "prompt": "x"},
        {"platform": "flow", "opt": True, "prompt": "x"},
        {"platform": "flow", "unlimited": True, "prompt": "x"},
        {"platform": "flow", "audio": "a.wav", "prompt": "x"},
        {"platform": "flow", "tts": {"text": "hi"}, "prompt": "x"},
        {"platform": "flow", "video": "v.mp4", "prompt": "x"},
        {"platform": "flow", "videos": ["v.mp4"], "prompt": "x"},
        {"platform": "flow", "start": 0, "end": 5, "prompt": "x"},
        {"platform": "flow", "model": "Veo 3.1 - Lite", "images": ["1", "2", "3", "4"]},
        {"platform": "flow", "duration": 20, "prompt": "x"},
        # NanoBanana rejecting Flow / Colab / Dreamina fields
        {"platform": "nanobanana", "footage": "帧", "prompt": "x"},
        {"platform": "nanobanana", "duration": 8, "prompt": "x"},
        {"platform": "nanobanana", "endImage": "end.png", "prompt": "x"},
        {"platform": "nanobanana", "products": ["p1"], "prompt": "x"},
        {"platform": "nanobanana", "module": "multi", "prompt": "x"},
        {"platform": "nanobanana", "video": "v.mp4", "prompt": "x"},
        {"platform": "nanobanana", "videos": ["v.mp4"], "prompt": "x"},
        # Dreamina rejecting Flow / Colab / illegal fields & bounds
        {"platform": "dreamina", "opt": True, "prompt": "x"},
        {"platform": "dreamina", "video": "v.mp4", "prompt": "x"},
        {"platform": "dreamina", "videos": ["v.mp4"], "prompt": "x"},
        {"platform": "dreamina", "footage": "素材", "prompt": "x"},
        {"platform": "dreamina", "module": "mv", "prompt": "x"},
        {"platform": "dreamina", "plus": False, "prompt": "x"},
        {"platform": "dreamina", "res": 1.0, "prompt": "x"},
        {"platform": "dreamina", "products": ["a"], "prompt": "x"},
        {"platform": "dreamina", "model": "seedance_26_flash", "resolution": "4k"},
        {"platform": "dreamina", "model": "seedance_20_fast", "duration": 20},
        # Colab rejecting Flow / RunningHub / multi+audio
        {"platform": "colab", "footage": "帧", "prompt": "x"},
        {"platform": "colab", "plus": True, "prompt": "x"},
        {"platform": "colab", "copies": 2, "prompt": "x"},
        {"platform": "colab", "module": "multi", "audio": "a.wav"},
        # RunningHub rejecting Flow / copies / disabled qc_h3 / multi+tts
        {"platform": "runninghub", "footage": "帧", "prompt": "x"},
        {"platform": "runninghub", "copies": 2, "prompt": "x"},
        {"platform": "runninghub", "module": "qc_h3", "prompt": "x"},
        {"platform": "runninghub", "module": "multi", "tts": {"text": "hi"}},
        # Muses rejecting Flow / Colab fields
        {"platform": "muses", "footage": "帧", "prompt": "x"},
        {"platform": "muses", "opt": True, "prompt": "x"},
        {"platform": "muses", "module": "multi", "prompt": "x"},
        {"platform": "muses", "plus": False, "prompt": "x"},
        {"platform": "muses", "res": 1.0, "prompt": "x"},
        # GPT rejecting Flow / Muses / Colab fields & copies != 1
        {"platform": "gpt", "footage": "帧", "prompt": "x"},
        {"platform": "gpt", "duration": 5, "prompt": "x"},
        {"platform": "gpt", "module": "multi", "prompt": "x"},
        {"platform": "gpt", "opt": True, "prompt": "x"},
        {"platform": "gpt", "plus": False, "prompt": "x"},
        {"platform": "gpt", "res": 1.0, "prompt": "x"},
        {"platform": "gpt", "copies": 2, "prompt": "x"},
    ],
)
def test_cross_platform_parameter_mixing_raises_validation_error(bad_payload: dict) -> None:
    with pytest.raises(ValidationError):
        validate_huohu_payload(bad_payload)


def test_build_huohu_payload_builds_clean_platform_specific_dicts() -> None:
    flow_p = build_huohu_payload(
        platform="flow",
        prompt="refine face",
        keyframes=["a.png", "b.png"],
    )
    assert flow_p["platform"] == "flow"
    assert "footage" in flow_p and "duration" in flow_p
    assert "unlimited" not in flow_p and "module" not in flow_p
    assert "images" not in flow_p
    assert len(flow_p["segments"]) == 1
    assert flow_p["segments"][0]["name"] == "seg_01"
    assert flow_p["segments"][0]["images"] == ["a.png", "b.png"]

    nb_p = build_huohu_payload(
        platform="nanobanana",
        prompt="refine face",
        keyframes=["a.png"],
    )
    assert nb_p["platform"] == "nanobanana"
    assert nb_p["resolution"] == "720"
    assert "footage" not in nb_p and "duration" not in nb_p


def test_flow_payload_always_emits_segments_and_uses_clean_start_end_for_frame_mode() -> None:
    # 0-segment call: must still synthesize seg_01 and never emit top-level images
    p0 = build_huohu_payload(
        platform="flow",
        prompt="restore face",
        keyframes=["kf_0.png", "kf_mid.png", "kf_last.png"],
        clean_keyframes=["clean_0.png", "clean_mid.png", "clean_last.png"],
        footage="帧",
        duration="6秒",
        aspect="16:9",
        resolution="720p",
        copies=2,
    )
    validate_huohu_payload(p0)
    assert "images" not in p0
    assert len(p0["segments"]) == 1
    seg0 = p0["segments"][0]
    assert seg0["name"] == "seg_01"
    assert seg0["footage"] == "帧"
    assert seg0["duration"] == "6秒"
    assert seg0["aspect"] == "16:9"
    assert seg0["copies"] == 2
    assert seg0["images"] == ["clean_0.png", "clean_last.png"]

    # 1-segment PrepSegment call: must emit segments[0] and pick [clean_0, clean_last]
    one_seg = [
        PrepSegment(
            index=0,
            start_frame=0,
            end_frame=95,
            start_sec=0.0,
            end_sec=4.0,
            duration_sec=4.0,
            keyframes=["seg0_kf_0.png", "seg0_kf_mid.png", "seg0_kf_last.png"],
            clean_keyframes=["seg0_clean_0.png", "seg0_clean_mid.png", "seg0_clean_last.png"],
        )
    ]
    p1 = build_huohu_payload(
        platform="flow",
        prompt="restore face",
        keyframes=["seg0_kf_0.png", "seg0_kf_mid.png", "seg0_kf_last.png"],
        clean_keyframes=["seg0_clean_0.png", "seg0_clean_mid.png", "seg0_clean_last.png"],
        prep_segments=one_seg,
        footage="帧",
    )
    validate_huohu_payload(p1)
    assert "images" not in p1
    assert len(p1["segments"]) == 1
    assert p1["segments"][0]["name"] == "seg_01"
    assert p1["segments"][0]["duration"] == "4秒"
    assert p1["segments"][0]["footage"] == "帧"
    assert p1["segments"][0]["images"] == ["seg0_clean_0.png", "seg0_clean_last.png"]

    # Implicit effective footage == "帧" (<= 2 keyframes) with clean_keyframes >= 2
    p_implicit = build_huohu_payload(
        platform="flow",
        prompt="restore face",
        keyframes=["kf_0.png", "kf_last.png"],
        clean_keyframes=["clean_0.png", "clean_mid.png", "clean_last.png"],
    )
    validate_huohu_payload(p_implicit)
    assert p_implicit["footage"] == "帧"
    assert p_implicit["segments"][0]["footage"] == "帧"
    assert p_implicit["segments"][0]["images"] == ["clean_0.png", "clean_last.png"]

    # footage == "素材" or absent clean_keyframes keeps masked keyframes behavior
    p_mat = build_huohu_payload(
        platform="flow",
        prompt="restore face",
        keyframes=["kf_0.png", "kf_mid.png", "kf_last.png"],
        clean_keyframes=["clean_0.png", "clean_mid.png", "clean_last.png"],
        footage="素材",
    )
    validate_huohu_payload(p_mat)
    assert p_mat["segments"][0]["footage"] == "素材"
    assert p_mat["segments"][0]["images"] == ["kf_0.png", "kf_mid.png", "kf_last.png"]

    p_no_clean = build_huohu_payload(
        platform="flow",
        prompt="restore face",
        keyframes=["kf_0.png", "kf_last.png"],
        footage="帧",
    )
    validate_huohu_payload(p_no_clean)
    assert p_no_clean["segments"][0]["images"] == ["kf_0.png", "kf_last.png"]


def test_pipeline_generate_passes_clean_keyframes_for_single_segment_flow_frame_mode(
    isolated_settings,
    make_test_mp4,
) -> None:
    master = make_test_mp4("flow_single_seg.mp4", width=128, height=128, frames=24, fps=24)
    pipe = PatchPipeline(settings=isolated_settings)
    job = pipe.create_job(
        master_path=str(master),
        patch_mode=PatchMode.GREEN_BOX,
        roi=RoiRect(x=24, y=24, w=48, h=48),
        target_platform="flow",
        prompt="restore face naturally",
    )
    job = pipe.prepare(job.job_id)
    assert job.prep_result is not None
    assert len(job.prep_result.segments) == 1
    assert len(job.prep_result.clean_keyframes) >= 2

    dry = pipe.generate(
        job.job_id,
        platform="flow",
        footage="帧",
        dry_run=True,
    )
    payload = dry.huohu_payload
    assert payload is not None
    validate_huohu_payload(payload)
    assert "images" not in payload
    assert len(payload["segments"]) == 1
    expected_clean = [
        job.prep_result.clean_keyframes[0],
        job.prep_result.clean_keyframes[-1],
    ]
    assert payload["segments"][0]["footage"] == "帧"
    assert payload["segments"][0]["images"] == expected_clean


@pytest.mark.parametrize(
    ("signal_input", "expected_code"),
    [
        ("无法连接 127.0.0.1:19774: ECONNREFUSED", "browser_offline"),
        ("未找到本地 AI 控制密钥，请先启动火狐浏览器", "browser_offline"),
        ({"errorCategory": "account_auth", "error": "session expired"}, "auth_required"),
        ({"failureCode": "login_expired", "statusText": "needs login"}, "login_expired"),
        ({"failureCode": "captcha_required", "note": "solve captcha"}, "captcha_required"),
        ({"failureCode": "auth_required"}, "auth_required"),
        ({"failureCode": "2fa_required"}, "2fa_required"),
        ("Google requires 2FA verification: verify it's you", "auth_required"),
        ("请先在浏览器完成人机验证 / 二次验证 / 需要登录", "auth_required"),
        ({"tasks": [{"id": "t1", "failReason": "CAPTCHA challenge appeared"}]}, "auth_required"),
    ],
)
def test_detect_human_action_signal_triggers_human_action_required(
    signal_input,
    expected_code: str,
) -> None:
    sig = detect_human_action_signal(signal_input)
    assert isinstance(sig, HumanActionRequired)
    assert sig.failure_code == expected_code


def test_huohu_client_zero_ready_accounts_and_offline_probe(
    isolated_settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    # Isolate HOME / USERPROFILE / LOCALAPPDATA / APPDATA so real host tokens are never read
    empty_home = tmp_path / "empty_home"
    monkeypatch.setenv("HOME", str(empty_home))
    monkeypatch.setenv("USERPROFILE", str(empty_home))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "empty_local"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "empty_roaming"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: empty_home))
    monkeypatch.delenv("BAM_API_URL", raising=False)
    monkeypatch.delenv("BAM_API_TOKEN", raising=False)

    client = HuohuClient(settings=isolated_settings)
    probe = client.probe_local_http(timeout_s=0.5)
    assert probe["has_token"] is False
    assert probe["browser_online"] is False
    assert detect_human_action_signal(probe["error"]) is not None

    # Offline browser with token configured (127.0.0.1 unreachable port)
    monkeypatch.setenv("BAM_API_URL", "http://127.0.0.1:19999")
    monkeypatch.setenv("BAM_API_TOKEN", "dummy-local-token")
    probe_offline = client.probe_local_http(timeout_s=0.5)
    assert probe_offline["has_token"] is True
    assert probe_offline["browser_online"] is False
    assert probe_offline["error"] is not None
    sig_offline = detect_human_action_signal("无法连接 127.0.0.1:19774: ECONNREFUSED")
    assert sig_offline is not None and sig_offline.failure_code == "browser_offline"

    # 0 ready accounts must raise HumanActionRequired
    monkeypatch.setattr(
        client,
        "list_accounts",
        lambda platform="all", include_disabled=False: {
            "accounts": [
                {"id": "a1", "email": "x@gmail.com", "status": "needs_login", "needsLogin": True},
                {"id": "a2", "email": "y@gmail.com", "status": "disabled", "enabled": False},
            ]
        },
    )
    with pytest.raises(HumanActionRequired) as exc_info:
        client.ensure_ready_accounts("flow")
    assert exc_info.value.failure_code == "no_ready_accounts"


def test_ensure_ready_accounts_real_huohu_platform_key_shape(
    isolated_settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = HuohuClient(settings=isolated_settings)
    monkeypatch.setattr(
        client,
        "list_accounts",
        lambda platform="all", include_disabled=False: {
            "ok": True,
            "flow": [
                {"id": "c1", "enabled": True, "status": "ok", "credits": 50},
                {"id": "c2", "enabled": False, "status": "ok", "credits": 100},
            ],
        },
    )

    ready = client.ensure_ready_accounts("flow")
    assert [a["id"] for a in ready] == ["c1"]

    # nanobanana falls back to flow key when nanobanana key is absent
    ready_nb = client.ensure_ready_accounts("nanobanana")
    assert [a["id"] for a in ready_nb] == ["c1"]

    # platform="all" aggregates across known platform keys
    monkeypatch.setattr(
        client,
        "list_accounts",
        lambda platform="all", include_disabled=False: {
            "ok": True,
            "flow": [{"id": "c1", "enabled": True, "status": "ok"}],
            "dreamina": [
                {"id": "d1", "enabled": True, "status": "ready"},
                {"id": "d2", "enabled": False, "status": "ok"},
            ],
        },
    )
    ready_all = client.ensure_ready_accounts("all")
    assert [a["id"] for a in ready_all] == ["c1", "d1"]


def test_poll_until_complete_continues_on_intermediate_states(
    isolated_settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = HuohuClient(settings=isolated_settings)
    responses = iter(
        [
            {"tasks": [{"id": "t1", "status": "submitting"}]},
            {"tasks": [{"id": "t1", "status": "polling"}]},
            {"tasks": [{"id": "t1", "status": "retrying"}]},
            {"tasks": [{"id": "t1", "status": "done"}]},
        ]
    )
    calls = 0

    def fake_get_tasks(**kwargs):
        nonlocal calls
        calls += 1
        return next(responses)

    monkeypatch.setattr(client, "get_tasks", fake_get_tasks)
    final_resp = client.poll_until_complete(batch_id="b1", poll_interval_s=0.01, timeout_s=5.0)
    assert calls == 4
    assert final_resp["tasks"][0]["status"] == "done"


def test_pipeline_generate_auto_starts_queue_when_not_running_and_clears_human_action(
    isolated_settings,
    make_test_mp4,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    master = make_test_mp4("auto_start_queue.mp4", width=128, height=128, frames=12, fps=24)
    pipe = PatchPipeline(settings=isolated_settings)
    job = pipe.create_job(
        master_path=str(master),
        patch_mode=PatchMode.GREEN_BOX,
        roi=RoiRect(x=16, y=16, w=48, h=48),
        target_platform="flow",
        prompt="restore face",
        confirm_before_generate=False,
    )
    job = pipe.prepare(job.job_id)

    # Simulate stale human_action fields that should be cleared when generation finalizes
    pipe.store.update_job(
        job.job_id,
        human_action_reason="stale reason",
        human_action_instructions="stale instructions",
    )

    manage_calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        pipe.huohu,
        "probe_local_http",
        lambda timeout_s=2.0: {
            "has_token": True,
            "browser_online": True,
            "status_payload": {"running": False},
        },
    )
    monkeypatch.setattr(
        pipe.huohu,
        "ensure_ready_accounts",
        lambda platform: [{"id": "acct-1", "status": "ready"}],
    )
    monkeypatch.setattr(
        pipe.huohu,
        "submit_tasks",
        lambda payload: {"batchId": "b_auto_1", "taskIds": ["t_auto_1"]},
    )

    def fake_manage_tasks(action: str, **kwargs):
        manage_calls.append((action, kwargs))
        return {"ok": True, "running": True}

    monkeypatch.setattr(pipe.huohu, "manage_tasks", fake_manage_tasks)
    monkeypatch.setattr(
        pipe.huohu,
        "poll_until_complete",
        lambda **kw: {
            "tasks": [{"id": "t_auto_1", "status": "done", "resultFile": str(master)}]
        },
    )

    done_job = pipe.generate(job.job_id, auto_confirm=True)
    assert manage_calls[0] == ("setRunning", {"running": True})
    assert [c for c in manage_calls if c[0] == "setRunning"] == [("setRunning", {"running": True})]
    assert done_job.status.value == "downloaded"
    assert done_job.human_action_reason is None
    assert done_job.human_action_instructions is None

    # Non-fatal if manage_tasks raises; and skipped when status_payload.running is True
    job2 = pipe.create_job(
        master_path=str(master),
        patch_mode=PatchMode.GREEN_BOX,
        roi=RoiRect(x=16, y=16, w=48, h=48),
        target_platform="flow",
        prompt="restore face",
        confirm_before_generate=False,
    )
    job2 = pipe.prepare(job2.job_id)

    def raising_manage_tasks(action: str, **kwargs):
        raise RuntimeError("mocked manage_tasks unsupported")

    monkeypatch.setattr(pipe.huohu, "manage_tasks", raising_manage_tasks)
    done_job2 = pipe.generate(job2.job_id, auto_confirm=True)
    assert done_job2.status.value == "downloaded"

    job3 = pipe.create_job(
        master_path=str(master),
        patch_mode=PatchMode.GREEN_BOX,
        roi=RoiRect(x=16, y=16, w=48, h=48),
        target_platform="flow",
        prompt="restore face",
        confirm_before_generate=False,
    )
    job3 = pipe.prepare(job3.job_id)
    manage_calls_3: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        pipe.huohu,
        "probe_local_http",
        lambda timeout_s=2.0: {
            "has_token": True,
            "browser_online": True,
            "status_payload": {"running": True},
        },
    )
    monkeypatch.setattr(
        pipe.huohu,
        "manage_tasks",
        lambda action, **kwargs: manage_calls_3.append((action, kwargs)) or {"ok": True},
    )
    done_job3 = pipe.generate(job3.job_id, auto_confirm=True)
    assert done_job3.status.value == "downloaded"
    assert [c for c in manage_calls_3 if c[0] == "setRunning"] == []
