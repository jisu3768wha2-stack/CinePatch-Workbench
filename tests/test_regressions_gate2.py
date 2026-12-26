"""Gate 2 regression tests covering SmartSegOptions, green-screen despill, xiufu bounds, multi-segment Huohu payloads, and Web UI boxColor."""

from __future__ import annotations

from pathlib import Path
import re

import cv2
import numpy as np
import pytest

from core.media_probe import probe_media, write_image_unicode
from patch_hub.bootstrap import PATCHHUB_ROOT
from patch_hub.config import Settings
from patch_hub.core import compose_engine, effect_engine
from patch_hub.core.effect_engine import EffectEngine
from patch_hub.core.prep_engine import PrepEngine
from patch_hub.integrations.huohu_client import build_huohu_payload
from patch_hub.models import (
    ComposeEngine,
    EffectType,
    JobRecord,
    PatchMode,
    PrepSegment,
    RoiRect,
    SmartSegOptions,
    validate_huohu_payload,
)


def test_prep_engine_honors_custom_max_sec_and_overlap_sec(
    isolated_settings: Settings,
    make_test_mp4,
) -> None:
    # 48 frames @ 24fps = 2.0s; max_sec=1.0 (24f), overlap_sec=0.25 (6f) -> [0,24), [18,42), [36,48)
    master = make_test_mp4("custom_seg.mp4", width=128, height=128, frames=48, fps=24)
    job = JobRecord(
        job_id="job_reg_smartseg",
        master_path=str(master),
        patch_mode=PatchMode.SMART_SEG,
        target_platform="flow",
        roi=RoiRect(x=16, y=16, w=48, h=48),
        smart_seg=SmartSegOptions(seg_platform="flow", max_sec=1.0, overlap_sec=0.25),
    )

    res = PrepEngine.prepare(job, isolated_settings)
    assert len(res.segments) == 3
    assert [(s.start_frame, s.end_frame) for s in res.segments] == [
        (0, 23),
        (18, 41),
        (36, 47),
    ]
    assert res.segments[1].overlap_prev_sec == pytest.approx(0.25, abs=0.02)
    assert res.segments[2].overlap_prev_sec == pytest.approx(0.25, abs=0.02)


def test_effect_engine_runs_despill_for_roi_green_screen_alpha_defringe(
    isolated_settings: Settings,
    make_test_mp4,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    master = make_test_mp4(
        "reg_despill_master.mp4",
        width=128,
        height=128,
        frames=12,
        fps=24,
        with_audio=True,
        bg_bgr=(40, 40, 40),
        rect_bgr=None,
    )

    # Non-alpha RGB PNG with pure green background and green-tinted foreground rim
    donor_bgr = np.zeros((96, 96, 3), dtype=np.uint8)
    donor_bgr[:, :] = (0, 255, 0)
    cv2.circle(donor_bgr, (48, 48), 26, (90, 180, 90), thickness=-1)
    cv2.circle(donor_bgr, (48, 48), 18, (160, 140, 200), thickness=-1)
    donor_path = tmp_path / "greenscreen_donor.png"
    write_image_unicode(donor_path, donor_bgr)

    despill_calls: list[str] = []
    orig_despill = effect_engine._despill_bgr

    def _spy_despill(fg_bgr_f: np.ndarray, screen: str) -> np.ndarray:
        despill_calls.append(screen)
        return orig_despill(fg_bgr_f, screen)

    monkeypatch.setattr(effect_engine, "_despill_bgr", _spy_despill)

    job = JobRecord(
        job_id="job_reg_despill",
        master_path=str(master),
        donor_path=str(donor_path),
        patch_mode=PatchMode.EFFECT_ONLY,
        compose_engine=ComposeEngine.EFFECT_ONLY,
        effect_type=EffectType.ALPHA_DEFRINGE_OVERLAY,
        roi=RoiRect(x=16, y=16, w=96, h=96),
    )

    res = EffectEngine.run(job, isolated_settings, preview_only=True)
    assert res.engine_used == "effect_only"
    assert len(despill_calls) > 0
    assert all(s == "green" for s in despill_calls)


def test_fallback_xiufu_cfg_keeps_compare_rect_within_patch_bounds(
    make_test_mp4,
) -> None:
    master = make_test_mp4("xiufu_master_192.mp4", width=192, height=108, frames=12)
    # Smaller patch dimensions than master, with ROI near right/bottom edge of master
    pw, ph = 96, 54
    patch = make_test_mp4("xiufu_patch_96.mp4", width=pw, height=ph, frames=12)

    job = JobRecord(
        job_id="job_reg_xiufu_bounds",
        master_path=str(master),
        patch_files=[str(patch)],
        roi=RoiRect(x=120, y=60, w=64, h=44),
    )
    media_info = probe_media(master)
    cfg, report = compose_engine._fallback_xiufu_cfg(
        job, media_info, prep=None, codec="lossless"
    )
    assert report["segments"] == 1
    cmp_rect = cfg["补丁"][0]["交叉淡化"]["比较区"]
    cx0, cy0, cx1, cy1 = cmp_rect
    assert 0 <= cx0 < cx1 <= pw
    assert 0 <= cy0 < cy1 <= ph


def test_build_huohu_payload_emits_segments_for_multi_segment_prep() -> None:
    prep_segments = [
        PrepSegment(
            index=0,
            start_frame=0,
            end_frame=191,
            start_sec=0.0,
            end_sec=8.0,
            duration_sec=8.0,
            overlap_prev_sec=0.0,
            keyframes=["seg0_a.png", "seg0_b.png"],
        ),
        PrepSegment(
            index=1,
            start_frame=144,
            end_frame=239,
            start_sec=6.0,
            end_sec=10.0,
            duration_sec=4.0,
            overlap_prev_sec=2.0,
            keyframes=["seg1_a.png", "seg1_b.png"],
        ),
    ]

    flow_payload = build_huohu_payload(
        platform="flow",
        prompt="把人脸补清晰，人物的情绪是中性，2分微笑",
        keyframes=["seg0_a.png"],
        prep_segments=prep_segments,
        aspect="9:16",
    )
    assert "segments" in flow_payload
    assert len(flow_payload["segments"]) == 2
    assert flow_payload["segments"][0]["name"] == "seg_01"
    assert flow_payload["segments"][1]["name"] == "seg_02"
    assert flow_payload["segments"][1]["duration"] == "4秒"
    validate_huohu_payload(flow_payload)

    dreamina_payload = build_huohu_payload(
        platform="dreamina",
        prompt="把人脸补清晰",
        prep_segments=prep_segments,
        aspect="9:16",
    )
    assert "segments" in dreamina_payload
    assert len(dreamina_payload["segments"]) == 2
    validate_huohu_payload(dreamina_payload)


def test_web_index_html_box_color_not_prefilled() -> None:
    html = (PATCHHUB_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    m = re.search(r"<input[^>]*id=[\"']boxColor[\"'][^>]*>", html)
    assert m is not None, "Expected #boxColor input in web/index.html"
    tag = m.group(0)
    assert 'value="0,255,0"' not in tag
    assert "value='0,255,0'" not in tag
    assert 'placeholder="0,255,0"' in tag
