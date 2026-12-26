"""Acceptance tests for PrepEngine (dual-channel prep) and EffectEngine (3 pure-effect modes)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.media_probe import probe_media, read_frame_bgr, write_image_unicode
from core.xiufu_modules import face as xiufu_face
from patch_hub.config import Settings
from patch_hub.core.compose_engine import ComposeEngineRunner
from patch_hub.core.effect_engine import EffectEngine
from patch_hub.core.prep_engine import PrepEngine
from patch_hub.integrations import huohu_client
from patch_hub.models import (
    ComposeEngine,
    EffectType,
    JobRecord,
    PatchMode,
    RoiKeyframe,
    RoiRect,
    SmartSegOptions,
)


@pytest.mark.parametrize(
    ("patch_mode", "box_color", "expected_bgr"),
    [
        (PatchMode.GREEN_BOX, None, (0, 255, 0)),
        (PatchMode.BLACK_BOX, None, (0, 0, 0)),
        (PatchMode.CUSTOM_BOX, [255, 0, 128], (128, 0, 255)),
    ],
)
def test_prep_engine_box_modes_dual_channel(
    isolated_settings: Settings,
    make_test_mp4,
    patch_mode: PatchMode,
    box_color: list[int] | None,
    expected_bgr: tuple[int, int, int],
) -> None:
    master = make_test_mp4(
        f"box_{patch_mode.value}.mp4",
        width=128,
        height=128,
        frames=12,
        fps=24,
        with_audio=True,
    )
    job = JobRecord(
        job_id=f"job_prep_{patch_mode.value}",
        master_path=str(master),
        patch_mode=patch_mode,
        box_color=box_color,
        roi=RoiRect(x=32, y=32, w=48, h=48),
    )

    res = PrepEngine.prepare(job, isolated_settings)
    assert Path(res.prep_manifest_path).is_file()
    assert len(res.keyframes) == 3
    assert len(res.clean_keyframes) == 3
    assert len(res.segments) == 1

    seg = res.segments[0]
    assert seg.video_path is not None and Path(seg.video_path).is_file()
    seg_info = probe_media(seg.video_path)
    assert seg_info["width"] == 128
    assert seg_info["height"] == 128
    assert seg_info["frames"] == 12
    assert seg_info["has_audio"] is True

    # Verify painted keyframe has expected BGR color inside ROI
    kf_img = cv2.imdecode(np.fromfile(res.keyframes[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert kf_img is not None
    center_px = tuple(int(v) for v in kf_img[56, 56])
    assert center_px == expected_bgr


def test_prep_engine_green_face_and_head_blur_no_depth(
    isolated_settings: Settings,
    make_test_mp4,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    master = make_test_mp4("face_synth.mp4", width=320, height=180, frames=12, fps=24)

    # Mock deterministic face detection across all 12 frames so test is fast & hardware-independent
    monkeypatch.setattr(
        xiufu_face,
        "detect",
        lambda path, w, h, n, **kw: [
            [[120.0, 40.0, 80.0, 80.0, 0.95]] for _ in range(n)
        ],
    )

    job_gf = JobRecord(
        job_id="job_prep_green_face",
        master_path=str(master),
        patch_mode=PatchMode.GREEN_FACE,
    )
    res_gf = PrepEngine.prepare(job_gf, isolated_settings)
    assert res_gf.face_tracks_path is not None
    assert Path(res_gf.face_tracks_path).is_file()
    assert len(res_gf.keyframes) == 3
    assert len(res_gf.segments) == 1 and Path(res_gf.segments[0].video_path).is_file()

    # Center of detected face ellipse should be painted pure green
    kf_gf = cv2.imdecode(np.fromfile(res_gf.keyframes[1], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert kf_gf is not None
    assert tuple(int(v) for v in kf_gf[80, 160]) == (0, 255, 0)

    # head_blur_depth with enable_depth=False must NOT invoke depth download/inference
    job_hb = JobRecord(
        job_id="job_prep_head_blur",
        master_path=str(master),
        patch_mode=PatchMode.HEAD_BLUR_DEPTH,
        enable_depth=False,
        blur_sigma=8.0,
    )
    res_hb = PrepEngine.prepare(job_hb, isolated_settings)
    assert res_hb.depth_paths == []
    assert len(res_hb.keyframes) == 3
    assert len(res_hb.segments) == 1 and Path(res_hb.segments[0].video_path).is_file()


def test_prep_engine_smart_seg_flow_overlap(
    isolated_settings: Settings,
    make_test_mp4,
) -> None:
    # 240 frames @ 24fps = 10.0s -> Flow default (<=8s, 2s overlap) yields 2 segments:
    # [0, 192) and [144, 240) with 48 frames (2.0s) overlap.
    master = make_test_mp4(
        "smart_seg_10s.mp4",
        width=128,
        height=128,
        frames=240,
        fps=24,
        with_audio=True,
    )
    job = JobRecord(
        job_id="job_prep_smart_seg",
        master_path=str(master),
        patch_mode=PatchMode.SMART_SEG,
        target_platform="flow",
        roi=RoiRect(x=0.25, y=0.25, w=0.5, h=0.5, normalized=True),
        smart_seg=SmartSegOptions(seg_platform="flow"),
    )
    res = PrepEngine.prepare(job, isolated_settings)
    assert len(res.segments) == 2
    assert res.segments[0].start_frame == 0
    assert res.segments[0].end_frame == 191
    assert res.segments[1].start_frame == 144
    assert res.segments[1].end_frame == 239
    assert res.segments[1].overlap_prev_sec == pytest.approx(2.0, abs=0.05)
    for seg in res.segments:
        assert seg.video_path is not None and Path(seg.video_path).is_file()
        assert len(seg.keyframes) == 3
        assert len(seg.clean_keyframes) == 3


def test_effect_only_all_three_modes_zero_ai_calls(
    isolated_settings: Settings,
    make_test_mp4,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure zero AI / Huohu calls are ever attempted
    def _forbid_huohu(*args, **kwargs):
        raise AssertionError("EffectEngine must never call Huohu AI!")

    monkeypatch.setattr(huohu_client.HuohuClient, "submit_tasks", _forbid_huohu)
    monkeypatch.setattr(huohu_client.HuohuClient, "call_mcp", _forbid_huohu)

    master = make_test_mp4(
        "effect_master.mp4",
        width=128,
        height=128,
        frames=12,
        fps=24,
        with_audio=True,
        bg_bgr=(30, 50, 80),
        rect_bgr=(190, 170, 150),
    )

    # 1. alpha_defringe_overlay with synthetic RGBA PNG donor
    rgba = np.zeros((128, 128, 4), dtype=np.uint8)
    cv2.circle(rgba, (64, 64), 28, (40, 200, 240, 255), thickness=-1)
    donor_rgba = tmp_path / "donor_rgba.png"
    write_image_unicode(donor_rgba, rgba)

    job_alpha = JobRecord(
        job_id="job_eff_alpha",
        master_path=str(master),
        donor_path=str(donor_rgba),
        patch_mode=PatchMode.EFFECT_ONLY,
        compose_engine=ComposeEngine.EFFECT_ONLY,
        effect_type=EffectType.ALPHA_DEFRINGE_OVERLAY,
    )
    res_alpha = ComposeEngineRunner.compose(job_alpha, isolated_settings)
    assert res_alpha.engine_used == "effect_only"
    assert res_alpha.output_path is not None and Path(res_alpha.output_path).is_file()
    assert len(res_alpha.preview_files) >= 3
    job_alpha.compose_result = res_alpha
    ver_alpha = ComposeEngineRunner.verify(job_alpha, isolated_settings)
    assert ver_alpha.ok is True
    assert ver_alpha.verifier == "effect_qc"
    assert ver_alpha.summary["audio_match"] is True

    # 2. mask_replace_blend with donor MP4 + ROI
    donor_mp4 = make_test_mp4(
        "donor_blend.mp4",
        width=128,
        height=128,
        frames=12,
        fps=24,
        with_audio=False,
        bg_bgr=(200, 120, 60),
        rect_bgr=(220, 180, 120),
    )
    job_blend = JobRecord(
        job_id="job_eff_blend",
        master_path=str(master),
        donor_path=str(donor_mp4),
        patch_mode=PatchMode.EFFECT_ONLY,
        compose_engine=ComposeEngine.EFFECT_ONLY,
        effect_type=EffectType.MASK_REPLACE_BLEND,
        roi=RoiRect(x=32, y=32, w=64, h=64),
        feather_px=8.0,
    )
    res_blend = EffectEngine.run(job_blend, isolated_settings)
    assert res_blend.output_path is not None and Path(res_blend.output_path).is_file()
    job_blend.compose_result = res_blend
    ver_blend = ComposeEngineRunner.verify(job_blend, isolated_settings)
    assert ver_blend.ok is True
    assert ver_blend.summary["frame_match"] is True
    assert ver_blend.summary["audio_match"] is True
    assert ver_blend.summary["max_outside_roi_mean_diff"] < 2.5

    # 3. blur_or_box_mask with keyframed ROI
    job_blur = JobRecord(
        job_id="job_eff_blur",
        master_path=str(master),
        patch_mode=PatchMode.EFFECT_ONLY,
        compose_engine=ComposeEngine.EFFECT_ONLY,
        effect_type=EffectType.BLUR_OR_BOX_MASK,
        roi_keyframes=[
            RoiKeyframe(frame=0, x=24, y=24, w=48, h=48),
            RoiKeyframe(frame=11, x=40, y=40, w=48, h=48),
        ],
        blur_sigma=6.0,
        feather_px=6.0,
    )
    res_blur = EffectEngine.run(job_blur, isolated_settings)
    assert res_blur.output_path is not None and Path(res_blur.output_path).is_file()
    out_frame = read_frame_bgr(res_blur.output_path, 0)
    assert out_frame.shape == (128, 128, 3)
    job_blur.compose_result = res_blur
    ver_blur = ComposeEngineRunner.verify(job_blur, isolated_settings)
    assert ver_blur.ok is True
    assert ver_blur.summary["audio_match"] is True
