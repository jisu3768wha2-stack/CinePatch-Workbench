"""Tests for MV reface prompts, crop/mask math, browser launcher, and release packager."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PATCHHUB_ROOT = Path(__file__).resolve().parent.parent
if str(PATCHHUB_ROOT) not in sys.path:
    sys.path.insert(0, str(PATCHHUB_ROOT))

from patch_hub.core.mv_compositor import _build_head_only_mask, compute_stable_16x9_crop_box
from patch_hub.core.mv_prompt_spec import MvPromptParams, SMILE_SPECS, build_mv_patch_prompt
from patch_hub.integrations.browser_launcher import resolve_browser_info
from patch_hub.integrations.huohu_client import build_huohu_payload
from patch_hub.models import PrepSegment
from scripts import pack_release


def test_mv_prompt_spec_includes_smile_and_lyrics() -> None:
    prompt = build_mv_patch_prompt(
        MvPromptParams(
            smile_level=2,
            lyrics="神都不定人的罪，也不對人有太高的要求",
            timing_note="00:02-00:05 唱第一句",
            has_long_note=True,
            is_outro_relaxed=True,
        )
    )
    assert SMILE_SPECS[2] in prompt
    assert "神都不定人的罪，也不對人有太高的要求" in prompt
    assert "长拖音" in prompt
    assert "尾奏" in prompt


def test_compute_stable_16x9_crop_box_even_and_bounded() -> None:
    ellipses = {i: [840.0 + (i % 5), 270.0, 70.0, 70.0] for i in range(60)}
    bx, by, bw, bh = compute_stable_16x9_crop_box(ellipses, 1920, 1080)
    assert bx % 2 == 0 and by % 2 == 0 and bw % 2 == 0 and bh % 2 == 0
    assert 0 <= bx and bx + bw <= 1920
    assert 0 <= by and by + bh <= 1080
    assert abs((bw / bh) - (16.0 / 9.0)) < 0.02


def test_build_head_only_mask_blocks_shoulders_and_border() -> None:
    crop = np.full((360, 640, 3), 180, dtype=np.uint8)
    mask = _build_head_only_mask(crop, 320.0, 160.0, 70.0, 70.0, protect_mic=True)
    assert mask.shape == (360, 640)
    assert float(mask[:4, :].max()) == 0.0
    assert float(mask[-4:, :].max()) == 0.0
    assert float(mask[:, :4].max()) == 0.0
    assert float(mask[:, -4:].max()) == 0.0
    # Center of face and upper hair crown have strong weight; wide shoulders & below chin must be zero
    assert float(mask[150, 320]) > 0.9
    assert float(mask[70, 320]) > 0.5
    assert float(mask[260, 320]) == 0.0
    assert float(mask[220, 100]) == 0.0


def test_huohu_payload_mv_reface_uses_videos_and_preserves_green_face_frames() -> None:
    mv_seg = PrepSegment(
        index=0,
        start_frame=0,
        end_frame=216,
        duration_sec=9.04,
        video_path="C:/tmp/seg_00_crop720.mp4",
        keyframes=["C:/tmp/official_ref_16x9.png"],
        clean_keyframes=["C:/tmp/official_ref_16x9.png"],
        metadata={"patch_mode": "mv_reface", "use_video_ref": True},
    )
    mv_payload = build_huohu_payload(
        platform="flow",
        prompt="mv test",
        prep_segments=[mv_seg],
        aspect="16:9",
        resolution="720p",
    )
    assert mv_payload["segments"][0]["footage"] == "素材"
    assert mv_payload["segments"][0]["videos"] == ["C:/tmp/seg_00_crop720.mp4"]

    gf_seg = PrepSegment(
        index=0,
        start_frame=0,
        end_frame=100,
        duration_sec=4.0,
        video_path="C:/tmp/seg_00.mp4",
        keyframes=["C:/tmp/kf0.png", "C:/tmp/kf1.png"],
        clean_keyframes=["C:/tmp/c0.png", "C:/tmp/c1.png"],
        metadata={"patch_mode": "green_face"},
    )
    gf_payload = build_huohu_payload(
        platform="flow",
        prompt="green face test",
        prep_segments=[gf_seg],
        aspect="16:9",
        resolution="720p",
    )
    assert gf_payload["segments"][0]["footage"] == "帧"
    assert "videos" not in gf_payload["segments"][0]


def test_browser_launcher_and_pack_release_portability() -> None:
    info = resolve_browser_info()
    assert "browser_root" in info and "profile_dir" in info
    issues = pack_release.check_settings_portable(PATCHHUB_ROOT)
    assert issues == [], issues
    assert pack_release._should_exclude(Path("projects/demo/job.json"))
    assert pack_release._should_exclude(Path("测试账号.kdbx"))
    assert pack_release._should_exclude(Path(".cache/foo.bin"))
    assert not pack_release._should_exclude(Path("patch_hub/config.py"))
