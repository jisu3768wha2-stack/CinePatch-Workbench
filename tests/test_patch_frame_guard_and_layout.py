"""Unit tests for pre-compose patch frame integrity guard (DIS flow repair) and ZB subdir archive layout."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import re

import av
import cv2
import numpy as np

from core.media_probe import probe_media
from patch_hub.config import Settings
from patch_hub.core import patch_frame_guard
from patch_hub.core.compose_engine import ComposeEngineRunner
from patch_hub.models import ComposeEngine, PatchMode, RoiRect
from patch_hub.pipeline import PatchPipeline, _colocate_zb_deliverable, _repaired_map_from_metrics


def _make_moving_frame(width: int, height: int, pos_x: float) -> np.ndarray:
    img = np.full((height, width, 3), (32, 36, 44), dtype=np.uint8)
    cx = int(round(pos_x))
    cy = height // 2
    cv2.rectangle(img, (cx - 18, cy - 24), (cx + 18, cy + 24), (190, 210, 235), -1)
    cv2.circle(img, (cx, cy), 8, (80, 110, 200), -1)
    # Textured stripes give DIS optical flow crisp motion gradients
    for dx in (-12, -4, 4, 12):
        cv2.line(img, (cx + dx, cy - 20), (cx + dx, cy + 20), (120, 140, 175), 1)
    return img


def _write_frames_mp4(
    path: Path,
    frames: list[np.ndarray],
    *,
    fps: int = 24,
    pts_ticks: list[int] | None = None,
    time_base_den: int = 24000,
) -> Path:
    h, w = frames[0].shape[:2]
    with av.open(str(path), mode="w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width = w
        st.height = h
        st.pix_fmt = "yuv420p"
        st.options = {"preset": "ultrafast", "crf": "14"}
        if pts_ticks is not None:
            st.codec_context.time_base = Fraction(1, time_base_den)
        for i, fr in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(fr, format="bgr24")
            if pts_ticks is not None:
                vf.pts = int(pts_ticks[i])
                vf.time_base = Fraction(1, time_base_den)
            for pkt in st.encode(vf):
                c.mux(pkt)
        for pkt in st.encode():
            c.mux(pkt)
    return path


def test_pts_gap_detection_and_dis_flow_repair(tmp_path: Path) -> None:
    # 12 frames moving smoothly, with a 2-frame PTS drop hole between index 4 and 5
    w, h = 192, 128
    frames = [_make_moving_frame(w, h, 36 + i * 8.0) for i in range(12)]
    # 1000 ticks per frame at 24fps (time_base = 1/24000)
    ticks = [i * 1000 for i in range(5)] + [(i + 2) * 1000 for i in range(5, 12)]
    hole_mp4 = _write_frames_mp4(
        tmp_path / "pts_hole.mp4", frames, fps=24, pts_ticks=ticks, time_base_den=24000
    )

    audit = patch_frame_guard.inspect_patch_frames(hole_mp4, expected_frames=14, expected_fps=24.0)
    assert audit.missing_frames == 2
    assert len(audit.pts_gaps) == 1
    assert audit.pts_gaps[0]["after_frame"] == 4
    assert audit.pts_gaps[0]["missing_count"] == 2

    repaired = patch_frame_guard.audit_and_repair_patch(
        hole_mp4,
        expected_frames=14,
        expected_fps=24.0,
        auto_interpolate=True,
        repaired_dir=tmp_path / "repaired",
    )
    assert repaired.repaired is True
    assert repaired.status == "repaired"
    assert repaired.interpolated_frames >= 2
    assert repaired.repaired_path is not None and Path(repaired.repaired_path).is_file()
    info = probe_media(repaired.repaired_path)
    assert int(info["frames"]) == 14


def test_frozen_jump_detection_and_midpoint_dis_replacement(tmp_path: Path) -> None:
    w, h = 192, 128
    # Smooth 3.5px/frame motion, then frame 6 freezes (duplicates 5) and jumps forward by 18px at frame 7
    frames = []
    for i in range(12):
        if i <= 5:
            frames.append(_make_moving_frame(w, h, 30 + i * 3.5))
        elif i == 6:
            frames.append(frames[5].copy())
        else:
            frames.append(_make_moving_frame(w, h, 30 + 5 * 3.5 + 18.0 + (i - 7) * 3.5))
    frozen_mp4 = _write_frames_mp4(tmp_path / "frozen_jump.mp4", frames, fps=24)

    audit = patch_frame_guard.inspect_patch_frames(frozen_mp4, expected_frames=12, expected_fps=24.0)
    assert 6 in audit.frozen_jumps

    repaired = patch_frame_guard.audit_and_repair_patch(
        frozen_mp4,
        expected_frames=12,
        expected_fps=24.0,
        auto_interpolate=True,
        repaired_dir=tmp_path / "repaired",
    )
    assert repaired.repaired is True
    assert repaired.interpolated_frames >= 1
    # Check repaired frame 6 is no longer frozen against frame 5
    rep_frames, _, _, _ = patch_frame_guard._decode_video_frames_and_pts(repaired.repaired_path)
    assert len(rep_frames) == 12
    diff_56 = float(np.mean(np.abs(rep_frames[6].astype(np.float32) - rep_frames[5].astype(np.float32))))
    assert diff_56 > 0.5


def test_short_patch_18_to_24_repair_and_compose_metrics(
    isolated_settings: Settings,
    tmp_path: Path,
) -> None:
    w, h = 160, 120
    master_frames = [_make_moving_frame(w, h, 30 + i * 4.0) for i in range(24)]
    patch_frames = [_make_moving_frame(w, h, 30 + i * 5.2) for i in range(18)]
    master = _write_frames_mp4(tmp_path / "master24.mp4", master_frames, fps=24)
    short_patch = _write_frames_mp4(tmp_path / "patch18.mp4", patch_frames, fps=24)

    pipe = PatchPipeline(settings=isolated_settings)
    job = pipe.create_job(
        master_path=str(master),
        patch_mode=PatchMode.GREEN_BOX,
        compose_engine=ComposeEngine.XIUFU,
        roi=RoiRect(x=0.2, y=0.2, w=0.6, h=0.6, normalized=True),
        auto_interpolate_patches=True,
        colocate_output=True,
        shot_label="16镜",
        confirm_before_master=False,
    )
    job = pipe.store.update_job(job.job_id, patch_files=[str(short_patch)])

    # Direct pipeline pre-check endpoint
    report = pipe.check_and_repair_patches(job.job_id)
    assert report.repaired_any is True
    assert report.total_missing_frames == 6
    assert report.total_interpolated_frames >= 6
    rep_path = report.items[0].repaired_path
    assert rep_path is not None and int(probe_media(rep_path)["frames"]) == 24

    # ComposeEngineRunner automatically audits & records metrics["patch_frame_audit"]
    comp_res = ComposeEngineRunner.compose(
        pipe.store.get_job(job.job_id),
        isolated_settings,
        preview_only=True,
        codec="main10-hq",
    )
    assert "patch_frame_audit" in comp_res.metrics
    audit_m = comp_res.metrics["patch_frame_audit"]
    assert audit_m["repaired_any"] is True
    assert audit_m["total_missing_frames"] == 6
    assert audit_m["items"][0]["status"] == "repaired"


def test_zb_layout_final_in_root_patches_in_subdir_deduped(
    isolated_settings: Settings,
    tmp_path: Path,
) -> None:
    media_dir = tmp_path / "shots"
    media_dir.mkdir()
    w, h = 160, 120
    master = _write_frames_mp4(
        media_dir / "src_16.mp4",
        [_make_moving_frame(w, h, 30 + i * 3.0) for i in range(12)],
        fps=24,
    )
    raw_patch = _write_frames_mp4(
        tmp_path / "flow_raw.mp4",
        [_make_moving_frame(w, h, 30 + i * 3.5) for i in range(10)],
        fps=24,
    )
    rep_patch = _write_frames_mp4(
        tmp_path / "flow_rep.mp4",
        [_make_moving_frame(w, h, 30 + i * 3.0) for i in range(12)],
        fps=24,
    )

    pipe = PatchPipeline(settings=isolated_settings)
    job = pipe.create_job(
        master_path=str(master),
        shot_label="16镜",
        colocate_output=True,
        patch_subdir_name="补丁",
    )
    job = pipe.store.update_job(job.job_id, patch_files=[str(raw_patch)])

    rep_map = _repaired_map_from_metrics(
        {
            "patch_frame_audit": {
                "items": [
                    {
                        "patch_path": str(raw_patch),
                        "repaired": True,
                        "repaired_path": str(rep_patch),
                    }
                ]
            }
        }
    )
    co = _colocate_zb_deliverable(job, master, target_res="native", repaired_map=rep_map)
    final_out = Path(co["colocated_output"])
    patch_dir = media_dir / "补丁"

    # Final deliverable sits directly in master's directory
    assert final_out.is_file()
    assert final_out.parent == media_dir
    assert re.match(r"^ZB_\d{8}_16镜_V01\.mp4$", final_out.name)

    # Zero patch files scattered in master's root directory
    root_mp4_names = {p.name for p in media_dir.glob("*.mp4")}
    assert not any("补丁" in name for name in root_mp4_names)

    # Both raw patch and DIS-repaired patch sit inside `补丁/` subfolder
    assert patch_dir.is_dir()
    sub_files = sorted(p.name for p in patch_dir.glob("*.mp4"))
    assert len(sub_files) == 2
    assert any("_补丁01_V01.mp4" in n for n in sub_files)
    assert any("_补丁01_补帧修复_V01.mp4" in n for n in sub_files)

    # Second archive call deduplicates by SHA-256 instead of duplicating files
    co2 = _colocate_zb_deliverable(job, master, target_res="native", repaired_map=rep_map)
    sub_files_after = sorted(p.name for p in patch_dir.glob("*.mp4"))
    assert sub_files_after == sub_files
    assert co2["patch_dir"] == str(patch_dir)
