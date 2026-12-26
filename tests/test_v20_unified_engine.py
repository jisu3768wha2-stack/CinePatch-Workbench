"""PatchHub v2.0 unified single-engine tests: YuNet, advisor, Beat-Lock, multi-singer, and doctor."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import wave

import av
import cv2
import numpy as np
import pytest

from core.media_probe import probe_media
from core.xiufu_modules import _shim, facedet
from patch_hub import __version__
from patch_hub.config import Settings
from patch_hub.core import beat_lock, face_tracker, mv_compositor, patch_advisor
from patch_hub.core.compose_engine import ComposeEngineRunner, UnifiedComposeEngine
from patch_hub.integrations.huohu_client import HumanActionRequired
from patch_hub.models import JobStatus, PatchMode, RoiRect, ShotDiagnosis
from patch_hub.pipeline import PatchPipeline


def _make_beat_wav(path: Path, duration_sec: float = 2.0, sr: int = 22050, beat_times: tuple[float, ...] = (0.4, 0.9, 1.4)) -> Path:
    n_samples = int(duration_sec * sr)
    sig = np.zeros(n_samples, dtype=np.float32)
    for bt in beat_times:
        start = int(bt * sr)
        length = min(int(0.08 * sr), max(0, n_samples - start))
        if length <= 0:
            continue
        t = np.arange(length, dtype=np.float32) / float(sr)
        # Sharp percussive kick transient
        sig[start : start + length] += np.sin(2.0 * math.pi * 110.0 * t) * np.exp(-38.0 * t)
    pcm = np.clip(sig * 32000.0, -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_synthetic_video(path: Path, width: int = 320, height: int = 180, frames: int = 24, fps: int = 24) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(frames):
            bgr = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
            # Subtle moving warm skin-colored head oval for fallback detection + pan checks
            cx = int(width * 0.5 + 3.0 * math.sin(i * 0.35))
            cy = int(height * 0.42)
            cv2.ellipse(bgr, (cx, cy), (26, 32), 0, 0, 360, (145, 175, 220), -1)
            cv2.circle(bgr, (cx - 10, cy - 8), 3, (25, 25, 30), -1)
            cv2.circle(bgr, (cx + 10, cy - 8), 3, (25, 25, 30), -1)
            frm = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            for pkt in stream.encode(frm):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return path


def test_yunet_inprocess_tracker_and_backward_compat(tmp_path: Path) -> None:
    model_p = face_tracker.resolve_yunet_model_path()
    assert model_p is not None and model_p.is_file()
    tracker = face_tracker.get_face_tracker()
    assert tracker.has_yunet is True
    assert tracker.backend == "yunet_inprocess"

    # Synthetic solid/oval frame must never crash and returns 5-point landmarks via fallback
    blank = np.full((180, 320, 3), 20, dtype=np.uint8)
    dets_geo = tracker.detect_frame(blank, allow_skin_fallback=True, allow_geometric_fallback=True)
    assert len(dets_geo) == 1
    assert len(dets_geo[0].landmarks) == 5

    # Primary & multi-singer tracking work in-process without external subprocesses
    vid = _make_synthetic_video(tmp_path / "singer.mp4", frames=12, fps=24)
    ell, stats = mv_compositor.detect_face_ellipses_haar(
        vid, (0.0, 0.0, 1.0, 1.0), tmp_path, stride=2
    )
    assert len(ell) == 12
    assert stats["frames"] == 12
    assert stats["landmarks_available"] is True

    tracks, mt_stats = face_tracker.track_multi_singers(vid, stride=2)
    assert len(tracks) >= 1
    assert len(tracks[0].ellipses) == 12
    assert mt_stats["singer_count"] == len(tracks)

    # Shim & facedet point to unified in-process detector
    cmd = _shim.builtin_face_detector_command("face")
    assert Path(cmd[-2]).name == "_shim.py"
    assert facedet.status()["可用"] is True
    assert facedet.status()["backend"] == "yunet_inprocess"


def test_diagnose_shot_30fps_beats_and_three_tier_ladder(
    isolated_settings: Settings,
    tmp_path: Path,
) -> None:
    vid_30 = _make_synthetic_video(tmp_path / "shot_30.mp4", width=640, height=360, frames=45, fps=30)
    wav = _make_beat_wav(tmp_path / "kick.wav", duration_sec=1.6, beat_times=(0.35, 0.80, 1.25))

    pipe = PatchPipeline(settings=isolated_settings)
    diag = pipe.diagnose_shot(
        master_path=str(vid_30),
        roi={"x": 0.2, "y": 0.1, "w": 0.6, "h": 0.8, "normalized": True},
        prompt="把多余的手去掉",
        audio_source_path=str(wav),
    )
    assert isinstance(diag, ShotDiagnosis)
    assert diag.fps_24_decimate is True
    assert diag.target_width == 3840 and diag.target_height == 2160
    assert diag.target_res_label == "4k"
    assert diag.beat_lock_recommended is True
    assert diag.beat_count >= 2
    assert diag.recommended_copies == 1
    assert "清晰" in diag.recommended_prompt and "原音频" in diag.recommended_prompt
    assert len(diag.escalation_ladder) == 3
    assert [t.tier for t in diag.escalation_ladder] == [1, 2, 3]
    assert diag.escalation_ladder[1].keep_agent is True
    assert diag.escalation_ladder[2].mask_color_hex in {"#00FF00", "#000000"}

    # >4K resolution stays native
    w_nat, h_nat = mv_compositor.resolve_target_wh(6144, 3456, target_res="4k")
    assert (w_nat, h_nat) == (6144, 3456)


def test_beat_lock_onset_piecewise_map_and_24_to_30_pan_remap(tmp_path: Path) -> None:
    wav = _make_beat_wav(tmp_path / "beats.wav", duration_sec=2.0, beat_times=(0.4, 0.9, 1.4))
    env = beat_lock.extract_audio_onset_envelope(wav)
    assert env["has_audio"] is True
    assert env["beat_count"] >= 2
    assert env["beat_strength"] > 0.35

    fmap = beat_lock.compute_piecewise_beat_lock_map(
        n_patch_frames=48,
        patch_fps=24.0,
        n_target_frames=60,
        target_fps=30.0,
        motion_peaks_sec=[0.52, 1.02],
        beat_times_sec=[0.40, 0.90, 1.40],
        max_shift_sec=0.35,
    )
    assert len(fmap) == 60
    assert fmap[0] == 0 and fmap[-1] == 47
    assert all(fmap[i] <= fmap[i + 1] for i in range(len(fmap) - 1))
    # Peak at patch frame ~12 (0.52s) should snap toward target frame 12 (0.40s)
    assert abs(fmap[12] - 12) <= 2

    # 24fps -> 30fps pan-compensated frame remapping preserves target count
    patch_frames = [np.full((90, 160, 3), i * 10, dtype=np.uint8) for i in range(12)]
    master_frames = [np.full((90, 160, 3), 100, dtype=np.uint8) for _ in range(15)]
    remapped = beat_lock.remap_fps_with_pan_compensation(
        patch_frames, 24.0, 15, 30.0, master_frames=master_frames
    )
    assert len(remapped) == 15


def test_dog_mtf_detail_boost_and_multi_singer_10bit_output(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    base = np.full((120, 160, 3), 120, dtype=np.uint8)
    cv2.circle(base, (80, 60), 22, (180, 195, 220), -1)
    boosted = mv_compositor._dog_mtf_detail_boost(base, detail_boost=0.35)
    assert boosted.shape == base.shape and boosted.dtype == np.uint8
    assert not np.array_equal(base, boosted)

    master = _make_synthetic_video(tmp_path / "m_multi.mp4", width=320, height=180, frames=6, fps=24)
    patch = _make_synthetic_video(tmp_path / "p_multi.mp4", width=320, height=180, frames=6, fps=24)
    t_back = {i: [95.0, 80.0, 22.0, 26.0] for i in range(6)}
    t_front = {i: [220.0, 86.0, 30.0, 36.0] for i in range(6)}
    out_mp4 = tmp_path / "multi_out_native.mp4"

    stats = mv_compositor.composite_multi_singer_head_patches(
        master,
        patch,
        [t_front, t_back],
        out_mp4,
        target_res="native",
        detail_boost=0.25,
    )
    assert stats["ok"] is True
    assert stats["singer_count"] == 2
    # Back-to-front ordering places smaller `b` (26.0) before larger `b` (36.0)
    assert stats["singers_meta"][0]["depth_order_b"] < stats["singers_meta"][1]["depth_order_b"]
    assert out_mp4.is_file()
    info = probe_media(out_mp4)
    assert int(info["frames"]) == 6
    assert "hevc" in str(info["codec"]).lower()
    assert "10" in str(info["pix_fmt"])


def test_unified_compose_engine_alias_and_doctor(isolated_settings: Settings) -> None:
    assert issubclass(ComposeEngineRunner, UnifiedComposeEngine)
    pipe = PatchPipeline(settings=isolated_settings)
    doc = pipe.doctor()
    assert __version__ == "1.0.0"
    assert doc["engine_version"] == __version__
    assert doc["unified_engine"] is True
    assert doc["face_tracker"]["inprocess"] is True
    assert doc["face_tracker"]["backend"] == "yunet_inprocess"
    assert doc["face_tracker"]["sha256_match"] is True


def test_pipeline_generate_tier2_auto_escalation_and_human_pause(
    isolated_settings: Settings,
    make_test_mp4,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict] = []

    class _FakeHuohu:
        def __init__(self) -> None:
            self.attempt = 0

        def probe_local_http(self):
            return {"has_token": True, "browser_online": True, "status_payload": {"running": True}}

        def ensure_ready_accounts(self, platform: str):
            return [{"id": "a1", "enabled": True, "status": "ok", "credits": 100}]

        def submit_tasks(self, payload: dict):
            calls.append(payload)
            return {"batchId": f"b{len(calls)}", "taskIds": [f"t{len(calls)}"]}

        def poll_until_complete(self, **kwargs):
            self.attempt += 1
            if self.attempt == 1:
                return {"tasks": [{"status": "failed", "error": "as29s [5] content policy rejected"}]}
            return {"tasks": [{"status": "done", "files": []}]}

    monkeypatch.setattr("patch_hub.pipeline.time.sleep", lambda _s: None)
    master = make_test_mp4("esc.mp4", width=160, height=120, frames=12, fps=24)
    pipe = PatchPipeline(settings=isolated_settings, huohu_client=_FakeHuohu())
    job = pipe.create_job(
        master_path=str(master),
        patch_mode=PatchMode.CLEAN_LEAD_BLUR,
        roi=RoiRect(x=0.3, y=0.3, w=0.4, h=0.4, normalized=True),
        confirm_before_generate=False,
    )
    job = pipe.prepare(job.job_id)
    done = pipe.generate(job.job_id, auto_confirm=True, copies=1)
    assert done.status == JobStatus.DOWNLOADED
    assert len(calls) == 2
    assert calls[0].get("keepAgent") in (None, False)
    assert calls[1].get("keepAgent") is True
    assert calls[1].get("copies", 1) == 1
    assert any("Tier 2 auto-escalation" in n for n in done.notes)

    # HumanActionRequired still pauses immediately with zero retry
    class _OfflineHuohu(_FakeHuohu):
        def probe_local_http(self):
            return {"has_token": False, "browser_online": False, "error": "offline"}

    pipe2 = PatchPipeline(settings=isolated_settings, huohu_client=_OfflineHuohu())
    job2 = pipe2.create_job(master_path=str(master), patch_mode=PatchMode.CLEAN_LEAD_BLUR)
    paused = pipe2.generate(job2.job_id, auto_confirm=True)
    assert paused.status == JobStatus.PAUSED_HUMAN_ACTION
