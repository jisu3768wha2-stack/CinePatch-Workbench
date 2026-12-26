"""Pre-compose patch frame integrity guard & bidirectional DIS optical-flow repair.

Detects:
  1. Missing / truncated frames (`actual_frames < expected_frames`)
  2. PTS timestamp gaps (dropped intermediate frames where `dt > 1.45 / nominal_fps`)
  3. Frozen + jump glitches (`diff(k-1, k) < 0.25` and `diff(k, k+1) > max(2.5, 2.2 * local_median)`)

Repairs unhealthy patches using bidirectional `cv2.DISOpticalFlow` with forward-backward
consistency occlusion weighting and cubic `cv2.remap`, outputting a high-bitrate CFR MP4
(`qp=10`/`crf=10`, original audio preserved) under `projects/<job_id>/patches_repaired/`.
Healthy patches pass through untouched with zero re-encoding.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import av
import cv2
import numpy as np

from core.media_probe import probe_media, require_ffmpeg_bin
from patch_hub.config import Settings
from patch_hub.models import (
    JobRecord,
    PatchFrameAuditItem,
    PatchFrameAuditReport,
    PrepResult,
)


def _subproc_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def _decode_video_frames_and_pts(
    video_path: str | Path,
) -> tuple[list[np.ndarray], list[float], float, bool]:
    """Decode all BGR frames, float PTS timestamps (seconds), nominal fps, and audio presence."""
    frames: list[np.ndarray] = []
    pts_sec: list[float] = []
    nominal_fps = 24.0
    has_audio = False
    with av.open(str(video_path)) as c:
        has_audio = bool(c.streams.audio)
        if not c.streams.video:
            return [], [], nominal_fps, has_audio
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        tb = float(vs.time_base) if vs.time_base is not None else 0.0
        rate = vs.average_rate or vs.guessed_rate
        if rate is not None and float(rate) > 0:
            nominal_fps = float(rate)
        for frm in c.decode(vs):
            frames.append(frm.to_ndarray(format="bgr24"))
            if frm.pts is not None and tb > 0:
                pts_sec.append(float(frm.pts) * tb)
            elif frm.time is not None:
                pts_sec.append(float(frm.time))
            else:
                pts_sec.append(len(pts_sec) / max(nominal_fps, 1e-6))
    return frames, pts_sec, nominal_fps, has_audio


def _infer_nominal_fps(pts_sec: list[float], header_fps: float, expected_fps: float | None) -> float:
    if expected_fps is not None and expected_fps > 0:
        return float(expected_fps)
    if len(pts_sec) >= 3:
        diffs = np.diff(np.asarray(pts_sec, dtype=np.float64))
        pos = diffs[diffs > 1e-4]
        if pos.size > 0:
            # 25th percentile resists occasional dropped-frame holes better than mean
            med_dt = float(np.percentile(pos, 25))
            if 1.0 / 240.0 <= med_dt <= 1.0:
                est = 1.0 / med_dt
                # Snap close standard rates
                for std in (23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0):
                    if abs(est - std) <= 0.6:
                        return std
                return est
    return float(header_fps) if header_fps > 0 else 24.0


def _detect_pts_gaps(pts_sec: list[float], nominal_fps: float) -> list[dict[str, Any]]:
    """Detect dropped intermediate frames via PTS deltas (`dt > 1.45 / nominal_fps`)."""
    gaps: list[dict[str, Any]] = []
    if len(pts_sec) < 2 or nominal_fps <= 0:
        return gaps
    frame_dt = 1.0 / float(nominal_fps)
    thresh = 1.45 * frame_dt
    for i in range(len(pts_sec) - 1):
        dt = float(pts_sec[i + 1] - pts_sec[i])
        if dt > thresh:
            est_missing = int(round(dt / frame_dt)) - 1
            est_missing = max(1, min(12, est_missing))
            gaps.append(
                {
                    "after_frame": int(i),
                    "before_frame": int(i + 1),
                    "dt_sec": round(dt, 5),
                    "missing_count": est_missing,
                }
            )
    return gaps


def _compute_frame_diffs(frames: list[np.ndarray]) -> np.ndarray:
    """Compute mean absolute grayscale frame difference on downscaled thumbnails for speed."""
    n = len(frames)
    if n < 2:
        return np.zeros(0, dtype=np.float32)
    thumbs: list[np.ndarray] = []
    for fr in frames:
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
        if max(g.shape[:2]) > 320:
            sc = 320.0 / float(max(g.shape[:2]))
            g = cv2.resize(g, (max(8, int(g.shape[1] * sc)), max(8, int(g.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        thumbs.append(g.astype(np.float32))
    diffs = np.empty(n - 1, dtype=np.float32)
    for i in range(n - 1):
        diffs[i] = float(np.mean(np.abs(thumbs[i + 1] - thumbs[i])))
    return diffs


def _detect_frozen_jumps(frames: list[np.ndarray]) -> list[int]:
    """Detect frozen frames followed by sudden jump (`diff(k-1,k) < 0.25` and `diff(k,k+1) > max(2.5, 2.2*local_med)`)."""
    diffs = _compute_frame_diffs(frames)
    n_d = len(diffs)
    if n_d < 2:
        return []
    frozen: list[int] = []
    for k in range(1, n_d):
        d_prev = float(diffs[k - 1])
        d_next = float(diffs[k])
        # Local window excluding the candidate pair's extreme values
        lo = max(0, k - 6)
        hi = min(n_d, k + 7)
        win = diffs[lo:hi]
        pos = win[win >= 0.25]
        local_med = float(np.median(pos)) if pos.size > 0 else float(np.median(win))
        jump_thr = max(2.5, 2.2 * local_med)
        if d_prev < 0.25 and d_next > jump_thr:
            frozen.append(int(k))
    return frozen


def inspect_patch_frames(
    patch_path: str | Path,
    *,
    expected_frames: int | None = None,
    expected_fps: float | None = None,
) -> PatchFrameAuditItem:
    """Inspect a patch video for missing frames, PTS drop gaps, and frozen+jump glitches."""
    t0 = time.perf_counter()
    p = Path(patch_path)
    if not p.is_file():
        return PatchFrameAuditItem(
            patch_path=str(p),
            effective_path=str(p),
            status="error",
            warnings=[f"Patch file not found: {p}"],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    frames, pts_sec, header_fps, has_audio = _decode_video_frames_and_pts(p)
    actual_frames = len(frames)
    nominal_fps = _infer_nominal_fps(pts_sec, header_fps, expected_fps)
    exp_fps = float(expected_fps) if (expected_fps is not None and expected_fps > 0) else nominal_fps
    exp_frames = int(expected_frames) if (expected_frames is not None and expected_frames > 0) else actual_frames

    missing_frames = max(0, exp_frames - actual_frames)
    pts_gaps = _detect_pts_gaps(pts_sec, nominal_fps)
    frozen_jumps = _detect_frozen_jumps(frames)
    warnings: list[str] = []
    if missing_frames > 0 and exp_frames > 0 and (missing_frames / float(exp_frames)) > 0.45:
        warnings.append(
            f"缺帧比例过高（{missing_frames}/{exp_frames}，>{45}%），已尽力光流补齐，强烈建议重抽补丁。"
        )
    if not frames:
        warnings.append("未能解码到任何视频帧。")

    status = "ok"
    if not frames:
        status = "error"
    elif missing_frames > 0 or pts_gaps or frozen_jumps:
        status = "warning"

    return PatchFrameAuditItem(
        patch_path=str(p),
        effective_path=str(p),
        repaired=False,
        repaired_path=None,
        actual_frames=actual_frames,
        expected_frames=exp_frames,
        actual_fps=round(nominal_fps, 4),
        expected_fps=round(exp_fps, 4),
        has_audio=has_audio,
        missing_frames=missing_frames,
        pts_gaps=pts_gaps,
        frozen_jumps=frozen_jumps,
        interpolated_frames=0,
        status=status,  # type: ignore[arg-type]
        warnings=warnings,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def interpolate_frame_dis(
    bgr0: np.ndarray,
    bgr1: np.ndarray,
    t: float,
) -> np.ndarray:
    """Synthesize a crisp intermediate BGR frame at `t in [0, 1]` via bidirectional DIS optical flow."""
    alpha = float(np.clip(t, 0.0, 1.0))
    if alpha <= 1e-4:
        return bgr0.copy()
    if alpha >= 1.0 - 1e-4:
        return bgr1.copy()

    h, w = bgr0.shape[:2]
    if bgr1.shape[0] != h or bgr1.shape[1] != w:
        bgr1 = cv2.resize(bgr1, (w, h), interpolation=cv2.INTER_CUBIC)

    g0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2GRAY)
    try:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow_01 = dis.calc(g0, g1, None).astype(np.float32)
        flow_10 = dis.calc(g1, g0, None).astype(np.float32)
    except Exception:
        # Ultra-safe linear blend fallback if frame is too tiny for DIS pyramid
        return np.clip(
            np.round(bgr0.astype(np.float32) * (1.0 - alpha) + bgr1.astype(np.float32) * alpha),
            0,
            255,
        ).astype(np.uint8)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Warp coordinates for intermediate time `alpha`
    map0_x = xx - alpha * flow_01[:, :, 0]
    map0_y = yy - alpha * flow_01[:, :, 1]
    map1_x = xx - (1.0 - alpha) * flow_10[:, :, 0]
    map1_y = yy - (1.0 - alpha) * flow_10[:, :, 1]

    w0 = cv2.remap(bgr0, map0_x, map0_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    w1 = cv2.remap(bgr1, map1_x, map1_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    # Forward-backward consistency check & anti-noodle reliability gating (#267 / v2.1.0)
    fb_01_x = cv2.remap(flow_10[:, :, 0], xx + flow_01[:, :, 0], yy + flow_01[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_01_y = cv2.remap(flow_10[:, :, 1], xx + flow_01[:, :, 0], yy + flow_01[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    err_01 = np.sqrt((flow_01[:, :, 0] + fb_01_x) ** 2 + (flow_01[:, :, 1] + fb_01_y) ** 2)

    fb_10_x = cv2.remap(flow_01[:, :, 0], xx + flow_10[:, :, 0], yy + flow_10[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_10_y = cv2.remap(flow_01[:, :, 1], xx + flow_10[:, :, 0], yy + flow_10[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    err_10 = np.sqrt((flow_10[:, :, 0] + fb_10_x) ** 2 + (flow_10[:, :, 1] + fb_10_y) ** 2)

    min_fb = np.minimum(err_01, err_10)
    mag = np.maximum(
        np.hypot(flow_01[:, :, 0], flow_01[:, :, 1]),
        np.hypot(flow_10[:, :, 0], flow_10[:, :, 1]),
    )
    dx_f = np.maximum(
        np.abs(flow_01[:, 1:, 0] - flow_01[:, :-1, 0]),
        np.abs(flow_01[:, 1:, 1] - flow_01[:, :-1, 1]),
    )
    dy_f = np.maximum(
        np.abs(flow_01[1:, :, 0] - flow_01[:-1, :, 0]),
        np.abs(flow_01[1:, :, 1] - flow_01[:-1, :, 1]),
    )
    fg = np.zeros((h, w), dtype=np.float32)
    fg[:, :-1] = np.maximum(fg[:, :-1], dx_f)
    fg[:-1, :] = np.maximum(fg[:-1, :], dy_f)

    max_channel_diff = np.max(np.abs(bgr0.astype(np.float32) - bgr1.astype(np.float32)), axis=2)
    unrel = (
        (min_fb > 1.4)
        | (mag > 16.0)
        | (fg > 0.42)
        | ((max_channel_diff > 20.0) & (min_fb > 0.90))
    )

    u_u8 = unrel.astype(np.uint8) * 255
    if np.any(u_u8):
        u_u8 = cv2.morphologyEx(
            u_u8,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        )
        u_u8 = cv2.dilate(
            u_u8,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
        )
        u_mask: np.ndarray | None = np.clip(
            cv2.GaussianBlur(u_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=4.5, sigmaY=4.5),
            0.0,
            1.0,
        )
    else:
        u_mask = None

    # Exponential photometric-coupled occlusion weights (eliminates 0.25/0.25 cancellation ghosting)
    photo = np.mean(np.abs(w0 - w1), axis=2) / 255.0
    pen0 = np.clip(np.exp(-err_01 * (0.30 + 2.5 * photo)), 0.02, 1.0)
    pen1 = np.clip(np.exp(-err_10 * (0.30 + 2.5 * photo)), 0.02, 1.0)
    wt0 = cv2.GaussianBlur(((1.0 - alpha) * pen0).astype(np.float32), (0, 0), 1.0) + 1e-5
    wt1 = cv2.GaussianBlur((alpha * pen1).astype(np.float32), (0, 0), 1.0) + 1e-5
    norm = np.maximum(wt0 + wt1, 1e-5)

    vfi_ok = (w0 * wt0[:, :, None] + w1 * wt1[:, :, None]) / norm[:, :, None]
    if u_mask is not None:
        fallback = (bgr0 if alpha < 0.5 else bgr1).astype(np.float32)
        blended = vfi_ok * (1.0 - u_mask[:, :, None]) + fallback * u_mask[:, :, None]
    else:
        blended = vfi_ok
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def _fps_to_str(fps: float) -> str:
    if abs(fps - 23.976) < 0.03:
        return "24000/1001"
    if abs(fps - 29.97) < 0.03:
        return "30000/1001"
    if abs(fps - 59.94) < 0.03:
        return "60000/1001"
    rounded = int(round(fps))
    if abs(fps - rounded) < 0.02 and rounded > 0:
        return f"{rounded}/1"
    return f"{fps:.4f}"


_REPAIR_CFR_ENC_CACHE: dict[str, str] = {}
_REPAIR_CFR_FALLBACK_CHAIN: tuple[str, ...] = (
    "h264_nvenc",
    "h264_videotoolbox",
    "libx264",
    "libopenh264",
    "mpeg4",
)


def _detect_repaired_cfr_encoder(ffmpeg: str) -> str:
    """Probe CFR repair encoder chain across Windows, macOS Apple Silicon, and LGPL-only FFmpeg."""
    cached = _REPAIR_CFR_ENC_CACHE.get(ffmpeg)
    if cached:
        return cached

    avail_txt = ""
    try:
        r_enc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            timeout=6,
            creationflags=_subproc_flags(),
        )
        avail_txt = r_enc.stdout.decode("utf-8", "replace")
    except Exception:
        avail_txt = ""

    chosen = "mpeg4"
    for cand in _REPAIR_CFR_FALLBACK_CHAIN:
        if avail_txt and cand not in avail_txt:
            continue
        extra = ["-allow_sw", "1"] if cand == "h264_videotoolbox" else []
        try:
            r = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=256x256:r=24",
                    "-frames:v",
                    "1",
                    "-c:v",
                    cand,
                    *extra,
                    "-pix_fmt",
                    "yuv420p",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                timeout=6,
                creationflags=_subproc_flags(),
            )
            if r.returncode == 0:
                chosen = cand
                break
        except Exception:
            continue

    _REPAIR_CFR_ENC_CACHE[ffmpeg] = chosen
    return chosen


def _encode_repaired_cfr_mp4(
    frames: list[np.ndarray],
    fps: float,
    out_path: Path,
    audio_source: str | Path | None,
    has_audio: bool,
) -> Path:
    """Encode repaired CFR frames to high-bitrate MP4 (`qp=10`/`crf=10`, original audio preserved)."""
    ffmpeg = require_ffmpeg_bin()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".tmp_{out_path.name}")
    h, w = frames[0].shape[:2]
    ew = max(2, w & ~1)
    eh = max(2, h & ~1)
    fps_str = _fps_to_str(fps)

    enc = _detect_repaired_cfr_encoder(ffmpeg)

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{ew}x{eh}",
        "-r",
        fps_str,
        "-i",
        "-",
    ]
    if has_audio and audio_source and Path(audio_source).is_file():
        cmd += [
            "-i",
            str(audio_source),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:a",
            "aac",
            "-b:a",
            "320k",
            "-ar",
            "48000",
            "-ac",
            "2",
        ]
    else:
        cmd += ["-map", "0:v:0"]

    if enc == "h264_nvenc":
        cmd += ["-c:v", "h264_nvenc", "-preset", "p7", "-rc", "constqp", "-qp", "10", "-pix_fmt", "yuv420p"]
    elif enc == "h264_videotoolbox":
        cmd += ["-c:v", "h264_videotoolbox", "-allow_sw", "1", "-q:v", "85", "-pix_fmt", "yuv420p"]
    elif enc == "libx264":
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "10", "-pix_fmt", "yuv420p"]
    elif enc == "libopenh264":
        cmd += ["-c:v", "libopenh264", "-b:v", "24M", "-maxrate", "30M", "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", "mpeg4", "-qscale:v", "2", "-pix_fmt", "yuv420p"]

    cmd += ["-r", fps_str, "-movflags", "+faststart", str(tmp_path)]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_subproc_flags(),
    )
    try:
        assert proc.stdin is not None
        for fr in frames:
            if fr.shape[1] != ew or fr.shape[0] != eh:
                fr = fr[:eh, :ew]
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
        proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg repair encode failed ({out_path.name}): {err.decode('utf-8', 'replace')}")
        tmp_path.replace(out_path)
    except Exception:
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def _resample_global_dis(frames: list[np.ndarray], target_count: int) -> list[np.ndarray]:
    """Monotone global bidirectional DIS optical-flow resampling from `len(frames)` to `target_count`."""
    src_n = len(frames)
    dst_n = max(1, int(target_count))
    if src_n == dst_n:
        return list(frames)
    if src_n == 1:
        return [frames[0].copy() for _ in range(dst_n)]
    out: list[np.ndarray] = []
    for k in range(dst_n):
        pos = (k * (src_n - 1)) / float(max(1, dst_n - 1))
        i0 = int(np.floor(pos))
        i1 = min(src_n - 1, i0 + 1)
        frac = float(pos - i0)
        if i0 == i1 or frac <= 1e-4:
            out.append(frames[i0].copy())
        else:
            out.append(interpolate_frame_dis(frames[i0], frames[i1], frac))
    return out


def _tail_damped_pad_dis(frames: list[np.ndarray], add_count: int) -> list[np.ndarray]:
    """Pad `add_count` trailing frames using damped forward motion anchored on the last two frames."""
    if add_count <= 0 or not frames:
        return list(frames)
    out = list(frames)
    if len(frames) == 1:
        out.extend(frames[0].copy() for _ in range(add_count))
        return out
    prev_fr = frames[-2]
    last_fr = frames[-1]
    h, w = last_fr.shape[:2]
    g0 = cv2.cvtColor(prev_fr, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(last_fr, cv2.COLOR_BGR2GRAY)
    try:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow = dis.calc(g0, g1, None).astype(np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cum_scale = 0.0
        for step in range(add_count):
            # Exponential damping avoids runaway warp distortion
            cum_scale += 0.65 * (0.55 ** step)
            mx = xx - cum_scale * flow[:, :, 0]
            my = yy - cum_scale * flow[:, :, 1]
            warped = cv2.remap(last_fr, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            out.append(warped)
    except Exception:
        out.extend(last_fr.copy() for _ in range(add_count))
    return out


def audit_and_repair_patch(
    patch_path: str | Path,
    *,
    expected_frames: int | None = None,
    expected_fps: float | None = None,
    auto_interpolate: bool = True,
    repaired_dir: str | Path | None = None,
) -> PatchFrameAuditItem:
    """Audit a single patch video and repair PTS holes, frozen jumps, and missing frames via DIS flow."""
    t0 = time.perf_counter()
    p = Path(patch_path)
    audit = inspect_patch_frames(p, expected_frames=expected_frames, expected_fps=expected_fps)
    if audit.status == "error":
        return audit
    needs_repair = bool(audit.missing_frames > 0 or audit.pts_gaps or audit.frozen_jumps)
    if not needs_repair or not auto_interpolate:
        audit.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return audit

    frames, pts_sec, header_fps, has_audio = _decode_video_frames_and_pts(p)
    if not frames:
        audit.status = "error"
        audit.warnings.append("Repair aborted: empty frame sequence.")
        audit.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return audit

    nominal_fps = _infer_nominal_fps(pts_sec, header_fps, expected_fps)
    exp_fps = float(expected_fps) if (expected_fps is not None and expected_fps > 0) else nominal_fps
    exp_frames = int(expected_frames) if (expected_frames is not None and expected_frames > 0) else len(frames)

    interpolated_count = 0
    work_frames = [fr.copy() for fr in frames]

    # Step 1: Replace frozen+jump frames with crisp DIS midpoint between neighbors
    if audit.frozen_jumps:
        for k in audit.frozen_jumps:
            if 0 < k < len(work_frames) - 1:
                work_frames[k] = interpolate_frame_dis(work_frames[k - 1], work_frames[k + 1], 0.5)
                interpolated_count += 1

    # Step 2: Fill intermediate PTS drop holes with evenly spaced DIS frames
    if audit.pts_gaps:
        gap_map = {int(g["after_frame"]): int(g["missing_count"]) for g in audit.pts_gaps}
        filled: list[np.ndarray] = []
        for idx, fr in enumerate(work_frames):
            filled.append(fr)
            n_miss = gap_map.get(idx, 0)
            if n_miss > 0 and idx + 1 < len(work_frames):
                nxt = work_frames[idx + 1]
                for s in range(1, n_miss + 1):
                    t_mid = s / float(n_miss + 1)
                    filled.append(interpolate_frame_dis(fr, nxt, t_mid))
                    interpolated_count += 1
        work_frames = filled

    # Step 3: Resolve remaining shortfall to `expected_frames`
    if len(work_frames) < exp_frames:
        remain = exp_frames - len(work_frames)
        only_tail_truncated = has_audio and not audit.pts_gaps and not audit.frozen_jumps and remain <= max(4, int(exp_frames * 0.25))
        if only_tail_truncated:
            work_frames = _tail_damped_pad_dis(work_frames, remain)
        else:
            work_frames = _resample_global_dis(work_frames, exp_frames)
        interpolated_count += remain
    elif len(work_frames) > exp_frames and audit.pts_gaps:
        # If PTS gap filling slightly overshot expected_frames (e.g. mixed VFR), trim gently or keep exact count
        work_frames = _resample_global_dis(work_frames, exp_frames)

    out_dir = Path(repaired_dir) if repaired_dir is not None else (p.parent / "patches_repaired")
    out_dir.mkdir(parents=True, exist_ok=True)
    repaired_path = out_dir / f"{p.stem}_dis_repaired.mp4"
    _encode_repaired_cfr_mp4(work_frames, exp_fps, repaired_path, p if has_audio else None, has_audio)

    audit.repaired = True
    audit.repaired_path = str(repaired_path)
    audit.effective_path = str(repaired_path)
    audit.interpolated_frames = interpolated_count
    audit.status = "repaired"
    audit.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return audit


def _expected_for_patch_index(
    idx: int,
    job: JobRecord,
    prep: PrepResult | None,
    master_info: dict[str, Any],
) -> tuple[int | None, float | None]:
    """Infer `(expected_frames, expected_fps)` for patch `idx` from prep segments or master metadata."""
    master_frames = int(master_info.get("frames") or 0)
    master_fps = float(master_info.get("fps") or 24.0)
    decimate_24 = bool(job.fps_24_decimate and master_fps > 25.0)
    exp_fps = 24.0 if decimate_24 else master_fps

    if prep is not None and prep.segments and idx < len(prep.segments):
        seg = prep.segments[idx]
        seg_meta = seg.metadata or {}
        if seg_meta.get("decimated_24fps"):
            exp_fps = 24.0
        if isinstance(seg_meta.get("frame_count"), (int, float)) and int(seg_meta["frame_count"]) > 0:
            raw_cnt = int(seg_meta["frame_count"])
            if seg_meta.get("decimated_24fps") and master_fps > 25.0:
                return int(round(raw_cnt * (24.0 / master_fps))), exp_fps
            return raw_cnt, exp_fps
        if seg.end_frame >= seg.start_frame and seg.end_frame > 0:
            raw_cnt = int(seg.end_frame - seg.start_frame + 1)
            if decimate_24 and master_fps > 25.0:
                return int(round(raw_cnt * (24.0 / master_fps))), exp_fps
            return raw_cnt, exp_fps

    if len(job.patch_files) == 1 and master_frames > 0:
        if decimate_24 and master_fps > 25.0:
            return int(round(master_frames * (24.0 / master_fps))), 24.0
        return master_frames, master_fps

    return None, exp_fps


def ensure_job_patches_integrity(
    job: JobRecord,
    settings: Settings,
    *,
    prep: PrepResult | None = None,
    auto_interpolate: bool | None = None,
) -> tuple[list[str], PatchFrameAuditReport]:
    """Audit and optionally repair all `job.patch_files` before composition."""
    eff_auto = job.auto_interpolate_patches if auto_interpolate is None else bool(auto_interpolate)
    repaired_dir = settings.resolved_projects_root / job.job_id / "patches_repaired"

    try:
        master_info = job.media_info or probe_media(job.master_path)
    except Exception:
        master_info = {"frames": 0, "fps": 24.0}

    eff_prep = prep if prep is not None else job.prep_result
    items: list[PatchFrameAuditItem] = []
    effective_paths: list[str] = []
    warnings: list[str] = []

    for idx, p_path in enumerate(job.patch_files):
        exp_frames, exp_fps = _expected_for_patch_index(idx, job, eff_prep, master_info)
        item = audit_and_repair_patch(
            p_path,
            expected_frames=exp_frames,
            expected_fps=exp_fps,
            auto_interpolate=eff_auto,
            repaired_dir=repaired_dir,
        )
        items.append(item)
        effective_paths.append(item.effective_path)
        for w in item.warnings:
            warnings.append(f"[{Path(p_path).name}] {w}")

    total_missing = sum(it.missing_frames for it in items)
    total_gaps = sum(len(it.pts_gaps) for it in items)
    total_frozen = sum(len(it.frozen_jumps) for it in items)
    total_interp = sum(it.interpolated_frames for it in items)
    repaired_any = any(it.repaired for it in items)
    ok = all(it.status in {"ok", "repaired"} for it in items)

    report = PatchFrameAuditReport(
        job_id=job.job_id,
        auto_interpolate=eff_auto,
        ok=ok,
        repaired_any=repaired_any,
        total_patches=len(items),
        total_missing_frames=total_missing,
        total_pts_gaps=total_gaps,
        total_frozen_jumps=total_frozen,
        total_interpolated_frames=total_interp,
        warnings=warnings,
        items=items,
    )
    return effective_paths, report
