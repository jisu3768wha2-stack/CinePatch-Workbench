"""Preparation engine (`green_box`, `black_box`, `custom_box`, `green_face`, `head_blur_depth`, `smart_seg`, `effect_only`).

Produces dual-channel outputs:
  - Channel A: `prep/keyframes/` (clean + prepared PNG stills)
  - Channel B: `prep/segments/` (H.264 MP4 segments with aligned audio)
  - `prep/prep_manifest.json`
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import av
import cv2
import numpy as np

from core.media_probe import (
    probe_media,
    require_ffmpeg_bin,
    write_image_unicode,
)
from core.xiufu_modules import boxes, depth as xiufu_depth, face as xiufu_face, platforms
from patch_hub.bootstrap import bootstrap
from patch_hub.config import Settings
from patch_hub.models import (
    JobRecord,
    PatchMode,
    PrepResult,
    PrepSegment,
    RoiKeyframe,
    RoiRect,
)

bootstrap()


def _subproc_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def _even_clamp_rect(
    x: float,
    y: float,
    w: float,
    h: float,
    width: int,
    height: int,
    *,
    normalized: bool,
) -> list[int]:
    if normalized:
        px = x * width
        py = y * height
        pw = w * width
        ph = h * height
    else:
        px, py, pw, ph = x, y, w, h

    x0 = max(0, min((width - 2) & ~1, int(round(px)) & ~1))
    y0 = max(0, min((height - 2) & ~1, int(round(py)) & ~1))
    max_w = max(2, (width - x0) & ~1)
    max_h = max(2, (height - y0) & ~1)
    ew = max(2, min(max_w, int(round(pw)) & ~1))
    eh = max(2, min(max_h, int(round(ph)) & ~1))
    return [x0, y0, ew, eh]


def _resolve_job_box_px(job: JobRecord, width: int, height: int) -> list[int] | None:
    if job.roi is not None:
        return _even_clamp_rect(
            job.roi.x,
            job.roi.y,
            job.roi.w,
            job.roi.h,
            width,
            height,
            normalized=job.roi.normalized,
        )
    if job.roi_keyframes:
        kf = sorted(job.roi_keyframes, key=lambda k: k.frame)[0]
        return _even_clamp_rect(
            kf.x,
            kf.y,
            kf.w,
            kf.h,
            width,
            height,
            normalized=kf.normalized,
        )
    return None


def _default_center_box_px(width: int, height: int) -> list[int]:
    bw = max(16, (width // 4) & ~1)
    bh = max(16, (height // 4) & ~1)
    bx = max(0, ((width - bw) // 2) & ~1)
    by = max(0, ((height - bh) // 2) & ~1)
    return [bx, by, bw, bh]


def _build_xiufu_block(job: JobRecord, width: int, height: int) -> dict[str, Any]:
    if job.roi_keyframes:
        kfs = []
        for kf in sorted(job.roi_keyframes, key=lambda k: k.frame):
            rect = _even_clamp_rect(
                kf.x,
                kf.y,
                kf.w,
                kf.h,
                width,
                height,
                normalized=kf.normalized,
            )
            kfs.append({"帧": int(kf.frame), "框": rect})
        return {"关键帧": kfs}

    box_px = _resolve_job_box_px(job, width, height) or _default_center_box_px(
        width, height
    )
    return {"关键帧": [{"帧": None, "框": box_px}]}


def _map_seg_platform(target_platform: str | None) -> str:
    raw = (target_platform or "Flow").strip()
    low = raw.lower()
    if low in {"flow", "flow_video"}:
        return "Flow"
    if low in {"h3", "minimax", "minimax_h3"}:
        return "H3"
    if low in {"seedance2.5", "seedance 2.5", "sd2.5", "dreamina"}:
        return "Seedance2.5"
    return "H3"


def _compute_segments_plan(
    job: JobRecord,
    total_frames: int,
    fps_str: str,
) -> list[list[int]]:
    if job.patch_mode == PatchMode.EFFECT_ONLY:
        return [[0, total_frames]]

    ss = job.smart_seg
    seg_plat = _map_seg_platform(ss.seg_platform if ss and ss.seg_platform else job.target_platform)
    max_sec = ss.max_sec if ss is not None else None
    cuts = ss.cuts if ss is not None else None

    if ss is not None and ss.overlap_sec is not None and cuts is None:
        # Honor custom overlap_sec alongside either custom max_sec or platform default
        ms = platforms.norm_max_sec(max_sec)
        spec_max = platforms.SPECS[platforms.name_of(seg_plat)]["最长"]
        limit = spec_max if ms is None else (None if ms == 0 else ms)
        if limit is None:
            return [[0, total_frames]]
        if total_frames > 0:
            F = platforms.fps_fraction(fps_str)
            L = max(2, math.floor(Fraction(str(limit)) * F))
            O = min(round(Fraction(str(ss.overlap_sec)) * F), max(0, L - 1))
            segs: list[list[int]] = []
            st = 0
            while True:
                en = min(st + L, total_frames)
                segs.append([st, en])
                if en >= total_frames:
                    return segs
                st = en - O

    return platforms.seg_plan(
        0,
        total_frames,
        fps_str,
        seg_plat,
        max_sec=max_sec,
        cuts=cuts,
    )


def _detect_face_ellipses(
    master_path: str | Path,
    width: int,
    height: int,
    total_frames: int,
    color_matrix: str,
    roi_px: list[int] | None,
    face_tracks_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run cross-platform `xiufu_modules.face` detection + trajectory linking."""
    matrix = color_matrix if color_matrix in {"bt709", "smpte170m", "bt470bg", "bt2020nc"} else "bt709"
    try:
        det = xiufu_face.detect(
            str(master_path),
            width,
            height,
            total_frames,
            matrix=matrix,
            say=lambda _msg: None,
            roi=roi_px,
        )
    except Exception:
        det = [[] for _ in range(total_frames)]

    tracks = xiufu_face.link(det, height)
    faces_cfg = {
        "椭圆": dict(xiufu_face.SIZES["标准"]),
        "人": xiufu_face.people_default(tracks),
    }
    model = xiufu_face.Model(faces_cfg, det, total_frames, width, height)
    table = xiufu_face.ells_table(model)
    summary = model.summary()

    # Fallback if detector found 0 faces on a synthetic clip while user provided an ROI
    if not table["椭圆"] and roi_px is not None:
        rx, ry, rw, rh = roi_px
        cx = rx + rw * 0.5
        cy = ry + rh * 0.5
        a = max(4.0, rw * 0.45)
        b = max(4.0, rh * 0.48)
        table["椭圆"] = {str(i): [[cx, cy, a, b]] for i in range(total_frames)}

    face_tracks_path.parent.mkdir(parents=True, exist_ok=True)
    face_tracks_path.write_text(
        json.dumps(
            {
                "width": width,
                "height": height,
                "frames": total_frames,
                "summary": summary,
                "ellipses": table["椭圆"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return table, summary


def _paint_box_bgr(
    frame_bgr: np.ndarray,
    rect: list[float],
    color_rgb: list[int],
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x0 = max(0, min(w, int(round(rect[0]))))
    y0 = max(0, min(h, int(round(rect[1]))))
    x1 = max(x0, min(w, int(round(rect[0] + rect[2]))))
    y1 = max(y0, min(h, int(round(rect[1] + rect[3]))))
    if x1 <= x0 or y1 <= y0:
        return frame_bgr
    out = frame_bgr.copy()
    bgr_col = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
    out[y0:y1, x0:x1] = bgr_col
    return out


def _paint_green_ellipses_bgr(
    frame_bgr: np.ndarray,
    ells: list[list[float]],
    width: int,
    height: int,
) -> np.ndarray:
    if not ells:
        return frame_bgr
    crop = xiufu_face.ells_box(ells, width, height)
    if crop is None:
        return frame_bgr
    x, y, cw, ch = crop
    alpha = xiufu_face.alpha(ells, x, y, cw, ch)
    out = frame_bgr.copy()
    roi = out[y : y + ch, x : x + cw].astype(np.float32)
    green = np.array([0.0, 255.0, 0.0], dtype=np.float32)[None, None, :]
    blended = roi * (1.0 - alpha[:, :, None]) + green * alpha[:, :, None]
    out[y : y + ch, x : x + cw] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out


def _paint_head_blur_bgr(
    frame_bgr: np.ndarray,
    ells: list[list[float]],
    width: int,
    height: int,
    blur_sigma: float,
    depth_frame_gray: np.ndarray | None = None,
) -> np.ndarray:
    sigma = max(1.0, float(blur_sigma) * (height / 1080.0))
    feather_sig = max(2.0, 12.0 * (height / 768.0))

    # Expand face ellipses to full-head coverage
    head_ells: list[list[float]] = []
    for cx, cy, a, b in ells:
        head_ells.append([cx, cy - 0.12 * a, a * 1.65, b * 1.55])

    mask = np.zeros((height, width), dtype=np.float32)
    if head_ells:
        crop = xiufu_face.ells_box(head_ells, width, height)
        if crop is not None:
            x, y, cw, ch = crop
            mask[y : y + ch, x : x + cw] = xiufu_face.alpha(head_ells, x, y, cw, ch)
    if mask.max() > 0.0:
        mask = cv2.GaussianBlur(mask, (0, 0), feather_sig)
        mask = np.clip(mask, 0.0, 1.0)

    blurred = cv2.GaussianBlur(frame_bgr, (0, 0), sigma).astype(np.float32)
    if depth_frame_gray is not None:
        bg = np.repeat(depth_frame_gray[:, :, None].astype(np.float32), 3, axis=2)
    else:
        bg = frame_bgr.astype(np.float32)

    comp = bg * (1.0 - mask[:, :, None]) + blurred * mask[:, :, None]
    return np.clip(np.round(comp), 0, 255).astype(np.uint8)


def _compute_depth_maps_u8(
    master_path: str | Path,
    width: int,
    height: int,
    total_frames: int,
    prep_dir: Path,
) -> tuple[np.ndarray, list[str]]:
    """Run locked Depth-Anything-V2-Small via `xiufu_modules.depth` and normalize."""
    depth_dir = prep_dir / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)
    raw_npy = depth_dir / "depth_raw.npy"

    def _iter_rgb():
        with av.open(str(master_path)) as c:
            vs = c.streams.video[0]
            vs.thread_type = "AUTO"
            for idx, frm in enumerate(c.decode(vs)):
                if idx >= total_frames:
                    break
                yield frm.to_ndarray(format="rgb24")

    xiufu_depth.infer(
        _iter_rgb(),
        width,
        height,
        total_frames,
        str(raw_npy),
        str(depth_dir),
        say=lambda _m: None,
        do_depth=True,
        allow_download=False,
    )

    raw_arr = np.load(str(raw_npy), mmap_mode="r", allow_pickle=False)
    dh, dw = raw_arr.shape[1], raw_arr.shape[2]
    upsampler = xiufu_depth.Upsampler(dh, dw, height, width)

    from scipy.ndimage import gaussian_filter1d

    lo_curve = np.array([np.percentile(raw_arr[i], 2.0) for i in range(total_frames)], dtype=np.float32)
    hi_curve = np.array([np.percentile(raw_arr[i], 92.0) for i in range(total_frames)], dtype=np.float32)
    lo_sm = gaussian_filter1d(lo_curve, sigma=15.0, mode="nearest")
    hi_sm = gaussian_filter1d(hi_curve, sigma=15.0, mode="nearest")

    out_u8 = np.empty((total_frames, height, width), dtype=np.uint8)
    for i in range(total_frames):
        up = upsampler(raw_arr[i])
        denom = max(float(hi_sm[i] - lo_sm[i]), 1e-4)
        norm = np.clip((up - lo_sm[i]) / denom, 0.0, 1.13) / 1.13
        out_u8[i] = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)

    depth_paths = [str(raw_npy)]
    for fi in sorted({0, total_frames // 2, max(0, total_frames - 1)}):
        p_png = write_image_unicode(depth_dir / f"depth_f{fi:05d}.png", out_u8[fi])
        depth_paths.append(str(p_png))
    return out_u8, depth_paths


def _paint_clean_lead_blur_bgr(
    frame_bgr: np.ndarray,
    fi: int,
    seg_start: int,
    seg_end: int,
    fps: float,
    box_px: list[int] | None,
    ells: list[list[float]],
    width: int,
    height: int,
    blur_sigma: float,
) -> np.ndarray:
    """Keep clean lead-in/out frames; apply smooth cosine-feathered optical blur inside middle action span."""
    seg_len = max(1, seg_end - seg_start)
    rel = fi - seg_start
    dur = seg_len / max(fps, 1e-6)
    lead_f = max(1, int(round(min(0.35, dur * 0.15) * fps)))
    tail_f = max(1, int(round(min(0.25, dur * 0.12) * fps)))
    ramp_f = max(1, int(round(min(0.15, dur * 0.10) * fps)))

    if seg_len <= lead_f + tail_f + 2:
        # Very short clip: blur smoothly peaking at the midpoint
        mid = (seg_len - 1) * 0.5
        t_weight = max(0.0, 1.0 - abs(rel - mid) / max(1.0, mid))
    elif rel < lead_f or rel >= seg_len - tail_f:
        return frame_bgr
    elif rel < lead_f + ramp_f:
        u = (rel - lead_f + 1) / float(ramp_f)
        t_weight = 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, u)))
    elif rel >= seg_len - tail_f - ramp_f:
        u = (seg_len - tail_f - rel) / float(ramp_f)
        t_weight = 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, u)))
    else:
        t_weight = 1.0

    if t_weight <= 1e-3:
        return frame_bgr

    mask = np.zeros((height, width), dtype=np.float32)
    if box_px is not None:
        rx, ry, rw, rh = box_px
        x0 = max(0, min(width - 1, int(rx)))
        y0 = max(0, min(height - 1, int(ry)))
        x1 = max(x0 + 1, min(width, int(rx + rw)))
        y1 = max(y0 + 1, min(height, int(ry + rh)))
        mask[y0:y1, x0:x1] = 1.0
        feather = max(6.0, min(rw, rh) * 0.12)
        mask = cv2.GaussianBlur(mask, (0, 0), feather)
    elif ells:
        head_ells = [[cx, cy - 0.10 * a, a * 1.70, b * 1.60] for cx, cy, a, b in ells]
        crop = xiufu_face.ells_box(head_ells, width, height)
        if crop is not None:
            x, y, cw, ch = crop
            mask[y : y + ch, x : x + cw] = xiufu_face.alpha(head_ells, x, y, cw, ch)
            mask = cv2.GaussianBlur(mask, (0, 0), max(4.0, 12.0 * (height / 768.0)))
    else:
        return frame_bgr

    alpha = np.clip(mask * float(t_weight), 0.0, 1.0)
    if alpha.max() <= 1e-3:
        return frame_bgr
    sigma = max(4.0, float(blur_sigma or 14.0) * (height / 720.0))
    blurred = cv2.GaussianBlur(frame_bgr, (0, 0), sigma).astype(np.float32)
    comp = frame_bgr.astype(np.float32) * (1.0 - alpha[:, :, None]) + blurred * alpha[:, :, None]
    return np.clip(np.round(comp), 0, 255).astype(np.uint8)


def _spawn_segment_encoder(
    ffmpeg: str,
    out_path: Path,
    width: int,
    height: int,
    fps_str: str,
    audio_source: str | Path | None,
    start_sec: float,
    duration_sec: float,
    has_audio: bool,
) -> tuple[subprocess.Popen[bytes], Path]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(f".tmp_{out_path.name}")
    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps_str),
        "-i",
        "-",
    ]
    if has_audio and audio_source is not None:
        if start_sec > 0.0:
            cmd += ["-ss", f"{start_sec:.6f}"]
        if duration_sec > 0.0:
            cmd += ["-t", f"{duration_sec:.6f}"]
        cmd += ["-i", str(audio_source)]

    cmd += ["-map", "0:v:0"]
    if has_audio and audio_source is not None:
        cmd += ["-map", "1:a:0?", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2"]
        if duration_sec > 0.0:
            cmd += ["-af", f"apad=whole_dur={duration_sec:.6f},atrim=0:{duration_sec:.6f}"]

    vf_str = (
        "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black,format=yuv420p"
        if (int(width) % 2 != 0 or int(height) % 2 != 0)
        else "format=yuv420p"
    )
    cmd += [
        "-vf",
        vf_str,
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(tmp_out),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=_subproc_flags(),
    )
    return proc, tmp_out


class PrepEngine:
    """Prepare Channel A (keyframes) and Channel B (MP4 segments) for generation."""

    @staticmethod
    def _crop_reference_image_16x9(
        ref_path: str | Path,
        out_png: Path,
        flowpatch_home: Path,
    ) -> Path:
        """Auto-crop a full-body/portrait reference image to a 16:9 1280x720 head-and-collar PNG."""
        raw = np.fromfile(str(ref_path), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode reference image: {ref_path}")
        H, W = img.shape[:2]
        _ = flowpatch_home  # retained for backward signature compatibility

        upper_h = min(H, int(H * 0.45)) if H > W * 1.25 else H
        arr: list[list[float]] = []
        try:
            from patch_hub.core.face_tracker import get_face_tracker

            tracker = get_face_tracker(extra_home=flowpatch_home)
            dets = tracker.detect_frame(
                img[:upper_h, :],
                allow_skin_fallback=True,
                allow_geometric_fallback=False,
            )
            arr = [[float(v) for v in d.bbox] for d in dets]
        except Exception:
            arr = []

        if arr:
            best = max(arr, key=lambda b: b[2] * b[3])
            fx, fy, fw, fh = [float(v) for v in best]
            cx = fx + fw * 0.5
            cy = fy + fh * 0.5
            crop_h = min(float(H), max(fh * 2.55, 420.0))
            crop_w = crop_h * (16.0 / 9.0)
            if crop_w > W:
                crop_w = float(W)
                crop_h = crop_w * (9.0 / 16.0)
            x0 = max(0, min(W - int(round(crop_w)), int(round(cx - crop_w * 0.5))))
            y0 = max(0, min(H - int(round(crop_h)), int(round(cy + fh * 0.16 - crop_h * 0.5))))
            cw, ch = int(round(crop_w)), int(round(crop_h))
            crop = img[y0 : y0 + ch, x0 : x0 + cw]
        else:
            # Fallback center-top 16:9 crop
            crop_h = min(float(H), float(W) * 9.0 / 16.0)
            crop_w = crop_h * 16.0 / 9.0
            x0 = max(0, int(round((W - crop_w) * 0.5)))
            y0 = max(0, int(round(H * 0.08)))
            cw, ch = int(round(crop_w)), int(round(crop_h))
            y0 = min(y0, max(0, H - ch))
            crop = img[y0 : y0 + ch, x0 : x0 + cw]

        interp = cv2.INTER_AREA if crop.shape[0] > 720 else cv2.INTER_CUBIC
        resized = cv2.resize(crop, (1280, 720), interpolation=interp)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        write_image_unicode(out_png, resized)
        return out_png

    @staticmethod
    def _prepare_mv_reface(
        job: JobRecord,
        settings: Settings,
        media_info: dict[str, Any],
        prep_dir: Path,
        kf_dir: Path,
        seg_dir: Path,
    ) -> PrepResult:
        """Prepare unpainted supersampled 16:9 1280x720 video segments + official HD ref PNG."""
        from patch_hub.core.mv_compositor import (
            compute_stable_16x9_crop_box,
            detect_face_ellipses_haar,
        )

        width = int(media_info["width"])
        height = int(media_info["height"])
        total_frames = int(media_info["frames"])
        fps_str = str(media_info["fps_str"])
        fps = float(media_info["fps"])
        audio_src: str | Path = job.master_path
        has_audio = bool(media_info.get("has_audio", False))
        if job.audio_source_path and Path(job.audio_source_path).is_file():
            try:
                a_meta = probe_media(job.audio_source_path)
                if a_meta.get("has_audio"):
                    audio_src = job.audio_source_path
                    has_audio = True
            except Exception:
                # Pure audio files (wav/mp3/m4a) have no video stream; accept them directly
                if Path(job.audio_source_path).suffix.lower() in {".wav", ".mp3", ".m4a", ".aac", ".flac"}:
                    audio_src = job.audio_source_path
                    has_audio = True

        decimate_24 = bool(job.fps_24_decimate and fps > 25.0)
        enc_fps_str = "24/1" if decimate_24 else fps_str
        fp_home = settings.resolved_flowpatch_home

        if job.roi is not None:
            if job.roi.normalized:
                search_roi = (job.roi.x, job.roi.y, job.roi.w, job.roi.h)
            else:
                search_roi = (
                    job.roi.x / max(1, width),
                    job.roi.y / max(1, height),
                    job.roi.w / max(1, width),
                    job.roi.h / max(1, height),
                )
        else:
            search_roi = (0.20, 0.04, 0.60, 0.55)

        ellipses, stats = detect_face_ellipses_haar(
            job.master_path, search_roi, fp_home, stride=2
        )
        export_box_px = compute_stable_16x9_crop_box(ellipses, width, height)
        bx, by, bw, bh = export_box_px

        face_ell_path = prep_dir / "face_ellipses.json"
        face_ell_path.write_text(
            json.dumps(
                {
                    "export_box_px": export_box_px,
                    "stats": stats,
                    "ellipses": {str(k): v for k, v in ellipses.items()},
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Build <=10s segments with 2s overlap
        max_sec = float((job.smart_seg.max_sec if job.smart_seg else None) or 10.0)
        ov_sec = float((job.smart_seg.overlap_sec if job.smart_seg else None) or 2.0)
        max_fr = max(24, int(round(max_sec * fps)))
        ov_fr = min(max_fr // 2, max(0, int(round(ov_sec * fps))))
        step_fr = max(1, max_fr - ov_fr)

        seg_ranges: list[tuple[int, int]] = []
        if total_frames <= max_fr:
            seg_ranges.append((0, total_frames))
        else:
            start = 0
            while start < total_frames:
                end = min(total_frames, start + max_fr)
                seg_ranges.append((start, end))
                if end >= total_frames:
                    break
                start = max(start + 1, end - ov_fr)
                if total_frames - start < int(round(4.0 * fps)) and len(seg_ranges) >= 1:
                    seg_ranges[-1] = (seg_ranges[-1][0], total_frames)
                    break

        # Prepare official 16:9 HD reference image (or clean cropped first frame fallback)
        ref_out = kf_dir / "official_ref_16x9.png"
        if job.reference_image_path and Path(job.reference_image_path).is_file():
            PrepEngine._crop_reference_image_16x9(job.reference_image_path, ref_out, fp_home)
        else:
            with av.open(str(job.master_path)) as c:
                for frm in c.decode(c.streams.video[0]):
                    bgr = frm.to_ndarray(format="bgr24")
                    crop = bgr[by : by + bh, bx : bx + bw]
                    write_image_unicode(
                        ref_out, cv2.resize(crop, (1280, 720), interpolation=cv2.INTER_CUBIC)
                    )
                    break

        # Encode unpainted 1280x720 cropped MP4 segments with original audio copied/encoded
        ffmpeg = require_ffmpeg_bin()
        segments: list[PrepSegment] = []
        for idx, (sa, sb) in enumerate(seg_ranges):
            seg_mp4 = seg_dir / f"seg_{idx:02d}_crop720.mp4"
            start_sec = sa / max(fps, 1e-6)
            dur_sec = (sb - sa) / max(fps, 1e-6)
            ov_prev_sec = 0.0
            if idx > 0:
                ov_prev_sec = round(max(0, seg_ranges[idx - 1][1] - sa) / max(fps, 1e-6), 3)
            cmd = [
                ffmpeg,
                "-y",
                "-ss",
                f"{start_sec:.6f}",
                "-t",
                f"{dur_sec:.6f}",
                "-i",
                str(job.master_path),
                "-vf",
                f"crop={bw}:{bh}:{bx}:{by},scale=1280:720:flags=lanczos",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-r",
                fps_str,
            ]
            if has_audio:
                cmd.extend(["-af", f"apad=whole_dur={dur_sec:.6f},atrim=0:{dur_sec:.6f}", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2"])
            else:
                cmd.append("-an")
            cmd.append(str(seg_mp4))
            proc = subprocess.run(cmd, capture_output=True, creationflags=_subproc_flags())
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg mv_reface segment crop failed: {proc.stderr.decode('utf-8', 'replace')}"
                )
            segments.append(
                PrepSegment(
                    index=idx,
                    start_frame=sa,
                    end_frame=max(sa, sb - 1),
                    start_sec=round(start_sec, 3),
                    end_sec=round(sb / max(fps, 1e-6), 3),
                    duration_sec=round(dur_sec, 3),
                    overlap_prev_sec=ov_prev_sec,
                    video_path=str(seg_mp4),
                    keyframes=[str(ref_out)],
                    clean_keyframes=[str(ref_out)],
                    box_px=export_box_px,
                    box_norm=[
                        round(bx / max(1, width), 6),
                        round(by / max(1, height), 6),
                        round(bw / max(1, width), 6),
                        round(bh / max(1, height), 6),
                    ],
                    metadata={
                        "patch_mode": PatchMode.MV_REFACE.value,
                        "use_video_ref": True,
                        "export_box_px": export_box_px,
                        "frame_count": sb - sa,
                        "target_platform": job.target_platform,
                    },
                )
            )

        manifest_path = prep_dir / "prep_manifest.json"
        result = PrepResult(
            media_info=media_info,
            keyframes=[str(ref_out)],
            clean_keyframes=[str(ref_out)],
            segments=segments,
            face_tracks_path=str(face_ell_path),
            depth_paths=[],
            prep_manifest_path=str(manifest_path),
        )
        manifest_path.write_text(
            json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return result

    @staticmethod
    def prepare(job: JobRecord, settings: Settings) -> PrepResult:
        media_info = probe_media(job.master_path)
        width = int(media_info["width"])
        height = int(media_info["height"])
        total_frames = int(media_info["frames"])
        fps_str = str(media_info["fps_str"])
        fps = float(media_info["fps"])
        audio_src: str | Path = job.master_path
        has_audio = bool(media_info.get("has_audio", False))
        if job.audio_source_path and Path(job.audio_source_path).is_file():
            try:
                a_meta = probe_media(job.audio_source_path)
                if a_meta.get("has_audio"):
                    audio_src = job.audio_source_path
                    has_audio = True
            except Exception:
                # Pure audio files (wav/mp3/m4a) have no video stream; accept them directly
                if Path(job.audio_source_path).suffix.lower() in {".wav", ".mp3", ".m4a", ".aac", ".flac"}:
                    audio_src = job.audio_source_path
                    has_audio = True

        decimate_24 = bool(job.fps_24_decimate and fps > 25.0)
        enc_fps_str = "24/1" if decimate_24 else fps_str

        job_dir = settings.resolved_projects_root / job.job_id
        prep_dir = job_dir / "prep"
        kf_dir = prep_dir / "keyframes"
        seg_dir = prep_dir / "segments"
        kf_dir.mkdir(parents=True, exist_ok=True)
        seg_dir.mkdir(parents=True, exist_ok=True)

        if job.patch_mode == PatchMode.MV_REFACE:
            return PrepEngine._prepare_mv_reface(
                job, settings, media_info, prep_dir, kf_dir, seg_dir
            )

        box_px = _resolve_job_box_px(job, width, height)
        box_norm = (
            [
                round(box_px[0] / max(1, width), 6),
                round(box_px[1] / max(1, height), 6),
                round(box_px[2] / max(1, width), 6),
                round(box_px[3] / max(1, height), 6),
            ]
            if box_px is not None
            else None
        )

        # Segmentation plan
        seg_ranges = _compute_segments_plan(job, total_frames, fps_str)

        # Mode-specific preparation metadata (face tracks / block keyframes / depth)
        face_tracks_path: Path | None = None
        ellipses_by_frame: dict[str, list[list[float]]] = {}
        depth_u8: np.ndarray | None = None
        depth_paths: list[str] = []
        xiufu_block: dict[str, Any] | None = None
        box_color_rgb: list[int] | None = None

        if job.patch_mode in (
            PatchMode.GREEN_BOX,
            PatchMode.BLACK_BOX,
            PatchMode.CUSTOM_BOX,
        ) or (job.patch_mode == PatchMode.SMART_SEG and (job.roi is not None or job.roi_keyframes)):
            xiufu_block = _build_xiufu_block(job, width, height)
            if job.patch_mode == PatchMode.BLACK_BOX:
                box_color_rgb = [0, 0, 0]
            elif job.patch_mode == PatchMode.CUSTOM_BOX:
                box_color_rgb = list(job.box_color or [0, 255, 0])
            else:
                box_color_rgb = [0, 255, 0]
            if box_px is None:
                box_px = [int(v) for v in xiufu_block["关键帧"][0]["框"]]
                box_norm = [
                    round(box_px[0] / max(1, width), 6),
                    round(box_px[1] / max(1, height), 6),
                    round(box_px[2] / max(1, width), 6),
                    round(box_px[3] / max(1, height), 6),
                ]

        elif job.patch_mode == PatchMode.GREEN_FACE:
            face_tracks_path = prep_dir / "face_tracks.json"
            table, _ = _detect_face_ellipses(
                job.master_path,
                width,
                height,
                total_frames,
                str(media_info.get("color_matrix_name") or "bt709"),
                box_px,
                face_tracks_path,
            )
            ellipses_by_frame = table["椭圆"]

        elif job.patch_mode == PatchMode.HEAD_BLUR_DEPTH:
            face_tracks_path = prep_dir / "face_tracks.json"
            table, _ = _detect_face_ellipses(
                job.master_path,
                width,
                height,
                total_frames,
                str(media_info.get("color_matrix_name") or "bt709"),
                box_px,
                face_tracks_path,
            )
            ellipses_by_frame = table["椭圆"]
            if job.enable_depth:
                depth_u8, depth_paths = _compute_depth_maps_u8(
                    job.master_path, width, height, total_frames, prep_dir
                )

        elif job.patch_mode == PatchMode.CLEAN_LEAD_BLUR:
            if box_px is None:
                face_tracks_path = prep_dir / "face_tracks.json"
                table, _ = _detect_face_ellipses(
                    job.master_path,
                    width,
                    height,
                    total_frames,
                    str(media_info.get("color_matrix_name") or "bt709"),
                    None,
                    face_tracks_path,
                )
                ellipses_by_frame = table["椭圆"]

        # Build keyframe sampling indices per segment (first, mid, last)
        seg_kf_targets: list[list[int]] = []
        all_kf_indices: set[int] = set()
        for sa, sb in seg_ranges:
            last_f = max(sa, sb - 1)
            mid_f = (sa + last_f) // 2
            ids = sorted({sa, mid_f, last_f})
            seg_kf_targets.append(ids)
            all_kf_indices.update(ids)

        need_segment_videos = job.patch_mode != PatchMode.EFFECT_ONLY
        ffmpeg = require_ffmpeg_bin() if need_segment_videos else ""

        encoders: dict[int, tuple[subprocess.Popen[bytes], Path, Path]] = {}
        seg_video_paths: dict[int, Path] = {}
        clean_kf_by_frame: dict[int, str] = {}
        prep_kf_by_frame: dict[int, str] = {}

        if need_segment_videos:
            for idx, (sa, sb) in enumerate(seg_ranges):
                seg_mp4 = seg_dir / f"seg_{idx:02d}.mp4"
                seg_video_paths[idx] = seg_mp4
                start_sec = sa / max(fps, 1e-6)
                dur_sec = (sb - sa) / max(fps, 1e-6)
                proc, tmp_p = _spawn_segment_encoder(
                    ffmpeg,
                    seg_mp4,
                    width,
                    height,
                    enc_fps_str,
                    audio_src,
                    start_sec,
                    dur_sec,
                    has_audio,
                )
                encoders[idx] = (proc, tmp_p, seg_mp4)
        decimated_written: dict[int, int] = {idx: 0 for idx in range(len(seg_ranges))}

        try:
            with av.open(str(job.master_path)) as container:
                vs = container.streams.video[0]
                vs.thread_type = "AUTO"
                for fi, frame in enumerate(container.decode(vs)):
                    if fi >= total_frames:
                        break
                    clean_bgr = frame.to_ndarray(format="bgr24")

                    if job.patch_mode == PatchMode.EFFECT_ONLY:
                        painted_bgr = clean_bgr
                    elif xiufu_block is not None and box_color_rgb is not None:
                        rect = boxes.block_rect(xiufu_block, fi)
                        painted_bgr = _paint_box_bgr(clean_bgr, rect, box_color_rgb)
                    elif job.patch_mode == PatchMode.GREEN_FACE:
                        ells = ellipses_by_frame.get(str(fi)) or []
                        painted_bgr = _paint_green_ellipses_bgr(
                            clean_bgr, ells, width, height
                        )
                    elif job.patch_mode == PatchMode.HEAD_BLUR_DEPTH:
                        ells = ellipses_by_frame.get(str(fi)) or []
                        d_gray = depth_u8[fi] if depth_u8 is not None else None
                        painted_bgr = _paint_head_blur_bgr(
                            clean_bgr,
                            ells,
                            width,
                            height,
                            job.blur_sigma,
                            depth_frame_gray=d_gray,
                        )
                    elif job.patch_mode == PatchMode.CLEAN_LEAD_BLUR:
                        active_seg = next(
                            ((sa, sb) for sa, sb in seg_ranges if sa <= fi < sb),
                            (0, total_frames),
                        )
                        ells = ellipses_by_frame.get(str(fi)) or []
                        painted_bgr = _paint_clean_lead_blur_bgr(
                            clean_bgr,
                            fi,
                            active_seg[0],
                            active_seg[1],
                            fps,
                            box_px,
                            ells,
                            width,
                            height,
                            job.blur_sigma,
                        )
                    else:
                        painted_bgr = clean_bgr

                    if fi in all_kf_indices:
                        c_path = write_image_unicode(
                            kf_dir / f"clean_kf_f{fi:05d}.png", clean_bgr
                        )
                        clean_kf_by_frame[fi] = str(c_path)
                        if job.patch_mode == PatchMode.EFFECT_ONLY:
                            prep_kf_by_frame[fi] = str(c_path)
                        else:
                            p_path = write_image_unicode(
                                kf_dir / f"kf_f{fi:05d}.png", painted_bgr
                            )
                            prep_kf_by_frame[fi] = str(p_path)

                    if need_segment_videos:
                        raw_bytes = np.ascontiguousarray(painted_bgr).tobytes()
                        for idx, (sa, sb) in enumerate(seg_ranges):
                            if sa <= fi < sb:
                                if decimate_24:
                                    rel_sec = (fi - sa) / max(fps, 1e-6)
                                    want_out_idx = int(round(rel_sec * 24.0))
                                    if want_out_idx < decimated_written[idx]:
                                        continue
                                    proc, _, _ = encoders[idx]
                                    assert proc.stdin is not None
                                    while decimated_written[idx] <= want_out_idx:
                                        proc.stdin.write(raw_bytes)
                                        decimated_written[idx] += 1
                                else:
                                    proc, _, _ = encoders[idx]
                                    assert proc.stdin is not None
                                    proc.stdin.write(raw_bytes)
        except Exception:
            for proc, tmp_p, _ in encoders.values():
                try:
                    if proc.stdin:
                        proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
                if tmp_p.exists():
                    tmp_p.unlink(missing_ok=True)
            raise

        import time as _time

        for idx, (proc, tmp_p, final_p) in encoders.items():
            assert proc.stdin is not None
            try:
                proc.stdin.close()
            except Exception:
                pass
            _, err = proc.communicate()
            if proc.returncode != 0:
                if tmp_p.exists():
                    tmp_p.unlink(missing_ok=True)
                msg = err.decode("utf-8", "replace") if isinstance(err, bytes) else str(err)
                raise RuntimeError(
                    f"Segment {idx} FFmpeg encode failed (rc={proc.returncode}): {msg}"
                )
            for attempt in range(5):
                try:
                    tmp_p.replace(final_p)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    _time.sleep(0.1)

        # Build PrepSegment records
        segments: list[PrepSegment] = []
        all_keyframes: list[str] = []
        all_clean_keyframes: list[str] = []
        seen_kf: set[str] = set()
        seen_clean: set[str] = set()

        for idx, (sa, sb) in enumerate(seg_ranges):
            start_sec = round(sa / max(fps, 1e-6), 6)
            end_sec = round(sb / max(fps, 1e-6), 6)
            dur_sec = round((sb - sa) / max(fps, 1e-6), 6)
            overlap_prev_sec = 0.0
            if idx > 0:
                prev_end = seg_ranges[idx - 1][1]
                overlap_frames = max(0, prev_end - sa)
                overlap_prev_sec = round(overlap_frames / max(fps, 1e-6), 6)

            seg_kfs = [
                prep_kf_by_frame[fi]
                for fi in seg_kf_targets[idx]
                if fi in prep_kf_by_frame
            ]
            seg_clean = [
                clean_kf_by_frame[fi]
                for fi in seg_kf_targets[idx]
                if fi in clean_kf_by_frame
            ]
            for p in seg_kfs:
                if p not in seen_kf:
                    seen_kf.add(p)
                    all_keyframes.append(p)
            for p in seg_clean:
                if p not in seen_clean:
                    seen_clean.add(p)
                    all_clean_keyframes.append(p)

            segments.append(
                PrepSegment(
                    index=idx,
                    start_frame=sa,
                    end_frame=max(sa, sb - 1),
                    start_sec=start_sec,
                    end_sec=end_sec,
                    duration_sec=dur_sec,
                    overlap_prev_sec=overlap_prev_sec,
                    video_path=str(seg_video_paths[idx]) if idx in seg_video_paths else None,
                    keyframes=seg_kfs,
                    clean_keyframes=seg_clean,
                    box_norm=box_norm,
                    box_px=box_px,
                    metadata={
                        "patch_mode": job.patch_mode.value,
                        "frame_count": sb - sa,
                        "target_platform": job.target_platform,
                        "decimated_24fps": decimate_24,
                        "source_fps": fps,
                        "audio_source_path": str(audio_src),
                    },
                )
            )

        manifest_path = prep_dir / "prep_manifest.json"
        result = PrepResult(
            media_info=media_info,
            keyframes=all_keyframes,
            clean_keyframes=all_clean_keyframes,
            segments=segments,
            face_tracks_path=str(face_tracks_path) if face_tracks_path else None,
            depth_paths=depth_paths,
            prep_manifest_path=str(manifest_path),
        )
        manifest_path.write_text(
            json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return result
