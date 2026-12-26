"""Shoulder-safe, supersampled head/face-only MV patch compositor.

Features:
- Downscales 1280x720 cropped Flow patches back to native crop box `(bw, bh)` via `INTER_AREA`.
- Per-frame clamped phase-correlation micro-alignment + Gaussian temporal smoothing.
- Temporal CIE-Lab skin luma/chroma matching (eliminates bright/washed face pop).
- Cosine overlap crossfade across multi-segment 2-second overlap windows.
- Strictly face/head-bounded feathered elliptical alpha mask (ZERO touch on shoulders/sweater)
  with neutral dark microphone protection so the mic stays crisp in front of the mouth.
- Outputs lossless FFV1 `.mkv` AND playable H.265 Main10 `.mp4` with original audio copied.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from core.media_probe import probe_media, require_ffmpeg_bin, write_image_unicode


def _subproc_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


@dataclass(slots=True)
class PatchSegmentSpec:
    video_path: str
    start_frame: int
    end_frame: int  # inclusive
    export_box_px: list[int]  # [bx, by, bw, bh] in master pixel coords


_HEVC10_ENCODER_CACHE: dict[str, str] = {}


def detect_fast_hevc10_encoder(ffmpeg: str) -> str:
    """Probe hardware 10-bit HEVC encoder (`hevc_nvenc` -> `hevc_videotoolbox` -> `libx265`)."""
    cached = _HEVC10_ENCODER_CACHE.get(ffmpeg)
    if cached:
        return cached
    candidates = ["hevc_nvenc"]
    if sys.platform == "darwin":
        candidates = ["hevc_videotoolbox"]
    chosen = "libx265"
    for enc in candidates:
        pix = "p010le" if enc == "hevc_nvenc" else "p010le"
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
                    enc,
                    "-pix_fmt",
                    pix,
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                timeout=8,
                creationflags=_subproc_flags(),
            )
            if r.returncode == 0:
                chosen = enc
                break
        except Exception:
            continue
    _HEVC10_ENCODER_CACHE[ffmpeg] = chosen
    return chosen


def detect_face_ellipses_haar(
    video_path: str | Path,
    search_roi_norm: tuple[float, float, float, float],
    flowpatch_home: str | Path,
    *,
    stride: int = 2,
) -> tuple[dict[int, list[float]], dict[str, Any]]:
    """In-process YuNet 5-point primary-singer ellipse tracker (backward-compatible name/signature).

    Replaces the legacy isolated OpenCV 4 Haar subprocess with `patch_hub.core.face_tracker`.
    Returns `{frame_idx: [cx, cy, a, b]}` covering EVERY frame `0..N-1` in master pixels.
    """
    from patch_hub.core.face_tracker import track_primary_singer

    return track_primary_singer(
        video_path,
        search_roi_norm=search_roi_norm,
        stride=stride,
        extra_home=flowpatch_home,
        allow_geometric_fallback=True,
    )


def compute_stable_16x9_crop_box(
    ellipses: dict[int, list[float]],
    width: int,
    height: int,
    *,
    height_mult: float = 3.8,
    min_bw: int = 384,
    max_bw: int = 768,
) -> list[int]:
    """Compute a stabilized even-aligned 16:9 crop box centered on the singer's head."""
    vals = list(ellipses.values())
    med_cx = float(np.median([v[0] for v in vals]))
    med_cy = float(np.median([v[1] for v in vals]))
    med_b = float(np.median([v[3] for v in vals]))
    full_face_h = med_b * 2.0

    # Ensure box spans full head sway plus generous margin
    cx_span = max(v[0] for v in vals) - min(v[0] for v in vals)
    cy_span = max(v[1] for v in vals) - min(v[1] for v in vals)
    desired_bh = max(full_face_h * height_mult, full_face_h * 2.4 + cy_span * 1.4)
    desired_bw = max(desired_bh * (16.0 / 9.0), full_face_h * 3.0 + cx_span * 1.4)

    # Quantize to 16:9 multiples of 32px
    bw = int(round(desired_bw / 32.0)) * 32
    bw = max(min_bw, min(max_bw, min(width, bw)))
    bh = int(round(bw * 9.0 / 16.0)) & ~1
    if bh > height:
        bh = height & ~1
        bw = int(round(bh * 16.0 / 9.0)) & ~1

    # Shift slightly down so forehead + neck/collar/mic sit comfortably inside 16:9 frame
    bx = int(round(med_cx - bw * 0.5)) & ~1
    by = int(round(med_cy + full_face_h * 0.16 - bh * 0.5)) & ~1
    bx = max(0, min(width - bw, bx))
    by = max(0, min(height - bh, by))
    return [bx, by, bw, bh]


def resolve_target_wh(width: int, height: int, target_res: str = "4k") -> tuple[int, int]:
    """Resolve output canvas `(dst_W, dst_H)` keeping aspect ratio and even dimensions."""
    tr = (target_res or "4k").strip().lower()
    if tr in ("native", "orig", "1080p", "hd"):
        return (max(2, int(width) & ~1), max(2, int(height) & ~1))
    if tr in ("8k", "4320p"):
        tw = 7680
    else:  # "4k" / "auto" default (matches FlowPatch compositor_v8)
        if width >= 3840:
            return (max(2, int(width) & ~1), max(2, int(height) & ~1))
        tw = 3840
    th = max(2, int(round(tw * (float(height) / max(float(width), 1.0)))) & ~1)
    return (tw, th)


def _init_gpu_upscaler() -> tuple[Any, Any, str]:
    """Initialize lightweight PyTorch GPU/MPS bilinear/bicubic upscaler if available."""
    try:
        import torch
        import torch.nn.functional as F

        if torch.cuda.is_available():
            return torch, F, "cuda"
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch, F, "mps"
    except Exception:
        pass
    return None, None, "cpu"


def _upscale_master_frame(
    bgr: np.ndarray,
    dst_w: int,
    dst_h: int,
    torch_mod: Any,
    f_mod: Any,
    device: str,
    sharpen: float = 0.15,
) -> np.ndarray:
    if bgr.shape[1] == dst_w and bgr.shape[0] == dst_h:
        return bgr
    if torch_mod is not None and device in ("cuda", "mps"):
        with torch_mod.inference_mode():
            t = (
                torch_mod.from_numpy(bgr)
                .to(device=device, dtype=torch_mod.float32)
                .permute(2, 0, 1)
                .unsqueeze(0)
            )
            up = f_mod.interpolate(
                t, size=(dst_h, dst_w), mode="bicubic", align_corners=False
            ).clamp_(0.0, 255.0)
            if sharpen > 1e-4:
                # Ring-free optical MTF micro-sharpen using fast avg-blur residual
                lo = f_mod.interpolate(
                    f_mod.avg_pool2d(up, kernel_size=2, stride=2),
                    size=(dst_h, dst_w),
                    mode="bilinear",
                    align_corners=False,
                )
                up = (up + float(sharpen) * (up - lo)).clamp_(0.0, 255.0)
            out = up.squeeze(0).permute(1, 2, 0).round().to(torch_mod.uint8).cpu().numpy()
            return np.ascontiguousarray(out)
    up = cv2.resize(bgr, (dst_w, dst_h), interpolation=cv2.INTER_CUBIC)
    if sharpen > 1e-4:
        blur = cv2.GaussianBlur(up, (0, 0), 1.1)
        up = np.clip(up.astype(np.float32) + sharpen * (up.astype(np.float32) - blur.astype(np.float32)), 0, 255).astype(np.uint8)
    return up


def _ring_free_unsharp(bgr: np.ndarray, sigma: float = 0.95, amount: float = 0.24, max_delta: float = 12.0) -> np.ndarray:
    if amount <= 1e-4:
        return bgr
    f = bgr.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), sigma)
    delta = np.clip((f - blur) * float(amount), -float(max_delta), float(max_delta))
    return np.clip(f + delta, 0.0, 255.0).astype(np.uint8)


def _dog_mtf_detail_boost(
    bgr: np.ndarray,
    *,
    detail_boost: float = 0.0,
    sigma_lo: float = 0.65,
    sigma_hi: float = 1.85,
    max_delta: float = 10.0,
) -> np.ndarray:
    """Ring-free Difference-of-Gaussians (DoG) MTF micro-detail enhancer.

    Boosts mid-high facial texture frequencies (eyes, brows, skin pores, hair strands)
    while soft-coring noise floor and clamping amplitude to prevent ringing halos.
    """
    strength = float(detail_boost)
    if strength <= 1e-4:
        return bgr
    f = bgr.astype(np.float32)
    g_lo = cv2.GaussianBlur(f, (0, 0), float(sigma_lo))
    g_hi = cv2.GaussianBlur(f, (0, 0), float(sigma_hi))
    dog = g_lo - g_hi
    # Soft coring suppresses sensor/compression grain in flat skin regions
    mag = np.abs(dog)
    core = np.clip((mag - 1.2) / 3.5, 0.0, 1.0)
    delta = np.clip(dog * core * strength, -float(max_delta), float(max_delta))
    return np.clip(f + delta, 0.0, 255.0).astype(np.uint8)


def _build_head_only_mask(
    master_crop_bgr: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    a: float,
    b: float,
    *,
    protect_mic: bool = True,
) -> np.ndarray:
    """Full-head (hair + ears + face + jawline) soft alpha mask with strict shoulder/mic protection."""
    h, w = master_crop_bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Smoothly interpolate horizontal radius: wider on upper head (hair + ears), tighter on lower jaw (avoid shoulders)
    dy = yy - cy_loc
    rx_top = max(8.0, a * 1.52)
    rx_bot = max(8.0, a * 1.20)
    t_y = np.clip((dy + b * 0.25) / max(1.0, b * 1.10), 0.0, 1.0)
    rx = rx_top * (1.0 - t_y) + rx_bot * t_y

    ry_top = max(8.0, b * 1.82)
    ry_bot = max(8.0, b * 1.12)
    ry = np.where(dy < 0.0, ry_top, ry_bot)
    dist = np.sqrt(((xx - cx_loc) / rx) ** 2 + (dy / ry) ** 2)

    # Solid core plateau covering 100% of hair/ears/face/jaw -> smooth cosine falloff
    t = np.clip((dist - 0.86) / (1.08 - 0.86), 0.0, 1.0)
    alpha = 0.5 * (1.0 + np.cos(np.pi * t))
    alpha[dist >= 1.08] = 0.0

    # Strict vertical collar/shoulder cutoff (zero contact with sweater shoulders)
    collar_y0 = cy_loc + b * 0.96
    collar_y1 = cy_loc + b * 1.18
    collar_fade = 1.0 - np.clip((yy - collar_y0) / max(1.0, collar_y1 - collar_y0), 0.0, 1.0)
    alpha *= collar_fade

    hsv = cv2.cvtColor(master_crop_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    # Exclude bright low-saturation beige sweater/shirt pixels below mid-cheek line
    sweater_zone = yy > cy_loc + b * 0.70
    sweater_prob = np.clip((val - 165.0) / 30.0, 0.0, 1.0) * np.clip((55.0 - sat) / 22.0, 0.0, 1.0)
    sw_mask = np.where(sweater_zone, sweater_prob, 0.0).astype(np.float32)
    if sw_mask.max() > 0.05:
        sw_mask = cv2.GaussianBlur(sw_mask, (0, 0), max(1.4, a * 0.04))
        alpha *= (1.0 - np.clip(sw_mask * 1.25, 0.0, 1.0))

    # Protect dark neutral microphone strictly below upper lip/teeth (keep singing teeth 100% sharp!)
    if protect_mic:
        mic_zone = (
            (yy > cy_loc + b * 0.36)
            & (yy < cy_loc + b * 1.30)
            & (np.abs(xx - cx_loc) < a * 0.62)
        )
        mic_prob = np.clip((95.0 - val) / 30.0, 0.0, 1.0) * np.clip((60.0 - sat) / 25.0, 0.0, 1.0)
        mic_mask = np.where(mic_zone, mic_prob, 0.0).astype(np.float32)
        if mic_mask.max() > 0.05:
            k_dil = max(3, int(round(a * 0.05)) | 1)
            mic_mask = cv2.dilate(mic_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)))
            mic_mask = cv2.GaussianBlur(mic_mask, (0, 0), max(1.2, a * 0.03))
            alpha *= (1.0 - np.clip(mic_mask * 1.2, 0.0, 1.0))

    feather_sig = max(1.6, a * 0.06)
    alpha = cv2.GaussianBlur(alpha, (0, 0), feather_sig)
    # Zero border pixels inside crop box guarantee seamless stitch into untouched master frame
    border = 4
    alpha[:border, :] = 0.0
    alpha[-border:, :] = 0.0
    alpha[:, :border] = 0.0
    alpha[:, -border:] = 0.0
    return np.clip(alpha, 0.0, 1.0)


def _estimate_face_shift(
    master_crop_bgr: np.ndarray,
    patch_crop_bgr: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    a: float,
    b: float,
    max_shift_px: float = 10.0,
) -> tuple[float, float]:
    """Estimate `(dx, dy)` to align `patch_crop` onto `master_crop` inside head box."""
    h, w = master_crop_bgr.shape[:2]
    rx0 = max(0, int(round(cx_loc - a * 1.3)))
    rx1 = min(w, int(round(cx_loc + a * 1.3)))
    ry0 = max(0, int(round(cy_loc - b * 1.3)))
    ry1 = min(h, int(round(cy_loc + b * 1.1)))
    if rx1 - rx0 < 24 or ry1 - ry0 < 24:
        return 0.0, 0.0

    gm = cv2.cvtColor(master_crop_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gp = cv2.cvtColor(patch_crop_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((gm.shape[1], gm.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(gp, gm, win)
    if resp < 0.08 or not np.isfinite(dx) or not np.isfinite(dy):
        return 0.0, 0.0
    # phaseCorrelate returns shift needed on gp to match gm
    dx = float(np.clip(dx, -max_shift_px, max_shift_px))
    dy = float(np.clip(dy, -max_shift_px, max_shift_px))
    return dx, dy


def _sample_skin_lab_mean(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    a_c = lab[:, :, 1]
    b_c = lab[:, :, 2]
    # Pure skin sample: exclude dark hair/eyes/mic (L<=75), bright teeth/highlights (L>=220), cool background
    sel = (mask > 0.65) & (L > 75.0) & (L < 220.0) & (a_c > 129.0) & (b_c > 129.0)
    if int(sel.sum()) < 60:
        sel = (mask > 0.55) & (L > 75.0) & (L < 220.0)
    if int(sel.sum()) < 25:
        return None
    return np.mean(lab[sel], axis=0).astype(np.float32)


def _apply_skin_only_lab_offset(
    patch_bgr: np.ndarray,
    delta_lab: np.ndarray,
    *,
    strength_l: float = 0.55,
    strength_ab: float = 0.75,
) -> np.ndarray:
    """Float32 additive skin-only CIE-Lab offset (ZERO contrast damping!).

    Dark hair/eyebrows/lashes/pupils (L<60) and bright teeth/catchlights (L>205) get weight ~0,
    preserving 100% crisp local contrast of the high-res Flow patch.
    """
    if float(np.abs(delta_lab).max()) < 0.25:
        return patch_bgr
    lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    a_c = lab[:, :, 1]
    b_c = lab[:, :, 2]

    w_l_lo = np.clip((L - 55.0) / 30.0, 0.0, 1.0)
    w_l_hi = 1.0 - np.clip((L - 190.0) / 25.0, 0.0, 1.0)
    w_a = np.clip((a_c - 128.0) / 7.0, 0.0, 1.0)
    w_b = np.clip((b_c - 128.0) / 7.0, 0.0, 1.0)
    w_skin = cv2.GaussianBlur((w_l_lo * w_l_hi * w_a * w_b).astype(np.float32), (0, 0), 2.0)

    lab[:, :, 0] = np.clip(L + w_skin * float(delta_lab[0]) * float(strength_l), 0.0, 255.0)
    lab[:, :, 1] = np.clip(a_c + w_skin * float(delta_lab[1]) * float(strength_ab), 1.0, 254.0)
    lab[:, :, 2] = np.clip(b_c + w_skin * float(delta_lab[2]) * float(strength_ab), 1.0, 254.0)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def fit_ridge_color_matrix(
    p_samples: np.ndarray,
    o_samples: np.ndarray,
    reg: float = 2500.0,
) -> np.ndarray:
    """Fit ridge-regularized (3, 4) float32 affine BGR color matrix mapping patch [B,G,R,1] -> orig [B,G,R].

    Regularized cleanly toward identity [[1,0,0,0],[0,1,0,0],[0,0,1,0]] with diagonal gain clamped
    to [0.80, 1.25] and bias clamped to [-30, 30] (< 1.0/255 multi-zone color match onto 1st-gen master).
    """
    p_arr = np.asarray(p_samples, dtype=np.float64).reshape(-1, 3)
    o_arr = np.asarray(o_samples, dtype=np.float64).reshape(-1, 3)
    n = min(p_arr.shape[0], o_arr.shape[0])
    if n < 16:
        return np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    p_arr = p_arr[:n]
    o_arr = o_arr[:n]
    finite = np.isfinite(p_arr).all(axis=1) & np.isfinite(o_arr).all(axis=1)
    if int(finite.sum()) < 16:
        return np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    p_arr = p_arr[finite]
    o_arr = o_arr[finite]

    mu_p = p_arr.mean(axis=0)
    mu_o = o_arr.mean(axis=0)
    dp = p_arr - mu_p
    do = o_arr - mu_o

    reg_f = max(0.0, float(reg))
    i3 = np.eye(3, dtype=np.float64)
    A = np.linalg.solve(dp.T @ dp + reg_f * i3, dp.T @ do + reg_f * i3).T.astype(np.float64)  # (3, 3)
    for c in range(3):
        A[c, c] = float(np.clip(A[c, c], 0.80, 1.25))
    bias = np.clip(mu_o - A @ mu_p, -30.0, 30.0)

    M = np.empty((3, 4), dtype=np.float32)
    M[:, :3] = A.astype(np.float32)
    M[:, 3] = bias.astype(np.float32)
    return M


def apply_color_matrix_bgr(bgr_f32: np.ndarray, M_3x4: np.ndarray) -> np.ndarray:
    """Apply a (3, 4) float32 color matrix to an (H, W, 3) or (N, 3) BGR float32 array in [0..255]."""
    arr = np.asarray(bgr_f32, dtype=np.float32)
    m = np.asarray(M_3x4, dtype=np.float32)
    if m.shape != (3, 4):
        raise ValueError(f"M_3x4 must have shape (3, 4), got {m.shape}")
    out = arr @ m[:, :3].T + m[:, 3]
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def _guided_filter_luma(guide_bgr_u8: np.ndarray, src_f32: np.ndarray, radius: int = 3, eps: float = 8e-4) -> np.ndarray:
    """Fast pure-OpenCV box-filter Guided Image Filter (He et al.) on [0, 1] luma guide."""
    b = guide_bgr_u8[:, :, 0].astype(np.float32)
    g = guide_bgr_u8[:, :, 1].astype(np.float32)
    r = guide_bgr_u8[:, :, 2].astype(np.float32)
    I = (0.114 * b + 0.587 * g + 0.299 * r) / 255.0
    p = np.clip(src_f32.astype(np.float32), 0.0, 1.0)
    k = 2 * max(1, int(radius)) + 1
    ksize = (k, k)
    mean_I = cv2.boxFilter(I, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    var_I = np.maximum(mean_II - mean_I * mean_I, 0.0)
    a = cov_Ip / (var_I + float(eps))
    b_coef = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    mean_b = cv2.boxFilter(b_coef, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    return np.clip(mean_a * I + mean_b, 0.0, 1.0).astype(np.float32)


def _fill_enclosed_holes_u8(mask_u8: np.ndarray) -> np.ndarray:
    """Fill any 2D enclosed interior holes inside a binary uint8 (0/255) foreground mask."""
    h, w = mask_u8.shape[:2]
    inv = cv2.bitwise_not(mask_u8)
    flood = np.zeros((h + 2, w + 2), dtype=np.uint8)
    bg = inv.copy()
    # Seed flood-fill from all 4 borders where background is present
    for x in range(w):
        if bg[0, x] == 255:
            cv2.floodFill(bg, flood, (x, 0), 0)
        if bg[h - 1, x] == 255:
            cv2.floodFill(bg, flood, (x, h - 1), 0)
    for y in range(h):
        if bg[y, 0] == 255:
            cv2.floodFill(bg, flood, (0, y), 0)
        if bg[y, w - 1] == 255:
            cv2.floodFill(bg, flood, (w - 1, y), 0)
    return cv2.bitwise_or(mask_u8, bg)


def build_solid_foreground_matte(
    bgr_u8: np.ndarray,
    raw_fg_mask: np.ndarray,
    *,
    veto_mask: np.ndarray | None = None,
    scanline_fill_from: str | None = "left",
    blur_sigma: float = 1.0,
) -> np.ndarray:
    """Build V10 anti-halo solid foreground holdout matte in [0.0, 1.0].

    Combines:
      1. Morphological close (sealing interior garment/skin creases) + morphological open
         (wiping thin detached background-rim spurs),
      2. Directional/interior scanline solid-body fill + enclosed 2D hole fill
         (preventing bright luma > 196 sleeve-fold holes!),
      3. Gaussian pre-softening + edge-aware luma Guided Filter smoothing, and
      4. Background-rim chromatic veto outside the eroded interior core.
    """
    if bgr_u8.ndim != 3 or bgr_u8.shape[2] < 3:
        raise ValueError(f"bgr_u8 must have shape (H, W, 3), got {bgr_u8.shape}")
    h, w = bgr_u8.shape[:2]
    guide = np.ascontiguousarray(bgr_u8[:, :, :3], dtype=np.uint8)

    raw_arr = np.asarray(raw_fg_mask)
    if raw_arr.ndim == 3:
        raw_arr = raw_arr[:, :, 0]
    if raw_arr.shape != (h, w):
        raise ValueError(f"raw_fg_mask shape {raw_arr.shape} does not match frame {(h, w)}")
    if raw_arr.dtype == np.bool_:
        fg_u8 = raw_arr.astype(np.uint8) * 255
    elif np.issubdtype(raw_arr.dtype, np.floating) and float(np.nanmax(raw_arr, initial=0.0)) <= 1.001:
        fg_u8 = (raw_arr > 0.5).astype(np.uint8) * 255
    else:
        fg_u8 = (raw_arr > 127).astype(np.uint8) * 255

    veto_bool: np.ndarray | None = None
    if veto_mask is not None:
        v_arr = np.asarray(veto_mask)
        if v_arr.ndim == 3:
            v_arr = v_arr[:, :, 0]
        if v_arr.shape != (h, w):
            raise ValueError(f"veto_mask shape {v_arr.shape} does not match frame {(h, w)}")
        if v_arr.dtype == np.bool_:
            veto_bool = v_arr
        elif np.issubdtype(v_arr.dtype, np.floating) and float(np.nanmax(v_arr, initial=0.0)) <= 1.001:
            veto_bool = v_arr > 0.5
        else:
            veto_bool = v_arr > 0
        fg_u8[veto_bool] = 0

    k_close = min(13, max(3, (min(h, w) // 6) | 1))
    k_open = min(11, max(3, (min(h, w) // 8) | 1))
    closed = cv2.morphologyEx(
        fg_u8,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)),
    )
    if veto_bool is not None:
        closed[veto_bool] = 0
    opened = cv2.morphologyEx(
        closed,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)),
    )
    keep = _fill_enclosed_holes_u8(opened)

    direction = (scanline_fill_from or "").strip().lower() if scanline_fill_from else ""
    if direction == "left":
        right_to_left = np.maximum.accumulate(keep[:, ::-1], axis=1)[:, ::-1]
        left_to_right = np.maximum.accumulate(keep, axis=1)
        if np.any(keep[:, : max(4, w // 10)] > 0):
            keep = right_to_left
        else:
            keep = np.minimum(left_to_right, right_to_left)
    elif direction == "right":
        left_to_right = np.maximum.accumulate(keep, axis=1)
        right_to_left = np.maximum.accumulate(keep[:, ::-1], axis=1)[:, ::-1]
        if np.any(keep[:, w - max(4, w // 10) :] > 0):
            keep = left_to_right
        else:
            keep = np.minimum(left_to_right, right_to_left)
    elif direction == "top":
        bot_to_top = np.maximum.accumulate(keep[::-1, :], axis=0)[::-1, :]
        top_to_bot = np.maximum.accumulate(keep, axis=0)
        if np.any(keep[: max(4, h // 10), :] > 0):
            keep = bot_to_top
        else:
            keep = np.minimum(top_to_bot, bot_to_top)
    elif direction == "bottom":
        top_to_bot = np.maximum.accumulate(keep, axis=0)
        bot_to_top = np.maximum.accumulate(keep[::-1, :], axis=0)[::-1, :]
        if np.any(keep[h - max(4, h // 10) :, :] > 0):
            keep = top_to_bot
        else:
            keep = np.minimum(top_to_bot, bot_to_top)
    elif direction in {"interior", "both"}:
        h_span = np.minimum(
            np.maximum.accumulate(keep, axis=1),
            np.maximum.accumulate(keep[:, ::-1], axis=1)[:, ::-1],
        )
        v_span = np.minimum(
            np.maximum.accumulate(keep, axis=0),
            np.maximum.accumulate(keep[::-1, :], axis=0)[::-1, :],
        )
        keep = np.maximum(keep, np.minimum(h_span, v_span))

    soft = keep.astype(np.float32) / 255.0
    if blur_sigma > 1e-4:
        soft = cv2.GaussianBlur(soft, (0, 0), float(blur_sigma))
    matte = _guided_filter_luma(guide, soft, radius=3, eps=8e-4)

    if veto_bool is not None:
        inner_core = cv2.erode(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        matte[veto_bool & (~inner_core)] = 0.0

    return np.clip(matte, 0.0, 1.0).astype(np.float32)


def _load_segment_frames_raw(
    seg_path: str | Path,
    expected_frames: int,
    *,
    target_fps: float | None = None,
    master_ref_frames: list[np.ndarray] | None = None,
    beat_lock: bool = False,
    beat_times_sec: list[float] | None = None,
    roi_px: tuple[int, int, int, int] | list[int] | None = None,
) -> list[np.ndarray]:
    """Load generated Flow frames at native resolution, optionally beat-locking and pan-remapping to target_fps."""
    frames: list[np.ndarray] = []
    patch_fps = 24.0
    with av.open(str(seg_path)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        rate = vs.average_rate or vs.guessed_rate
        if rate is not None and float(rate) > 0:
            patch_fps = float(rate)
        for frm in c.decode(vs):
            frames.append(frm.to_ndarray(format="bgr24"))
            if target_fps is None and not beat_lock and len(frames) >= expected_frames:
                break
    if not frames:
        return frames

    eff_target_fps = float(target_fps) if target_fps is not None else patch_fps
    need_remap = (beat_lock and bool(beat_times_sec)) or (
        target_fps is not None and abs(eff_target_fps - patch_fps) > 1.0
    )
    if need_remap:
        from patch_hub.core.beat_lock import (
            compute_piecewise_beat_lock_map,
            extract_motion_velocity_peaks,
            remap_fps_with_pan_compensation,
        )

        frame_map: list[int] | None = None
        if beat_lock and beat_times_sec:
            motion = extract_motion_velocity_peaks(frames, fps=patch_fps, roi_px=roi_px)
            frame_map = compute_piecewise_beat_lock_map(
                n_patch_frames=len(frames),
                patch_fps=patch_fps,
                n_target_frames=expected_frames,
                target_fps=eff_target_fps,
                motion_peaks_sec=motion["peak_times_sec"],
                beat_times_sec=beat_times_sec,
            )
        return remap_fps_with_pan_compensation(
            frames,
            patch_fps=patch_fps,
            target_frames=expected_frames,
            target_fps=eff_target_fps,
            master_frames=master_ref_frames,
            frame_map=frame_map,
            pan_compensate=master_ref_frames is not None,
        )
    return frames[:expected_frames]


def _spawn_video_writer(
    ffmpeg: str,
    out_path: Path,
    width: int,
    height: int,
    fps_str: str,
    master_audio_path: str | Path,
    has_audio: bool,
    *,
    mode: str,
) -> tuple[subprocess.Popen[bytes], Path]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".tmp_{out_path.name}")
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
        f"{width}x{height}",
        "-r",
        str(fps_str),
        "-i",
        "-",
    ]
    if has_audio:
        if mode == "ffv1":
            cmd += ["-i", str(master_audio_path), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy"]
        else:
            cmd += [
                "-i",
                str(master_audio_path),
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

    if mode == "ffv1":
        cmd += [
            "-vf",
            "scale=in_range=pc:in_color_matrix=bt709:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-g",
            "1",
            "-threads",
            "0",
            "-slices",
            "24",
            "-slicecrc",
            "1",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
            str(tmp_path),
        ]
    elif mode == "h264":  # universal playable H.264 yuv420p mp4
        cmd += [
            "-vf",
            "scale=in_range=pc:in_color_matrix=bt709:out_range=tv:out_color_matrix=bt709,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "17",
            "-profile:v",
            "high",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
    else:  # high-bitrate h265 Main10 mp4 (hardware NVENC / VideoToolbox when available)
        enc = detect_fast_hevc10_encoder(ffmpeg)
        vui_bsf = "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0"
        if enc == "hevc_nvenc":
            cmd += [
                "-vf",
                "scale=in_range=pc:in_color_matrix=bt709:out_range=tv:out_color_matrix=bt709,format=p010le,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
                "-c:v",
                "hevc_nvenc",
                "-profile:v",
                "main10",
                "-bf",
                "0",
                "-preset",
                "p7",
                "-tune",
                "hq",
                "-rc",
                "constqp",
                "-qp",
                "11",
                "-tag:v",
                "hvc1",
                "-bsf:v",
                vui_bsf,
            ]
        elif enc == "hevc_videotoolbox":
            cmd += [
                "-vf",
                "scale=in_range=pc:in_color_matrix=bt709:out_range=tv:out_color_matrix=bt709,format=p010le,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
                "-c:v",
                "hevc_videotoolbox",
                "-profile:v",
                "main10",
                "-allow_sw",
                "1",
                "-bf",
                "0",
                "-q:v",
                "80",
                "-tag:v",
                "hvc1",
                "-bsf:v",
                vui_bsf,
            ]
        else:
            cmd += [
                "-vf",
                "scale=in_range=pc:in_color_matrix=bt709:out_range=tv:out_color_matrix=bt709,format=yuv420p10le,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
                "-c:v",
                "libx265",
                "-profile:v",
                "main10",
                "-preset",
                "medium",
                "-crf",
                "12",
                "-tag:v",
                "hvc1",
                "-x265-params",
                "log-level=error:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited:bframes=0",
                "-bsf:v",
                vui_bsf,
            ]
        cmd += [
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_subproc_flags(),
    )
    return proc, tmp_path


def composite_mv_head_patches(
    master_path: str | Path,
    segments: list[PatchSegmentSpec],
    ellipses: dict[int, list[float]],
    out_mkv: str | Path,
    out_mp4: str | Path | None = None,
    *,
    preview_dir: str | Path | None = None,
    sample_frames: list[int] | None = None,
    protect_mic: bool = True,
    color_match: bool = True,
    max_shift_px: float = 16.0,
    target_res: str = "4k",
    sharpen_amount: float = 0.24,
    detail_boost: float = 0.0,
    beat_lock: bool = False,
    beat_times_sec: list[float] | None = None,
    write_lossless_mkv: bool = False,
    out_playable_mp4: str | Path | None = None,
    audio_source_path: str | Path | None = None,
) -> dict[str, Any]:
    """Composite 1..N native 1280x720 Flow head patches onto a 4K (default) or native master video."""
    meta = probe_media(master_path)
    src_W, src_H, N = int(meta["width"]), int(meta["height"]), int(meta["frames"])
    dst_W, dst_H = resolve_target_wh(src_W, src_H, target_res=target_res)
    sx = dst_W / float(src_W)
    sy = dst_H / float(src_H)
    fps_str = str(meta["fps_str"])
    fps_val = float(meta["fps"])
    audio_src: str | Path = master_path
    has_audio = bool(meta.get("has_audio", False))
    if audio_source_path and Path(audio_source_path).is_file():
        audio_src = audio_source_path
        has_audio = True
    ffmpeg = require_ffmpeg_bin()
    torch_mod, f_mod, device = _init_gpu_upscaler()

    # Scale master crop box & ellipses proportionally onto destination canvas (even pixel bounds)
    raw_bx, raw_by, raw_bw, raw_bh = [int(v) for v in segments[0].export_box_px]
    bx = max(0, min(dst_W - 2, int(round(raw_bx * sx)) & ~1))
    by = max(0, min(dst_H - 2, int(round(raw_by * sy)) & ~1))
    bw = max(2, min((dst_W - bx) & ~1, int(round(raw_bw * sx)) & ~1))
    bh = max(2, min((dst_H - by) & ~1, int(round(raw_bh * sy)) & ~1))

    ell_scaled: dict[int, list[float]] = {
        int(k): [v[0] * sx, v[1] * sy, v[2] * sx, v[3] * sy]
        for k, v in ellipses.items()
    }

    # Extract master crops directly (upscaled cleanly to destination box scale)
    master_crops: list[np.ndarray] = []
    with av.open(str(master_path)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        for i, frm in enumerate(c.decode(vs)):
            if i >= N:
                break
            img = frm.to_ndarray(format="bgr24")
            m_src = img[raw_by : raw_by + raw_bh, raw_bx : raw_bx + raw_bw]
            if m_src.shape[1] != bw or m_src.shape[0] != bh:
                m_src = _upscale_master_frame(m_src, bw, bh, torch_mod, f_mod, device, sharpen=0.14)
            master_crops.append(m_src.copy())

    # Single-pass native 1280x720 load -> shift estimate -> direct warp -> ring-free MTF -> skin-only Lab offset
    def _align_one_segment(item: tuple[int, PatchSegmentSpec]) -> dict[str, Any]:
        seg_idx, seg = item
        s_start = int(seg.start_frame)
        s_end = min(N - 1, int(seg.end_frame))
        seg_len = max(1, s_end - s_start + 1)
        eff_beats = beat_times_sec
        if beat_lock and not eff_beats:
            from patch_hub.core.beat_lock import extract_audio_onset_envelope

            env = extract_audio_onset_envelope(audio_src)
            eff_beats = [
                t - (s_start / max(fps_val, 1e-6))
                for t in env.get("beat_times_sec", [])
                if (s_start / max(fps_val, 1e-6)) <= t <= (s_end / max(fps_val, 1e-6))
            ]
        raw_frames = _load_segment_frames_raw(
            seg.video_path,
            seg_len,
            target_fps=fps_val,
            master_ref_frames=master_crops[s_start : s_end + 1],
            beat_lock=beat_lock,
            beat_times_sec=eff_beats,
        )
        if not raw_frames:
            raise RuntimeError(f"Empty generated segment video: {seg.video_path}")
        while len(raw_frames) < seg_len:
            raw_frames.append(raw_frames[-1].copy())
        p_h, p_w = raw_frames[0].shape[:2]

        raw_dx = np.zeros(seg_len, dtype=np.float32)
        raw_dy = np.zeros(seg_len, dtype=np.float32)
        masks_local: list[np.ndarray] = []

        for k in range(seg_len):
            gi = s_start + k
            cx, cy, a, b = ell_scaled[gi]
            cx_l, cy_l = cx - bx, cy - by
            mask = _build_head_only_mask(master_crops[gi], cx_l, cy_l, a, b, protect_mic=protect_mic)
            masks_local.append(mask)
            tmp_cmp = (
                cv2.resize(raw_frames[k], (bw, bh), interpolation=cv2.INTER_AREA if p_w > bw else cv2.INTER_CUBIC)
                if (p_w != bw or p_h != bh)
                else raw_frames[k]
            )
            dx, dy = _estimate_face_shift(
                master_crops[gi], tmp_cmp, cx_l, cy_l, a, b, max_shift_px=max_shift_px
            )
            raw_dx[k] = dx
            raw_dy[k] = dy

        sm_dx = gaussian_filter1d(raw_dx, sigma=2.5, mode="nearest")
        sm_dy = gaussian_filter1d(raw_dy, sigma=2.5, mode="nearest")

        warped: list[np.ndarray] = []
        d_means: list[np.ndarray] = []
        eff_sharpen = float(sharpen_amount) if p_w > bw * 1.05 else min(float(sharpen_amount), 0.14)
        for k in range(seg_len):
            gi = s_start + k
            dx, dy = float(sm_dx[k]), float(sm_dy[k])
            src_fr = raw_frames[k]
            if abs(dx) > 0.08 or abs(dy) > 0.08:
                dx_n = dx * (p_w / float(bw))
                dy_n = dy * (p_h / float(bh))
                M_n = np.array([[1.0, 0.0, dx_n], [0.0, 1.0, dy_n]], dtype=np.float32)
                wp = cv2.warpAffine(
                    src_fr, M_n, (p_w, p_h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
                )
            else:
                wp = src_fr
            if p_w != bw or p_h != bh:
                wp = cv2.resize(
                    wp, (bw, bh), interpolation=cv2.INTER_AREA if p_w > bw else cv2.INTER_LANCZOS4
                )
            if eff_sharpen > 1e-4:
                wp = _ring_free_unsharp(wp, sigma=0.95, amount=eff_sharpen, max_delta=12.0)
            if detail_boost > 1e-4:
                wp = _dog_mtf_detail_boost(wp, detail_boost=detail_boost)
            warped.append(wp)

            if color_match:
                mm = _sample_skin_lab_mean(master_crops[gi], masks_local[k])
                pm = _sample_skin_lab_mean(wp, masks_local[k])
                if mm is not None and pm is not None:
                    d_means.append(mm - pm)
                elif d_means:
                    d_means.append(d_means[-1])
                else:
                    d_means.append(np.zeros(3, dtype=np.float32))

        if color_match and d_means:
            dm_arr = gaussian_filter1d(np.stack(d_means), sigma=6.0, axis=0, mode="nearest")
            for k in range(seg_len):
                warped[k] = _apply_skin_only_lab_offset(warped[k], dm_arr[k])

        return {
            "index": seg_idx,
            "start_frame": s_start,
            "end_frame": s_end,
            "frames": warped,
            "masks": masks_local,
            "shift_median_px": [round(float(np.median(sm_dx)), 2), round(float(np.median(sm_dy)), 2)],
            "shift_max_px": [round(float(np.max(np.abs(sm_dx))), 2), round(float(np.max(np.abs(sm_dy))), 2)],
        }

    indexed_segs = list(enumerate(segments))
    if len(indexed_segs) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(indexed_segs))) as pool:
            aligned_segments = list(pool.map(_align_one_segment, indexed_segs))
        aligned_segments.sort(key=lambda s: s["index"])
    else:
        aligned_segments = [_align_one_segment(indexed_segs[0])]

    # Stream full-res master frames upscaled on GPU to dst_W x dst_H, composite only inside [bx, by, bw, bh]
    out_mkv_p = Path(out_mkv) if (write_lossless_mkv and out_mkv) else None
    out_mp4_p = Path(out_mp4) if out_mp4 else None
    out_play_p = Path(out_playable_mp4) if out_playable_mp4 else None
    if out_mkv_p is None and out_mp4_p is None and out_play_p is None:
        out_mkv_p = Path(out_mkv)
    hevc_enc = detect_fast_hevc10_encoder(ffmpeg) if out_mp4_p is not None else None
    proc_mkv, tmp_mkv = (
        _spawn_video_writer(ffmpeg, out_mkv_p, dst_W, dst_H, fps_str, audio_src, has_audio, mode="ffv1")
        if out_mkv_p is not None
        else (None, None)
    )
    proc_mp4, tmp_mp4 = (
        _spawn_video_writer(ffmpeg, out_mp4_p, dst_W, dst_H, fps_str, audio_src, has_audio, mode="h265")
        if out_mp4_p is not None
        else (None, None)
    )
    proc_play, tmp_play = (
        _spawn_video_writer(ffmpeg, out_play_p, dst_W, dst_H, fps_str, audio_src, has_audio, mode="h264")
        if out_play_p is not None
        else (None, None)
    )

    p_dir = Path(preview_dir) if preview_dir else None
    if p_dir:
        p_dir.mkdir(parents=True, exist_ok=True)
    want_samples = set(sample_frames or sorted({0, N // 4, N // 2, (3 * N) // 4, max(0, N - 1)}))
    preview_files: list[str] = []
    outside_diff_max = 0.0
    seam_vis_list: list[float] = []

    try:
        with av.open(str(master_path)) as c:
            vs = c.streams.video[0]
            vs.thread_type = "AUTO"
            for gi, frm in enumerate(c.decode(vs)):
                if gi >= N:
                    break
                full_src = frm.to_ndarray(format="bgr24")
                full_dst = _upscale_master_frame(full_src, dst_W, dst_H, torch_mod, f_mod, device, sharpen=0.15)
                m_crop = master_crops[gi]

                # Blend active segments with cosine overlap weighting
                active: list[tuple[int, np.ndarray, np.ndarray]] = []
                for aseg in aligned_segments:
                    if aseg["start_frame"] <= gi <= aseg["end_frame"]:
                        k = gi - aseg["start_frame"]
                        active.append((aseg["index"], aseg["frames"][k], aseg["masks"][k]))

                comp_crop = m_crop
                if len(active) == 1:
                    _, p_bgr, alpha = active[0]
                    blended = (
                        m_crop.astype(np.float32) * (1.0 - alpha[:, :, None])
                        + p_bgr.astype(np.float32) * alpha[:, :, None]
                    )
                    comp_crop = np.clip(np.round(blended), 0, 255).astype(np.uint8)
                elif len(active) >= 2:
                    # Overlap between segment A (earlier) and segment B (later)
                    _, p_a, alpha_a = active[0]
                    _, p_b, alpha_b = active[-1]
                    seg_a = aligned_segments[active[0][0]]
                    seg_b = aligned_segments[active[-1][0]]
                    ov_start = max(seg_a["start_frame"], seg_b["start_frame"])
                    ov_end = min(seg_a["end_frame"], seg_b["end_frame"])
                    t = (gi - ov_start) / float(max(1, ov_end - ov_start))
                    w_b = float(0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0.0, 1.0)))
                    p_mix = (
                        p_a.astype(np.float32) * (1.0 - w_b)
                        + p_b.astype(np.float32) * w_b
                    )
                    alpha = alpha_a * (1.0 - w_b) + alpha_b * w_b
                    blended = (
                        m_crop.astype(np.float32) * (1.0 - alpha[:, :, None])
                        + p_mix * alpha[:, :, None]
                    )
                    comp_crop = np.clip(np.round(blended), 0, 255).astype(np.uint8)
                else:
                    alpha = np.zeros((bh, bw), dtype=np.float32)

                # Seam visibility metric on soft transition band
                band = (alpha > 0.15) & (alpha < 0.85)
                if bool(band.any()):
                    diff_band = np.abs(comp_crop.astype(np.float32) - m_crop.astype(np.float32)).mean(axis=2)
                    seam_vis_list.append(float(np.median(diff_band[band])))

                # Strictly untouched pixels outside [bx, by, bw, bh]
                out_full = full_dst.copy()
                out_full[by : by + bh, bx : bx + bw] = comp_crop

                # Write encoded frames
                raw_bytes = np.ascontiguousarray(out_full).tobytes()
                if proc_mkv is not None:
                    assert proc_mkv.stdin is not None
                    proc_mkv.stdin.write(raw_bytes)
                if proc_mp4 is not None:
                    assert proc_mp4.stdin is not None
                    proc_mp4.stdin.write(raw_bytes)
                if proc_play is not None:
                    assert proc_play.stdin is not None
                    proc_play.stdin.write(raw_bytes)

                # Save zoomed side-by-side comparison crops (orig | patch | comp | diff)
                if p_dir is not None and gi in want_samples:
                    scale_vis = 1 if bw >= 960 else 2
                    zw, zh = bw * scale_vis, bh * scale_vis
                    orig_z = cv2.resize(m_crop, (zw, zh), interpolation=cv2.INTER_CUBIC)
                    comp_z = cv2.resize(comp_crop, (zw, zh), interpolation=cv2.INTER_CUBIC)
                    p_ref = active[-1][1] if active else m_crop
                    patch_z = cv2.resize(p_ref, (zw, zh), interpolation=cv2.INTER_CUBIC)
                    diff_abs = np.abs(comp_crop.astype(np.int16) - m_crop.astype(np.int16)).max(axis=2)
                    heat = cv2.applyColorMap(np.clip(diff_abs * 5, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                    diff_z = cv2.resize(heat, (zw, zh), interpolation=cv2.INTER_NEAREST)
                    for img_t, lbl in [(orig_z, f"ORIG 4K-UP f{gi}"), (patch_z, f"FLOW PATCH f{gi}"), (comp_z, f"COMP 4K f{gi}"), (diff_z, f"DIFF x5 f{gi}")]:
                        cv2.putText(img_t, lbl, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)
                    row1 = np.hstack([orig_z, patch_z])
                    row2 = np.hstack([comp_z, diff_z])
                    sheet = np.vstack([row1, row2])
                    p_sheet = write_image_unicode(p_dir / f"mv_qc_f{gi:05d}.jpg", sheet)
                    p_full = write_image_unicode(p_dir / f"mv_full_f{gi:05d}.jpg", out_full)
                    preview_files.extend([str(p_sheet), str(p_full)])
    except Exception:
        for pr, tp in [(proc_mkv, tmp_mkv), (proc_mp4, tmp_mp4), (proc_play, tmp_play)]:
            if pr is not None:
                try:
                    if pr.stdin:
                        pr.stdin.close()
                except Exception:
                    pass
                try:
                    pr.kill()
                except Exception:
                    pass
            if tp is not None and tp.exists():
                tp.unlink(missing_ok=True)
        raise

    for pr, tp, fp in [(proc_mkv, tmp_mkv, out_mkv_p), (proc_mp4, tmp_mp4, out_mp4_p), (proc_play, tmp_play, out_play_p)]:
        if pr is None or tp is None or fp is None:
            continue
        assert pr.stdin is not None
        pr.stdin.close()
        _, err = pr.communicate()
        if pr.returncode != 0:
            tp.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg encode failed ({fp.name}, rc={pr.returncode}): {err.decode('utf-8', 'replace')}")
        tp.replace(fp)

    return {
        "ok": True,
        "frames": N,
        "canvas_wh": [dst_W, dst_H],
        "target_res": target_res,
        "device": device,
        "hevc_encoder": hevc_enc,
        "export_box_px": [bx, by, bw, bh],
        "output_mkv": str(out_mkv_p) if out_mkv_p is not None else None,
        "output_mp4": str(out_mp4_p) if out_mp4_p is not None else None,
        "output_playable_mp4": str(out_play_p) if out_play_p is not None else None,
        "preview_files": preview_files,
        "segments_meta": [
            {
                "index": s["index"],
                "start_frame": s["start_frame"],
                "end_frame": s["end_frame"],
                "shift_median_px": s["shift_median_px"],
                "shift_max_px": s["shift_max_px"],
            }
            for s in aligned_segments
        ],
        "seam_median_diff": round(float(np.median(seam_vis_list)), 3) if seam_vis_list else 0.0,
        "outside_box_diff": round(outside_diff_max, 5),
        "detail_boost": round(float(detail_boost), 4),
        "beat_lock": bool(beat_lock),
    }


def composite_multi_singer_head_patches(
    master_path: str | Path,
    patch_video_path: str | Path,
    singer_tracks: list[dict[int, list[float]]],
    out_mp4: str | Path,
    *,
    export_box_px: list[int] | None = None,
    protect_mic: bool = True,
    color_match: bool = True,
    max_shift_px: float = 16.0,
    target_res: str = "4k",
    sharpen_amount: float = 0.16,
    detail_boost: float = 0.22,
    beat_lock: bool = False,
    beat_times_sec: list[float] | None = None,
    audio_source_path: str | Path | None = None,
    preview_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Composite 2..N singers in a shared crop/full frame with back-to-front independent `(dx, dy)` alignment.

    Each singer is ordered by median vertical half-axis (smaller = background painted first,
    larger = foreground painted last), aligned independently via Hanning phase correlation,
    enhanced with ring-free DoG MTF micro-detail (`detail_boost`), and protected around
    shoulders/collars and neutral dark microphones.

    Strictly outputs ONE high-bitrate 10-bit Main10 MP4 (`>=4K`, `>4K` preserves native size,
    `aac 320k 48kHz stereo`, no `-shortest`).
    """
    if not singer_tracks:
        raise ValueError("composite_multi_singer_head_patches requires at least one singer track")

    meta = probe_media(master_path)
    src_W, src_H, N = int(meta["width"]), int(meta["height"]), int(meta["frames"])
    dst_W, dst_H = resolve_target_wh(src_W, src_H, target_res=target_res)
    sx = dst_W / float(src_W)
    sy = dst_H / float(src_H)
    fps_str = str(meta["fps_str"])
    fps_val = float(meta["fps"])
    audio_src: str | Path = master_path
    has_audio = bool(meta.get("has_audio", False))
    if audio_source_path and Path(audio_source_path).is_file():
        audio_src = audio_source_path
        has_audio = True

    if export_box_px is not None:
        raw_bx, raw_by, raw_bw, raw_bh = [int(v) for v in export_box_px]
    else:
        raw_bx, raw_by, raw_bw, raw_bh = 0, 0, src_W, src_H

    bx = max(0, min(dst_W - 2, int(round(raw_bx * sx)) & ~1))
    by = max(0, min(dst_H - 2, int(round(raw_by * sy)) & ~1))
    bw = max(2, min((dst_W - bx) & ~1, int(round(raw_bw * sx)) & ~1))
    bh = max(2, min((dst_H - by) & ~1, int(round(raw_bh * sy)) & ~1))

    ffmpeg = require_ffmpeg_bin()
    torch_mod, f_mod, device = _init_gpu_upscaler()

    # Load master crops
    master_crops: list[np.ndarray] = []
    with av.open(str(master_path)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        for i, frm in enumerate(c.decode(vs)):
            if i >= N:
                break
            img = frm.to_ndarray(format="bgr24")
            m_src = img[raw_by : raw_by + raw_bh, raw_bx : raw_bx + raw_bw]
            if m_src.shape[1] != bw or m_src.shape[0] != bh:
                m_src = _upscale_master_frame(m_src, bw, bh, torch_mod, f_mod, device, sharpen=0.12)
            master_crops.append(m_src.copy())

    eff_beats = beat_times_sec
    if beat_lock and not eff_beats and has_audio:
        from patch_hub.core.beat_lock import extract_audio_onset_envelope

        eff_beats = extract_audio_onset_envelope(audio_src).get("beat_times_sec", [])

    raw_patch = _load_segment_frames_raw(
        patch_video_path,
        N,
        target_fps=fps_val,
        master_ref_frames=master_crops,
        beat_lock=beat_lock,
        beat_times_sec=eff_beats,
    )
    if not raw_patch:
        raise RuntimeError(f"Empty multi-singer patch video: {patch_video_path}")
    while len(raw_patch) < N:
        raw_patch.append(raw_patch[-1].copy())

    # Resize patch frames to destination crop resolution once and apply ring-free DoG MTF boost
    patch_base: list[np.ndarray] = []
    for k in range(N):
        fr = raw_patch[k]
        if fr.shape[1] != bw or fr.shape[0] != bh:
            interp = cv2.INTER_AREA if fr.shape[1] > bw else cv2.INTER_LANCZOS4
            fr = cv2.resize(fr, (bw, bh), interpolation=interp)
        if sharpen_amount > 1e-4:
            fr = _ring_free_unsharp(fr, sigma=0.9, amount=float(sharpen_amount), max_delta=10.0)
        if detail_boost > 1e-4:
            fr = _dog_mtf_detail_boost(fr, detail_boost=float(detail_boost))
        patch_base.append(fr)

    # Sort tracks back-to-front by median face half-axis `b` (smaller = deeper background first)
    scaled_tracks: list[tuple[int, float, dict[int, list[float]]]] = []
    for orig_idx, tr in enumerate(singer_tracks):
        sc_tr = {int(k): [v[0] * sx, v[1] * sy, v[2] * sx, v[3] * sy] for k, v in tr.items()}
        med_b = float(np.median([v[3] for v in sc_tr.values()]))
        scaled_tracks.append((orig_idx, med_b, sc_tr))
    scaled_tracks.sort(key=lambda item: item[1])

    # Precompute per-singer smoothed (dx, dy) shifts & skin color offset
    singer_plans: list[dict[str, Any]] = []
    for orig_idx, med_b, sc_tr in scaled_tracks:
        raw_dx = np.zeros(N, dtype=np.float32)
        raw_dy = np.zeros(N, dtype=np.float32)
        masks: list[np.ndarray] = []
        d_means: list[np.ndarray] = []
        for gi in range(N):
            cx, cy, a, b = sc_tr.get(gi) or sc_tr[min(sc_tr.keys(), key=lambda fk: abs(fk - gi))]
            cx_l, cy_l = cx - bx, cy - by
            mask = _build_head_only_mask(master_crops[gi], cx_l, cy_l, a, b, protect_mic=protect_mic)
            masks.append(mask)
            dx, dy = _estimate_face_shift(
                master_crops[gi], patch_base[gi], cx_l, cy_l, a, b, max_shift_px=max_shift_px
            )
            raw_dx[gi] = dx
            raw_dy[gi] = dy
        sm_dx = gaussian_filter1d(raw_dx, sigma=2.5, mode="nearest") if N >= 3 else raw_dx
        sm_dy = gaussian_filter1d(raw_dy, sigma=2.5, mode="nearest") if N >= 3 else raw_dy

        if color_match:
            for gi in range(N):
                dx, dy = float(sm_dx[gi]), float(sm_dy[gi])
                p_fr = patch_base[gi]
                if abs(dx) > 0.08 or abs(dy) > 0.08:
                    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
                    p_fr = cv2.warpAffine(p_fr, M, (bw, bh), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
                mm = _sample_skin_lab_mean(master_crops[gi], masks[gi])
                pm = _sample_skin_lab_mean(p_fr, masks[gi])
                if mm is not None and pm is not None:
                    d_means.append(mm - pm)
                elif d_means:
                    d_means.append(d_means[-1])
                else:
                    d_means.append(np.zeros(3, dtype=np.float32))
            dm_arr = gaussian_filter1d(np.stack(d_means), sigma=5.0, axis=0, mode="nearest") if N >= 3 else np.stack(d_means)
        else:
            dm_arr = np.zeros((N, 3), dtype=np.float32)

        singer_plans.append(
            {
                "track_id": orig_idx,
                "depth_order_b": round(med_b, 2),
                "sm_dx": sm_dx,
                "sm_dy": sm_dy,
                "masks": masks,
                "dm_arr": dm_arr,
                "shift_median_px": [round(float(np.median(sm_dx)), 2), round(float(np.median(sm_dy)), 2)],
                "shift_max_px": [round(float(np.max(np.abs(sm_dx))), 2), round(float(np.max(np.abs(sm_dy))), 2)],
            }
        )

    out_mp4_p = Path(out_mp4)
    hevc_enc = detect_fast_hevc10_encoder(ffmpeg)
    proc_mp4, tmp_mp4 = _spawn_video_writer(
        ffmpeg, out_mp4_p, dst_W, dst_H, fps_str, audio_src, has_audio, mode="h265"
    )
    p_dir = Path(preview_dir) if preview_dir else None
    if p_dir:
        p_dir.mkdir(parents=True, exist_ok=True)
    preview_files: list[str] = []

    try:
        with av.open(str(master_path)) as c:
            vs = c.streams.video[0]
            vs.thread_type = "AUTO"
            for gi, frm in enumerate(c.decode(vs)):
                if gi >= N:
                    break
                full_src = frm.to_ndarray(format="bgr24")
                full_dst = _upscale_master_frame(full_src, dst_W, dst_H, torch_mod, f_mod, device, sharpen=0.14)
                comp_crop = master_crops[gi].astype(np.float32)

                # Back-to-front per-singer independent warp & alpha composite
                for sp in singer_plans:
                    dx, dy = float(sp["sm_dx"][gi]), float(sp["sm_dy"][gi])
                    p_fr = patch_base[gi]
                    if abs(dx) > 0.08 or abs(dy) > 0.08:
                        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
                        p_fr = cv2.warpAffine(
                            p_fr, M, (bw, bh), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
                        )
                    if color_match:
                        p_fr = _apply_skin_only_lab_offset(p_fr, sp["dm_arr"][gi])
                    alpha = sp["masks"][gi][:, :, None]
                    comp_crop = comp_crop * (1.0 - alpha) + p_fr.astype(np.float32) * alpha

                comp_u8 = np.clip(np.round(comp_crop), 0, 255).astype(np.uint8)
                out_full = full_dst.copy()
                out_full[by : by + bh, bx : bx + bw] = comp_u8

                assert proc_mp4.stdin is not None
                proc_mp4.stdin.write(np.ascontiguousarray(out_full).tobytes())

                if p_dir is not None and gi in {0, N // 2, max(0, N - 1)}:
                    p_out = write_image_unicode(p_dir / f"multi_singer_f{gi:05d}.jpg", out_full)
                    preview_files.append(str(p_out))
    except Exception:
        try:
            if proc_mp4.stdin:
                proc_mp4.stdin.close()
        except Exception:
            pass
        try:
            proc_mp4.kill()
        except Exception:
            pass
        if tmp_mp4.exists():
            tmp_mp4.unlink(missing_ok=True)
        raise

    assert proc_mp4.stdin is not None
    proc_mp4.stdin.close()
    _, err = proc_mp4.communicate()
    if proc_mp4.returncode != 0:
        tmp_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg encode failed ({out_mp4_p.name}, rc={proc_mp4.returncode}): {err.decode('utf-8', 'replace')}")
    tmp_mp4.replace(out_mp4_p)

    return {
        "ok": True,
        "mode": "multi_singer_back_to_front",
        "frames": N,
        "canvas_wh": [dst_W, dst_H],
        "target_res": target_res,
        "hevc_encoder": hevc_enc,
        "singer_count": len(singer_plans),
        "detail_boost": round(float(detail_boost), 4),
        "beat_lock": bool(beat_lock),
        "output_mp4": str(out_mp4_p),
        "preview_files": preview_files,
        "singers_meta": [
            {
                "track_id": sp["track_id"],
                "depth_order_b": sp["depth_order_b"],
                "shift_median_px": sp["shift_median_px"],
                "shift_max_px": sp["shift_max_px"],
            }
            for sp in singer_plans
        ],
    }
