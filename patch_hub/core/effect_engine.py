"""Pure-effect local compositing engine (`effect_only`, zero AI calls).

Implements the 3 built-in pure-effect modes per SPEC §5.3.3:
  1. `alpha_defringe_overlay`: RGBA / ProRes4444 / chroma-keyed foreground over
     master using `v9_matting.build_skeleton_safe_core` +
     `v9_matting.extrapolate_from_core` (or `v9_matting.known_bg_matte_and_unmix`
     when a clean background plate `backdrop_ref` is supplied).
  2. `mask_replace_blend`: Donor video/image composited onto master inside ROI /
     ellipse mask with cosine/Gaussian feathering and color gain/offset match.
  3. `blur_or_box_mask`: Local Gaussian blur, black box, green box, or custom
     RGB box over keyframed/static ROI preserving original audio.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import av
import cv2
import numpy as np

from core.flowpatch_bridge import next_versioned_output_path
from core.media_probe import (
    encode_video_frames,
    probe_media,
    read_image_unicode,
    write_image_unicode,
)
from core.xiufu_modules import boxes
from patch_hub.bootstrap import bootstrap
from patch_hub.config import Settings
from patch_hub.models import ComposeResult, EffectType, JobRecord, PatchMode

bootstrap()


def _import_v9_matting(settings: Settings):
    fp_home = settings.resolved_flowpatch_home
    if fp_home.is_dir():
        fp_str = str(fp_home)
        norm = os.path.normcase(os.path.abspath(fp_str))
        if not any(
            os.path.normcase(os.path.abspath(p or ".")) == norm for p in sys.path
        ):
            sys.path.append(fp_str)
    import v9_matting  # type: ignore

    return v9_matting


def _resolve_rect_for_frame(
    job: JobRecord,
    frame_idx: int,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    if job.roi_keyframes:
        kfs = []
        for kf in sorted(job.roi_keyframes, key=lambda k: k.frame):
            if kf.normalized:
                r = [kf.x * width, kf.y * height, kf.w * width, kf.h * height]
            else:
                r = [kf.x, kf.y, kf.w, kf.h]
            kfs.append({"帧": int(kf.frame), "框": r})
        x, y, w, h = boxes.block_rect({"关键帧": kfs}, frame_idx)
    elif job.roi is not None:
        r = job.roi
        if r.normalized:
            x, y, w, h = r.x * width, r.y * height, r.w * width, r.h * height
        else:
            x, y, w, h = r.x, r.y, r.w, r.h
    else:
        w = max(16.0, width * 0.4)
        h = max(16.0, height * 0.4)
        x = (width - w) * 0.5
        y = (height - h) * 0.5

    x0 = max(0, min(width - 2, int(round(x))))
    y0 = max(0, min(height - 2, int(round(y))))
    x1 = max(x0 + 2, min(width, int(round(x + w))))
    y1 = max(y0 + 2, min(height, int(round(y + h))))
    return x0, y0, x1 - x0, y1 - y0


def _cosine_rect_mask(
    h: int,
    w: int,
    x0: int,
    y0: int,
    rw: int,
    rh: int,
    feather_px: float,
) -> np.ndarray:
    alpha = np.zeros((h, w), dtype=np.float32)
    x1 = x0 + rw
    y1 = y0 + rh
    alpha[y0:y1, x0:x1] = 1.0
    f = float(max(0.0, feather_px))
    if f <= 0.5:
        return alpha

    # Smooth cosine-ramped distance feather inside the ROI border
    inside = (alpha > 0.5).astype(np.uint8)
    dist_in = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    t = np.clip(dist_in / max(f, 1.0), 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)


class _DonorSource:
    """Reads video frames (BGR or BGRA) or static image cleanly."""

    def __init__(self, path: str | Path, target_w: int, target_h: int) -> None:
        self.path = Path(path)
        self.target_w = target_w
        self.target_h = target_h
        self._is_image = self.path.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".tif",
            ".tiff",
            ".bmp",
            ".webp",
        }
        self._static_bgra: np.ndarray | None = None
        self._container: av.container.InputContainer | None = None
        self._iter: Any = None
        self._last_bgra: np.ndarray | None = None
        self.has_alpha = False

        if self._is_image:
            raw = read_image_unicode(self.path, cv2.IMREAD_UNCHANGED)
            if raw.ndim == 2:
                raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGRA)
                self.has_alpha = False
            elif raw.shape[2] == 3:
                alpha_ch = np.full(raw.shape[:2] + (1,), 255, dtype=np.uint8)
                raw = np.concatenate([raw, alpha_ch], axis=2)
                self.has_alpha = False
            else:
                self.has_alpha = True
            self._static_bgra = raw
        else:
            self._container = av.open(str(self.path))
            vs = self._container.streams.video[0]
            vs.thread_type = "AUTO"
            pix_fmt = str(vs.codec_context.pix_fmt or "")
            self.has_alpha = "a" in pix_fmt and (
                "rgba" in pix_fmt or "yuva" in pix_fmt or "bgra" in pix_fmt or "ayuv" in pix_fmt
            )
            self._iter = self._container.decode(vs)

    def get_frame(self, dst_w: int | None = None, dst_h: int | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        tw = dst_w or self.target_w
        th = dst_h or self.target_h

        if self._static_bgra is not None:
            bgra = self._static_bgra
        else:
            assert self._iter is not None
            frm = next(self._iter, None)
            if frm is None:
                bgra = self._last_bgra
                if bgra is None:
                    raise RuntimeError(f"Donor video has 0 frames: {self.path}")
            else:
                if self.has_alpha:
                    bgra = frm.to_ndarray(format="bgra")
                else:
                    bgr = frm.to_ndarray(format="bgr24")
                    bgra = np.concatenate(
                        [bgr, np.full(bgr.shape[:2] + (1,), 255, dtype=np.uint8)],
                        axis=2,
                    )
                self._last_bgra = bgra

        if bgra.shape[1] != tw or bgra.shape[0] != th:
            bgra = cv2.resize(
                bgra,
                (tw, th),
                interpolation=cv2.INTER_AREA if bgra.shape[1] > tw else cv2.INTER_CUBIC,
            )
        bgr_out = bgra[:, :, :3].astype(np.float32)
        alpha_out = (bgra[:, :, 3].astype(np.float32) / 255.0) if self.has_alpha else None
        return bgr_out, alpha_out

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
            self._container = None


def _chroma_key_prob(fg_bgr_f: np.ndarray) -> tuple[np.ndarray, str]:
    """Compute foreground probability [0..1] from green or blue screen plate."""
    b, g, r = fg_bgr_f[:, :, 0], fg_bgr_f[:, :, 1], fg_bgr_f[:, :, 2]
    border_g = float((g[:16, :].mean() - max(b[:16, :].mean(), r[:16, :].mean())))
    border_b = float((b[:16, :].mean() - max(g[:16, :].mean(), r[:16, :].mean())))

    if border_g >= border_b:
        screen = "green"
        excess = g - np.maximum(r, b)
    else:
        screen = "blue"
        excess = b - np.maximum(r, g)

    # excess <= 18 -> foreground (1.0), excess >= 64 -> background (0.0)
    prob = 1.0 - np.clip((excess - 18.0) / 46.0, 0.0, 1.0)
    return prob.astype(np.float32), screen


def _despill_bgr(fg_bgr_f: np.ndarray, screen: str) -> np.ndarray:
    out = fg_bgr_f.copy()
    if screen == "green":
        cap = np.maximum(out[:, :, 0], out[:, :, 2])
        out[:, :, 1] = np.minimum(out[:, :, 1], cap)
    elif screen == "blue":
        cap = np.maximum(out[:, :, 1], out[:, :, 2])
        out[:, :, 0] = np.minimum(out[:, :, 0], cap)
    return out


def _apply_alpha_defringe_overlay(
    master_bgr_f: np.ndarray,
    donor_bgr_f: np.ndarray,
    donor_alpha: np.ndarray | None,
    clean_bg_f: np.ndarray | None,
    v9m: Any,
    roi: tuple[int, int, int, int] | None,
    forced_screen: str | None = None,
) -> np.ndarray:
    h, w = master_bgr_f.shape[:2]

    if donor_alpha is not None:
        prob = np.clip(donor_alpha, 0.0, 1.0).astype(np.float32)
        screen = forced_screen or "none"
    else:
        prob, screen = _chroma_key_prob(donor_bgr_f)

    if clean_bg_f is not None and clean_bg_f.shape[:2] == (h, w):
        alpha_exact, fg_unmix, _ = v9m.known_bg_matte_and_unmix(
            donor_bgr_f, clean_bg_f, prob
        )
        fg_clean = fg_unmix
    else:
        core = v9m.build_skeleton_safe_core(prob, erode_px=3.0, hi_th=0.86, thin_th=0.48)
        fg_ext = v9m.extrapolate_from_core(donor_bgr_f, core)
        if screen != "none":
            fg_ext = _despill_bgr(fg_ext, screen)
        rim = np.clip((0.94 - prob) / 0.36, 0.0, 1.0) * (prob > 0.005)
        fg_clean = donor_bgr_f * (1.0 - rim[:, :, None]) + fg_ext * rim[:, :, None]
        alpha_exact = prob

    if roi is not None:
        x0, y0, rw, rh = roi
        roi_mask = np.zeros((h, w), dtype=np.float32)
        roi_mask[y0 : y0 + rh, x0 : x0 + rw] = 1.0
        alpha_exact = alpha_exact * roi_mask

    comp = master_bgr_f * (1.0 - alpha_exact[:, :, None]) + fg_clean * alpha_exact[:, :, None]
    return np.clip(np.round(comp), 0, 255).astype(np.uint8)


def _apply_mask_replace_blend(
    master_bgr_f: np.ndarray,
    donor_bgr_f: np.ndarray,
    roi: tuple[int, int, int, int],
    feather_px: float,
) -> np.ndarray:
    h, w = master_bgr_f.shape[:2]
    x0, y0, rw, rh = roi
    alpha = _cosine_rect_mask(h, w, x0, y0, rw, rh, feather_px)

    # Color gain + offset match measured on a narrow ring just outside ROI
    ring_out = cv2.dilate(
        (alpha > 0.05).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
    ) > 0
    ring = ring_out & (alpha <= 0.05)

    matched_donor = donor_bgr_f.copy()
    if int(ring.sum()) >= 32:
        for ch in range(3):
            m_vals = master_bgr_f[:, :, ch][ring]
            d_vals = donor_bgr_f[:, :, ch][ring]
            m_std = float(np.std(m_vals))
            d_std = float(np.std(d_vals))
            gain = float(np.clip(m_std / max(d_std, 1.0), 0.75, 1.35)) if d_std > 2.0 else 1.0
            bias = float(np.mean(m_vals) - gain * np.mean(d_vals))
            matched_donor[:, :, ch] = np.clip(
                donor_bgr_f[:, :, ch] * gain + bias, 0.0, 255.0
            )

    comp = master_bgr_f * (1.0 - alpha[:, :, None]) + matched_donor * alpha[:, :, None]
    return np.clip(np.round(comp), 0, 255).astype(np.uint8)


def _apply_blur_or_box_mask(
    master_bgr: np.ndarray,
    job: JobRecord,
    roi: tuple[int, int, int, int],
) -> np.ndarray:
    h, w = master_bgr.shape[:2]
    x0, y0, rw, rh = roi

    box_rgb: list[int] | None = None
    if job.box_color is not None:
        box_rgb = list(job.box_color)
    elif job.patch_mode == PatchMode.BLACK_BOX:
        box_rgb = [0, 0, 0]
    elif job.patch_mode == PatchMode.GREEN_BOX:
        box_rgb = [0, 255, 0]

    if box_rgb is not None:
        out = master_bgr.copy()
        bgr_col = (int(box_rgb[2]), int(box_rgb[1]), int(box_rgb[0]))
        if job.feather_px > 0.5 and job.patch_mode == PatchMode.EFFECT_ONLY:
            alpha = _cosine_rect_mask(h, w, x0, y0, rw, rh, min(job.feather_px, rw * 0.25, rh * 0.25))
            fg = np.full_like(master_bgr, bgr_col, dtype=np.float32)
            comp = master_bgr.astype(np.float32) * (1.0 - alpha[:, :, None]) + fg * alpha[:, :, None]
            return np.clip(np.round(comp), 0, 255).astype(np.uint8)
        out[y0 : y0 + rh, x0 : x0 + rw] = bgr_col
        return out

    sigma = max(1.0, float(job.blur_sigma or 7.0))
    blurred = cv2.GaussianBlur(master_bgr, (0, 0), sigma)
    feather = min(float(job.feather_px or 12.0), rw * 0.25, rh * 0.25)
    alpha = _cosine_rect_mask(h, w, x0, y0, rw, rh, feather)
    comp = (
        master_bgr.astype(np.float32) * (1.0 - alpha[:, :, None])
        + blurred.astype(np.float32) * alpha[:, :, None]
    )
    return np.clip(np.round(comp), 0, 255).astype(np.uint8)


class EffectEngine:
    """Executes the 3 built-in pure-effect modes without any AI generation."""

    @staticmethod
    def run(
        job: JobRecord,
        settings: Settings,
        preview_only: bool = False,
    ) -> ComposeResult:
        effect = job.effect_type or EffectType.BLUR_OR_BOX_MASK
        media_info = job.media_info or probe_media(job.master_path)
        width = int(media_info["width"])
        height = int(media_info["height"])
        total_frames = int(media_info["frames"])
        fps_str = str(media_info["fps_str"])

        job_dir = settings.resolved_projects_root / job.job_id
        preview_dir = job_dir / "preview"
        out_dir = job_dir / "output"
        preview_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        donor_path = job.donor_path or (job.patch_files[0] if job.patch_files else None)
        if effect in (
            EffectType.ALPHA_DEFRINGE_OVERLAY,
            EffectType.MASK_REPLACE_BLEND,
        ) and not donor_path:
            raise ValueError(
                f"effect_type='{effect.value}' requires `donor_path` (or at least one patch file)."
            )

        v9m = (
            _import_v9_matting(settings)
            if effect == EffectType.ALPHA_DEFRINGE_OVERLAY
            else None
        )

        clean_bg_f: np.ndarray | None = None
        if job.backdrop_ref and Path(job.backdrop_ref).is_file():
            bg_bgr = read_image_unicode(job.backdrop_ref, cv2.IMREAD_COLOR)
            if bg_bgr.shape[1] != width or bg_bgr.shape[0] != height:
                bg_bgr = cv2.resize(bg_bgr, (width, height), interpolation=cv2.INTER_CUBIC)
            clean_bg_f = bg_bgr.astype(np.float32)

        sample_ids = sorted({0, total_frames // 2, max(0, total_frames - 1)})
        sample_set = set(sample_ids)
        preview_files: list[str] = []

        donor = _DonorSource(donor_path, width, height) if donor_path else None
        out_path = (
            None
            if preview_only
            else next_versioned_output_path(
                out_dir, f"{Path(job.master_path).stem}_{effect.value}", ext=".mp4"
            )
        )

        def _process_frame(fi: int, master_bgr: np.ndarray) -> np.ndarray:
            roi = _resolve_rect_for_frame(job, fi, width, height)
            if effect == EffectType.ALPHA_DEFRINGE_OVERLAY:
                assert donor is not None and v9m is not None
                if job.roi is not None or job.roi_keyframes:
                    x0, y0, rw, rh = roi
                    d_bgr_f, d_alpha = donor.get_frame(rw, rh)
                    full_d = np.zeros((height, width, 3), dtype=np.float32)
                    full_d[y0 : y0 + rh, x0 : x0 + rw] = d_bgr_f
                    full_a: np.ndarray | None = None
                    forced_screen: str | None = None
                    if d_alpha is not None:
                        full_a = np.zeros((height, width), dtype=np.float32)
                        full_a[y0 : y0 + rh, x0 : x0 + rw] = d_alpha
                    else:
                        prob_roi, forced_screen = _chroma_key_prob(d_bgr_f)
                        full_a = np.zeros((height, width), dtype=np.float32)
                        full_a[y0 : y0 + rh, x0 : x0 + rw] = prob_roi
                    return _apply_alpha_defringe_overlay(
                        master_bgr.astype(np.float32),
                        full_d,
                        full_a,
                        clean_bg_f,
                        v9m,
                        roi,
                        forced_screen=forced_screen,
                    )
                d_bgr_f, d_alpha = donor.get_frame(width, height)
                return _apply_alpha_defringe_overlay(
                    master_bgr.astype(np.float32),
                    d_bgr_f,
                    d_alpha,
                    clean_bg_f,
                    v9m,
                    None,
                )

            if effect == EffectType.MASK_REPLACE_BLEND:
                assert donor is not None
                d_bgr_f, _ = donor.get_frame(width, height)
                return _apply_mask_replace_blend(
                    master_bgr.astype(np.float32),
                    d_bgr_f,
                    roi,
                    job.feather_px,
                )

            return _apply_blur_or_box_mask(master_bgr, job, roi)

        def _record_preview(fi: int, orig_bgr: np.ndarray, comp_bgr: np.ndarray) -> None:
            diff_abs = np.abs(
                comp_bgr.astype(np.int16) - orig_bgr.astype(np.int16)
            ).max(axis=2)
            heat = cv2.applyColorMap(
                np.clip(diff_abs * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO
            )
            p_orig = write_image_unicode(preview_dir / f"ab_orig_{fi:05d}.png", orig_bgr)
            p_comp = write_image_unicode(preview_dir / f"ab_comp_{fi:05d}.png", comp_bgr)
            p_diff = write_image_unicode(preview_dir / f"ab_diff_{fi:05d}.png", heat)
            preview_files.extend([str(p_orig), str(p_comp), str(p_diff)])

        try:
            if preview_only:
                max_target = max(sample_set)
                with av.open(str(job.master_path)) as c:
                    vs = c.streams.video[0]
                    vs.thread_type = "AUTO"
                    for fi, frm in enumerate(c.decode(vs)):
                        if fi > max_target:
                            break
                        orig_bgr = frm.to_ndarray(format="bgr24")
                        comp_bgr = _process_frame(fi, orig_bgr)
                        if fi in sample_set:
                            _record_preview(fi, orig_bgr, comp_bgr)
            else:
                assert out_path is not None

                def _frame_gen():
                    with av.open(str(job.master_path)) as c:
                        vs = c.streams.video[0]
                        vs.thread_type = "AUTO"
                        for fi, frm in enumerate(c.decode(vs)):
                            if fi >= total_frames:
                                break
                            orig_bgr = frm.to_ndarray(format="bgr24")
                            comp_bgr = _process_frame(fi, orig_bgr)
                            if fi in sample_set:
                                _record_preview(fi, orig_bgr, comp_bgr)
                            yield comp_bgr

                encode_video_frames(
                    _frame_gen(),
                    out_path,
                    width,
                    height,
                    fps_str,
                    codec="h264",
                    crf=14,
                    pix_fmt="yuv420p",
                    in_pix_fmt="bgr24",
                    audio_source=job.master_path,
                )
        finally:
            if donor is not None:
                donor.close()

        return ComposeResult(
            engine_used="effect_only",
            output_path=str(out_path) if out_path else None,
            preview_files=preview_files,
            recipe_path=None,
            audit_path=None,
            metrics={
                "effect_type": effect.value,
                "preview_only": preview_only,
                "frames": total_frames,
                "has_audio": bool(media_info.get("has_audio")),
                "known_bg_unmix": clean_bg_f is not None,
            },
        )
