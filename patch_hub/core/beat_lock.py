"""Audio Beat-Lock transient alignment & pan-compensated frame rate remapping.

Extracts spectral-flux onset envelopes from an external audio file (preferred) or
the master video via PyAV, detects local motion-velocity peaks in the AI patch,
and computes a monotone piecewise-linear time map that locks strikes/gestures onto
downbeats without breaking temporal ordering. Also provides pan-compensated
`24fps -> 30fps` (or arbitrary target fps) frame remapping via phase correlation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def _load_audio_mono(media_path: str | Path, target_sr: int = 22050) -> tuple[np.ndarray, int]:
    """Decode audio stream to float32 mono waveform using PyAV (zero external CLI)."""
    p = Path(media_path)
    if not p.is_file():
        return np.zeros(0, dtype=np.float32), target_sr
    chunks: list[np.ndarray] = []
    try:
        with av.open(str(p)) as container:
            if not container.streams.audio:
                return np.zeros(0, dtype=np.float32), target_sr
            astream = container.streams.audio[0]
            resampler = av.audio.resampler.AudioResampler(
                format="fltp",
                layout="mono",
                rate=target_sr,
            )
            for frame in container.decode(astream):
                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray()
                    if arr.ndim > 1:
                        arr = arr[0]
                    chunks.append(np.asarray(arr, dtype=np.float32))
            for rf in resampler.resample(None):
                arr = rf.to_ndarray()
                if arr.ndim > 1:
                    arr = arr[0]
                chunks.append(np.asarray(arr, dtype=np.float32))
    except Exception:
        return np.zeros(0, dtype=np.float32), target_sr
    if not chunks:
        return np.zeros(0, dtype=np.float32), target_sr
    return np.concatenate(chunks, axis=0), target_sr


def extract_audio_onset_envelope(
    media_path: str | Path,
    *,
    sr: int = 22050,
    n_fft: int = 1024,
    hop_length: int = 512,
    min_beat_gap_sec: float = 0.24,
    peak_z_threshold: float = 1.25,
) -> dict[str, Any]:
    """Extract STFT Spectral Flux onset envelope and beat peak times from audio/video."""
    y, actual_sr = _load_audio_mono(media_path, target_sr=sr)
    if y.size < n_fft:
        return {
            "has_audio": False,
            "times_sec": [],
            "onset_envelope": [],
            "beat_times_sec": [],
            "beat_strength": 0.0,
            "beat_count": 0,
            "estimated_bpm": None,
        }

    # Normalize audio amplitude gently so quiet stems still reveal drum transients
    peak_amp = float(np.max(np.abs(y)))
    if peak_amp < 1e-5:
        return {
            "has_audio": True,
            "times_sec": [],
            "onset_envelope": [],
            "beat_times_sec": [],
            "beat_strength": 0.0,
            "beat_count": 0,
            "estimated_bpm": None,
        }
    y = y / peak_amp

    n_frames = 1 + (y.size - n_fft) // hop_length
    if n_frames < 4:
        return {
            "has_audio": True,
            "times_sec": [],
            "onset_envelope": [],
            "beat_times_sec": [],
            "beat_strength": 0.0,
            "beat_count": 0,
            "estimated_bpm": None,
        }

    win = np.hanning(n_fft).astype(np.float32)
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop_length)[:, None]
    framed = y[idx] * win[None, :]
    mag = np.abs(np.fft.rfft(framed, axis=1)).astype(np.float32)
    # Log-compression emphasizes percussive attacks across low/mid bands
    log_mag = np.log1p(12.0 * mag)
    diff = np.maximum(0.0, np.diff(log_mag, axis=0, prepend=log_mag[:1]))
    flux = np.mean(diff, axis=1).astype(np.float32)
    flux_sm = gaussian_filter1d(flux, sigma=1.2, mode="nearest")

    mu = float(np.mean(flux_sm))
    sd = float(np.std(flux_sm))
    if sd < 1e-6:
        return {
            "has_audio": True,
            "times_sec": (np.arange(n_frames) * hop_length / float(actual_sr)).round(4).tolist(),
            "onset_envelope": flux_sm.round(5).tolist(),
            "beat_times_sec": [],
            "beat_strength": 0.0,
            "beat_count": 0,
            "estimated_bpm": None,
        }

    z_env = (flux_sm - mu) / sd
    min_gap_frames = max(1, int(round(min_beat_gap_sec * actual_sr / float(hop_length))))
    beat_indices: list[int] = []
    for i in range(1, len(z_env) - 1):
        val = float(z_env[i])
        if val < peak_z_threshold:
            continue
        if val >= float(z_env[i - 1]) and val >= float(z_env[i + 1]):
            if not beat_indices or (i - beat_indices[-1]) >= min_gap_frames:
                beat_indices.append(i)
            elif val > float(z_env[beat_indices[-1]]):
                beat_indices[-1] = i

    times = (np.arange(n_frames) * hop_length) / float(actual_sr)
    beat_times = [round(float(times[i]), 4) for i in beat_indices]
    beat_strength = float(np.clip(np.max(z_env) / 5.0, 0.0, 1.0)) if z_env.size else 0.0

    estimated_bpm: float | None = None
    if len(beat_times) >= 2:
        intervals = np.diff(np.asarray(beat_times, dtype=np.float64))
        valid = intervals[(intervals >= 0.25) & (intervals <= 1.5)]
        if valid.size > 0:
            med_ibi = float(np.median(valid))
            if med_ibi > 1e-3:
                estimated_bpm = round(60.0 / med_ibi, 1)

    return {
        "has_audio": True,
        "times_sec": np.round(times, 4).tolist(),
        "onset_envelope": np.round(flux_sm, 5).tolist(),
        "beat_times_sec": beat_times,
        "beat_strength": round(beat_strength, 4),
        "beat_count": len(beat_times),
        "estimated_bpm": estimated_bpm,
    }


def extract_motion_velocity_peaks(
    video_path: str | Path | list[np.ndarray],
    *,
    fps: float | None = None,
    roi_px: tuple[int, int, int, int] | list[int] | None = None,
    min_peak_gap_sec: float = 0.25,
    peak_z_threshold: float = 1.0,
) -> dict[str, Any]:
    """Compute frame-to-frame motion energy curve and hit/gesture velocity peak timestamps."""
    grays: list[np.ndarray] = []
    eff_fps = float(fps) if fps and fps > 0 else 24.0

    if isinstance(video_path, list):
        for bgr in video_path:
            sub = bgr
            if roi_px is not None and len(roi_px) == 4:
                x0, y0, x1, y1 = [int(v) for v in roi_px]
                sub = bgr[max(0, y0) : min(bgr.shape[0], y1), max(0, x0) : min(bgr.shape[1], x1)]
            g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub
            if max(g.shape[:2]) > 320:
                sc = 320.0 / float(max(g.shape[:2]))
                g = cv2.resize(g, (max(8, int(g.shape[1] * sc)), max(8, int(g.shape[0] * sc))))
            grays.append(g.astype(np.float32))
    else:
        with av.open(str(video_path)) as c:
            vs = c.streams.video[0]
            vs.thread_type = "AUTO"
            rate = vs.average_rate or vs.guessed_rate
            if fps is None and rate is not None and float(rate) > 0:
                eff_fps = float(rate)
            for frm in c.decode(vs):
                bgr = frm.to_ndarray(format="bgr24")
                sub = bgr
                if roi_px is not None and len(roi_px) == 4:
                    x0, y0, x1, y1 = [int(v) for v in roi_px]
                    sub = bgr[max(0, y0) : min(bgr.shape[0], y1), max(0, x0) : min(bgr.shape[1], x1)]
                g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
                if max(g.shape[:2]) > 320:
                    sc = 320.0 / float(max(g.shape[:2]))
                    g = cv2.resize(g, (max(8, int(g.shape[1] * sc)), max(8, int(g.shape[0] * sc))))
                grays.append(g.astype(np.float32))

    n = len(grays)
    if n < 3:
        return {"fps": eff_fps, "velocity": [], "peak_times_sec": [], "peak_frames": []}

    vel = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        vel[i] = float(np.mean(np.abs(grays[i] - grays[i - 1])))
    vel_sm = gaussian_filter1d(vel, sigma=1.1, mode="nearest")
    mu = float(np.mean(vel_sm))
    sd = float(np.std(vel_sm))

    peak_frames: list[int] = []
    if sd > 1e-5:
        z = (vel_sm - mu) / sd
        min_gap = max(1, int(round(min_peak_gap_sec * eff_fps)))
        for i in range(1, n - 1):
            if float(z[i]) < peak_z_threshold:
                continue
            if float(z[i]) >= float(z[i - 1]) and float(z[i]) >= float(z[i + 1]):
                if not peak_frames or (i - peak_frames[-1]) >= min_gap:
                    peak_frames.append(i)
                elif float(z[i]) > float(z[peak_frames[-1]]):
                    peak_frames[-1] = i

    return {
        "fps": round(eff_fps, 4),
        "velocity": np.round(vel_sm, 4).tolist(),
        "peak_frames": peak_frames,
        "peak_times_sec": [round(f / max(eff_fps, 1e-6), 4) for f in peak_frames],
    }


def compute_piecewise_beat_lock_map(
    n_patch_frames: int,
    patch_fps: float,
    n_target_frames: int,
    target_fps: float,
    motion_peaks_sec: list[float],
    beat_times_sec: list[float],
    *,
    max_shift_sec: float = 0.35,
) -> list[int]:
    """Compute a monotone piecewise-linear target->patch frame map locking motion peaks to audio beats."""
    n_p = max(1, int(n_patch_frames))
    n_t = max(1, int(n_target_frames))
    p_fps = max(1e-3, float(patch_fps))
    t_fps = max(1e-3, float(target_fps))
    patch_dur = max(1e-4, (n_p - 1) / p_fps)
    target_dur = max(1e-4, (n_t - 1) / t_fps)

    # Anchor start and end strictly so duration never truncates or loops
    anchors_t: list[float] = [0.0]
    anchors_p: list[float] = [0.0]

    # Greedy monotone matching from each patch motion peak to nearest beat within max_shift_sec
    last_t = 0.0
    last_p = 0.0
    for mp in sorted(float(x) for x in motion_peaks_sec):
        if mp <= last_p + 0.05 or mp >= patch_dur - 0.05:
            continue
        # Nominal target time corresponding to this patch peak
        nom_t = mp * (target_dur / patch_dur)
        best_b: float | None = None
        best_d = max_shift_sec + 1e-9
        for bt in beat_times_sec:
            bf = float(bt)
            if bf <= last_t + 0.05 or bf >= target_dur - 0.05:
                continue
            d = abs(bf - nom_t)
            if d < best_d:
                best_d = d
                best_b = bf
        if best_b is not None:
            anchors_t.append(best_b)
            anchors_p.append(mp)
            last_t = best_b
            last_p = mp

    anchors_t.append(target_dur)
    anchors_p.append(patch_dur)

    target_times = np.arange(n_t, dtype=np.float64) / t_fps
    mapped_p_times = np.interp(target_times, np.asarray(anchors_t), np.asarray(anchors_p))
    mapped_idx = np.clip(np.round(mapped_p_times * p_fps).astype(np.int64), 0, n_p - 1)
    # Enforce monotonicity
    mapped_idx = np.maximum.accumulate(mapped_idx)
    return [int(v) for v in mapped_idx.tolist()]


def _estimate_global_pan(ref_bgr: np.ndarray, cur_bgr: np.ndarray, max_shift: float = 24.0) -> tuple[float, float]:
    """Estimate global camera pan `(dx, dy)` between two frames via Hanning phase correlation."""
    g0 = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if g0.shape != g1.shape:
        g1 = cv2.resize(g1, (g0.shape[1], g0.shape[0]), interpolation=cv2.INTER_AREA)
    # Downscale for speed and noise robustness
    if max(g0.shape[:2]) > 384:
        sc = 384.0 / float(max(g0.shape[:2]))
        nw, nh = max(32, int(g0.shape[1] * sc)), max(32, int(g0.shape[0] * sc))
        g0_s = cv2.resize(g0, (nw, nh), interpolation=cv2.INTER_AREA)
        g1_s = cv2.resize(g1, (nw, nh), interpolation=cv2.INTER_AREA)
        inv = 1.0 / sc
    else:
        g0_s, g1_s, inv = g0, g1, 1.0
    win = cv2.createHanningWindow((g0_s.shape[1], g0_s.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(g1_s, g0_s, win)
    if resp < 0.08 or not np.isfinite(dx) or not np.isfinite(dy):
        return 0.0, 0.0
    return (
        float(np.clip(dx * inv, -max_shift, max_shift)),
        float(np.clip(dy * inv, -max_shift, max_shift)),
    )


def remap_fps_with_pan_compensation(
    patch_frames: list[np.ndarray],
    patch_fps: float,
    target_frames: int,
    target_fps: float,
    *,
    master_frames: list[np.ndarray] | None = None,
    frame_map: list[int] | None = None,
    pan_compensate: bool = True,
    max_pan_px: float = 20.0,
) -> list[np.ndarray]:
    """Map `patch_frames` (`patch_fps`, e.g. 24fps) to `target_frames` (`target_fps`, e.g. 30fps) without pan judder."""
    if not patch_frames:
        return []
    n_p = len(patch_frames)
    n_t = max(1, int(target_frames))
    p_fps = max(1e-3, float(patch_fps))
    t_fps = max(1e-3, float(target_fps))

    if frame_map is not None and len(frame_map) == n_t:
        indices = [max(0, min(n_p - 1, int(i))) for i in frame_map]
    else:
        indices = [
            max(0, min(n_p - 1, int(round((k / t_fps) * p_fps))))
            for k in range(n_t)
        ]

    out: list[np.ndarray] = []
    for k, src_i in enumerate(indices):
        fr = patch_frames[src_i]
        # When holding/duplicating a frame across a moving camera pan, compensate sub-pixel pan shift
        if (
            pan_compensate
            and master_frames is not None
            and k < len(master_frames)
            and k > 0
            and indices[k] == indices[k - 1]
        ):
            dx, dy = _estimate_global_pan(master_frames[k], master_frames[k - 1], max_shift=max_pan_px)
            if abs(dx) > 0.15 or abs(dy) > 0.15:
                h, w = fr.shape[:2]
                M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
                fr = cv2.warpAffine(
                    fr,
                    M,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
        out.append(fr)
    return out
