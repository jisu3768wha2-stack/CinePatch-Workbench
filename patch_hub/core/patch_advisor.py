"""Smart shot diagnosis & 3-tier high-pass-rate patch strategy advisor (`PatchHub v2.0`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

from core.media_probe import probe_media
from patch_hub.core.beat_lock import extract_audio_onset_envelope
from patch_hub.core.face_tracker import get_face_tracker
from patch_hub.core.mv_compositor import resolve_target_wh
from patch_hub.core.mv_prompt_spec import ensure_clarity_and_audio_prompt
from patch_hub.models import (
    ComposeEngine,
    PatchMode,
    PatchStrategyTier,
    RoiRect,
    ShotDiagnosis,
)

_LARGE_MOTION_KEYWORDS = (
    "去手",
    "多余的手",
    "遮挡",
    "手臂",
    "肢体",
    "抬手",
    "挥手",
    "穿帮",
    "换手",
    "hand",
    "arm",
    "remove hand",
    "occlusion",
)

_RETRYABLE_REJECTION_PATTERNS = (
    "as29s",
    "[5]",
    "content policy",
    "safety",
    "moderation",
    "rejected",
    "refused",
    "violation",
    "unsafe",
    "风控",
    "审核",
    "拦截",
    "拒审",
    "违规",
    "敏感",
    "无法生成",
    "生成失败",
    "something went wrong",
    "try again",
)


def is_retryable_rejection(error_text: str) -> bool:
    """Detect Flow/cloud moderation or transient rejection errors suitable for Tier 2/3 escalation."""
    low = (error_text or "").strip().lower()
    if not low:
        return False
    return any(tok in low for tok in _RETRYABLE_REJECTION_PATTERNS)


def expand_roi_rect(roi: RoiRect | None, ratio: float, width: int, height: int) -> RoiRect | None:
    """Expand an ROI around its center by `ratio`, clamped cleanly inside frame bounds."""
    if roi is None or ratio <= 1.001:
        return roi
    if roi.normalized:
        cx = roi.x + roi.w * 0.5
        cy = roi.y + roi.h * 0.5
        nw = min(1.0, roi.w * ratio)
        nh = min(1.0, roi.h * ratio)
        nx = max(0.0, min(1.0 - nw, cx - nw * 0.5))
        ny = max(0.0, min(1.0 - nh, cy - nh * 0.5))
        return RoiRect(x=round(nx, 6), y=round(ny, 6), w=round(nw, 6), h=round(nh, 6), normalized=True)
    cx = roi.x + roi.w * 0.5
    cy = roi.y + roi.h * 0.5
    nw = min(float(width), roi.w * ratio)
    nh = min(float(height), roi.h * ratio)
    nx = max(0.0, min(float(width) - nw, cx - nw * 0.5))
    ny = max(0.0, min(float(height) - nh, cy - nh * 0.5))
    return RoiRect(x=round(nx, 2), y=round(ny, 2), w=round(nw, 2), h=round(nh, 2), normalized=False)


def _roi_to_px_bounds(roi: RoiRect | None, width: int, height: int) -> tuple[int, int, int, int] | None:
    if roi is None:
        return None
    if roi.normalized:
        x0 = max(0, min(width - 1, int(round(roi.x * width))))
        y0 = max(0, min(height - 1, int(round(roi.y * height))))
        x1 = max(x0 + 1, min(width, int(round((roi.x + roi.w) * width))))
        y1 = max(y0 + 1, min(height, int(round((roi.y + roi.h) * height))))
    else:
        x0 = max(0, min(width - 1, int(round(roi.x))))
        y0 = max(0, min(height - 1, int(round(roi.y))))
        x1 = max(x0 + 1, min(width, int(round(roi.x + roi.w))))
        y1 = max(y0 + 1, min(height, int(round(roi.y + roi.h))))
    return (x0, y0, x1, y1)


def _sample_shot_frames(
    master_path: str | Path,
    total_frames: int,
    max_samples: int = 8,
) -> list[tuple[int, np.ndarray]]:
    """Sample evenly spaced frames for fast face count, sharpness, and motion diagnosis."""
    if total_frames <= 0:
        return []
    count = max(1, min(max_samples, total_frames))
    if count == 1:
        want = {0}
    else:
        want = {int(round(i * (total_frames - 1) / float(count - 1))) for i in range(count)}
    out: list[tuple[int, np.ndarray]] = []
    with av.open(str(master_path)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        for idx, frm in enumerate(c.decode(vs)):
            if idx in want:
                out.append((idx, frm.to_ndarray(format="bgr24")))
                if len(out) >= len(want):
                    break
    return out


def _pick_sharpest_frame(samples: list[tuple[int, np.ndarray]], roi_px: tuple[int, int, int, int] | None) -> int:
    if not samples:
        return 0
    best_idx = samples[0][0]
    best_score = -1.0
    for idx, bgr in samples:
        sub = bgr
        if roi_px is not None:
            x0, y0, x1, y1 = roi_px
            sub = bgr[y0:y1, x0:x1]
        if sub.size == 0:
            continue
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if score > best_score:
            best_score = score
            best_idx = idx
    return int(best_idx)


def _estimate_large_motion(
    samples: list[tuple[int, np.ndarray]],
    roi_px: tuple[int, int, int, int] | None,
    prompt: str,
) -> tuple[bool, float]:
    low_prompt = (prompt or "").lower()
    if any(k in low_prompt for k in _LARGE_MOTION_KEYWORDS):
        return True, 1.0
    if len(samples) < 2:
        return False, 0.0
    diffs: list[float] = []
    for (_, a), (_, b) in zip(samples[:-1], samples[1:]):
        sa = a[roi_px[1] : roi_px[3], roi_px[0] : roi_px[2]] if roi_px else a
        sb = b[roi_px[1] : roi_px[3], roi_px[0] : roi_px[2]] if roi_px else b
        if sa.size == 0 or sb.size == 0 or sa.shape != sb.shape:
            continue
        ga = cv2.cvtColor(sa, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gb = cv2.cvtColor(sb, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diffs.append(float(np.mean(np.abs(gb - ga))) / 255.0)
    score = max(diffs) if diffs else 0.0
    return score >= 0.11, round(score, 4)


def build_escalation_ladder(
    *,
    multi_singer: bool,
    large_motion: bool,
    recommended_prompt: str,
    beat_lock_recommended: bool,
) -> list[PatchStrategyTier]:
    """Build the 3-tier high-pass-rate Flow/AI patch escalation ladder (`copies=1` strictly)."""
    tier1 = PatchStrategyTier(
        tier=1,
        name="16:9 稳像超采 + clean_lead_blur（默认推荐）",
        description=(
            "稳像裁切 16:9 超采输入，前后追加 0.35s/0.25s 干净引导帧 + 余弦光学高斯模糊，"
            "绑定清晰参考帧与合规提示词，单抽省额度。"
        ),
        patch_mode=PatchMode.CLEAN_LEAD_BLUR,
        keep_agent=False,
        roi_expand_ratio=1.0,
        backoff_range_sec=[0.0, 0.0],
        mask_color_hex=None,
        copies=1,
        prompt_hint=(
            "必含「让画面变清晰」+「保持原音频不变」"
            + (" + 启用 Beat-Lock 重拍对齐" if beat_lock_recommended else "")
        ),
        trigger_condition="首抽默认策略",
    )
    tier2 = PatchStrategyTier(
        tier=2,
        name="keepAgent 护航 + 适度扩框 + 防风控退避重试",
        description=(
            "遇多人脸或云端风控拒审（如 as29s [5]）时自动切换 keepAgent=True，"
            "ROI 适度外扩 18% 并随机退避 10~13 秒后单抽重试 1 次。"
            + ("（当前为多人同框镜头，建议关注此梯队）" if multi_singer else "")
        ),
        patch_mode=PatchMode.CLEAN_LEAD_BLUR,
        keep_agent=True,
        roi_expand_ratio=1.18,
        backoff_range_sec=[10.0, 13.0],
        mask_color_hex=None,
        copies=1,
        prompt_hint=recommended_prompt[:120],
        trigger_condition="首抽触发风控拒审（如 as29s [5]）或多人脸校验失败",
    )
    tier3 = PatchStrategyTier(
        tier=3,
        name="跟踪纯绿框 #00FF00 / 黑框 #000000 遮盖重绘",
        description=(
            "大幅度肢体动作、去手或原画强惯性难以靠模糊消除时，"
            "切换跟踪纯绿框 #00FF00（或高反差黑框 #000000）遮盖目标区域后提交重绘。"
        ),
        patch_mode=PatchMode.GREEN_BOX if not large_motion else PatchMode.BLACK_BOX,
        keep_agent=True,
        roi_expand_ratio=1.24,
        backoff_range_sec=[10.0, 13.0],
        mask_color_hex="#000000" if large_motion else "#00FF00",
        copies=1,
        prompt_hint="纯色遮盖框局部重绘，锁定原音频与未遮盖区域口型和光影，让画面变清晰",
        trigger_condition="大幅度肢体/去手穿帮，或 Tier 2 仍受原画惯性影响",
    )
    return [tier1, tier2, tier3]


def diagnose_shot(
    master_path: str | Path,
    roi: RoiRect | dict[str, Any] | None = None,
    prompt: str = "",
    audio_source_path: str | Path | None = None,
    reference_image_path: str | Path | None = None,
) -> ShotDiagnosis:
    """Inspect a master shot and return optimal v2.0 prep/generation/compose parameters."""
    master_p = Path(master_path)
    meta = probe_media(master_p)
    width = int(meta["width"])
    height = int(meta["height"])
    fps = float(meta["fps"])
    fps_str = str(meta["fps_str"])
    frames = int(meta["frames"])
    duration_sec = round(float(meta.get("duration_s") or (frames / max(fps, 1e-6))), 3)
    has_audio = bool(meta.get("has_audio", False))

    parsed_roi: RoiRect | None = None
    if isinstance(roi, RoiRect):
        parsed_roi = roi
    elif isinstance(roi, dict):
        parsed_roi = RoiRect.model_validate(roi)
    roi_px = _roi_to_px_bounds(parsed_roi, width, height)

    # 1. Output resolution policy: min 4K; >4K preserves native dimensions
    if width > 3840 or height > 2160:
        dst_w, dst_h = (max(2, width & ~1), max(2, height & ~1))
        target_res_label = "native_gt_4k"
    else:
        dst_w, dst_h = resolve_target_wh(width, height, target_res="4k")
        target_res_label = "4k"

    # 2. Frame rate policy: >25fps recommends duration-preserving 24fps decimation
    fps_24_decimate = fps > 25.0
    decimate_reason = (
        f"原片 {fps:.2f}fps > 25fps，推荐保时长抽帧至 24fps 匹配 Flow 原生帧率，成片再经摇镜补偿映射回原帧率"
        if fps_24_decimate
        else f"原片 {fps:.2f}fps 已适配 Flow 帧率，无需抽帧"
    )

    # 3. Sample frames for in-process YuNet face counting, sharpness & motion checks
    samples = _sample_shot_frames(master_p, frames, max_samples=8)
    tracker = get_face_tracker()
    best_face_boxes: list[dict[str, Any]] = []
    max_faces = 0
    used_backend = tracker.backend
    for _, bgr in samples:
        dets = tracker.detect_frame(
            bgr,
            roi_px=roi_px,
            allow_skin_fallback=True,
            allow_geometric_fallback=False,
        )
        if len(dets) > max_faces:
            max_faces = len(dets)
            best_face_boxes = [d.to_dict() for d in dets]
            used_backend = dets[0].backend if dets else used_backend

    multi_singer_align = max_faces >= 2
    ref_frame_idx = _pick_sharpest_frame(samples, roi_px)
    large_motion, motion_score = _estimate_large_motion(samples, roi_px, prompt)

    # 4. Beat-lock audio transient analysis (prefer external audio stem when provided)
    eff_audio_path: str | None = None
    if audio_source_path and Path(audio_source_path).is_file():
        eff_audio_path = str(audio_source_path)
    elif has_audio:
        eff_audio_path = str(master_p)

    beat_info: dict[str, Any] = {
        "beat_strength": 0.0,
        "beat_count": 0,
        "beat_times_sec": [],
        "estimated_bpm": None,
    }
    if eff_audio_path is not None:
        beat_info = extract_audio_onset_envelope(eff_audio_path)

    beat_strength = float(beat_info.get("beat_strength") or 0.0)
    beat_count = int(beat_info.get("beat_count") or 0)
    beat_lock_recommended = bool(beat_count >= 2 and beat_strength >= 0.35)

    # 5. Compliant prompt, recommended mode & 3-tier escalation ladder
    recommended_prompt = ensure_clarity_and_audio_prompt(prompt)
    recommended_aspect = "16:9" if width >= height else "9:16"
    recommended_duration_sec = int(max(3, min(10, round(duration_sec + 0.6))))

    risk_flags: list[str] = []
    if fps_24_decimate:
        risk_flags.append("high_fps_decimate_24")
    if multi_singer_align:
        risk_flags.append("multi_face_risk_as29s")
    if large_motion:
        risk_flags.append(f"large_motion_{motion_score:.2f}")
    if beat_lock_recommended:
        risk_flags.append("strong_beat_transients")
    if not eff_audio_path:
        risk_flags.append("no_audio_stream")

    recommended_mode = PatchMode.CLEAN_LEAD_BLUR
    if large_motion and any(k in (prompt or "").lower() for k in _LARGE_MOTION_KEYWORDS):
        recommended_mode = PatchMode.GREEN_BOX
    elif max_faces >= 1 and not large_motion:
        recommended_mode = PatchMode.CLEAN_LEAD_BLUR

    recommended_engine = ComposeEngine.FLOWPATCH_V9
    if duration_sec > 9.5:
        recommended_engine = ComposeEngine.XIUFU

    ladder = build_escalation_ladder(
        multi_singer=multi_singer_align,
        large_motion=large_motion,
        recommended_prompt=recommended_prompt,
        beat_lock_recommended=beat_lock_recommended,
    )

    parts = [
        f"{width}x{height}@{fps:.2f}fps ({duration_sec:.2f}s)",
        f"输出→{dst_w}x{dst_h} ({'4K' if target_res_label == '4k' else '原生>4K'})",
        f"人脸:{max_faces}" + ("（多人独立对齐）" if multi_singer_align else ""),
    ]
    if fps_24_decimate:
        parts.append("建议 30→24fps 保时长抽帧")
    if beat_lock_recommended:
        bpm_txt = f" ~{beat_info['estimated_bpm']}BPM" if beat_info.get("estimated_bpm") else ""
        parts.append(f"建议 Beat-Lock ({beat_count} 拍{bpm_txt})")
    if large_motion:
        parts.append("检测到大幅动作，准备 Tier 3 遮盖框策略")

    return ShotDiagnosis(
        master_path=str(master_p),
        width=width,
        height=height,
        fps=round(fps, 4),
        fps_str=fps_str,
        frames=frames,
        duration_sec=duration_sec,
        has_audio=has_audio or bool(eff_audio_path),
        audio_source_path=eff_audio_path,
        target_width=dst_w,
        target_height=dst_h,
        target_res_label=target_res_label,
        fps_24_decimate=fps_24_decimate,
        decimate_reason=decimate_reason,
        face_count=max_faces,
        face_boxes=best_face_boxes,
        multi_singer_align=multi_singer_align,
        face_detector_backend=used_backend,
        beat_lock_recommended=beat_lock_recommended,
        beat_strength=round(beat_strength, 4),
        beat_count=beat_count,
        estimated_bpm=beat_info.get("estimated_bpm"),
        beat_times_sec=list(beat_info.get("beat_times_sec") or [])[:64],
        recommended_patch_mode=recommended_mode,
        recommended_compose_engine=recommended_engine,
        recommended_aspect=recommended_aspect,
        recommended_duration_sec=recommended_duration_sec,
        recommended_copies=1,
        recommended_prompt=recommended_prompt,
        recommended_reference_frame=ref_frame_idx,
        recommended_reference_image=str(reference_image_path) if reference_image_path else None,
        clean_lead_in_sec=0.35,
        clean_lead_out_sec=0.25,
        large_motion_detected=large_motion,
        risk_flags=risk_flags,
        summary=" | ".join(parts),
        escalation_ladder=ladder,
    )
