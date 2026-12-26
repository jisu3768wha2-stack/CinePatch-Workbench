"""Unified composition and verification runner (`flowpatch_v9`, `xiufu`, `effect_only`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

from core import flowpatch_bridge
from core.media_probe import probe_media, read_frame_bgr, write_image_unicode
from core.xiufu_modules import (
    compose as xiufu_compose,
    plat as xiufu_plat,
    qc as xiufu_qc,
    solve as xiufu_solve,
)
from patch_hub.bootstrap import bootstrap
from patch_hub.config import Settings
from patch_hub.core.effect_engine import EffectEngine
from patch_hub.core.router import SmartRouter
from patch_hub.models import (
    ComposeEngine,
    ComposeResult,
    JobRecord,
    PatchMode,
    PrepResult,
    VerifyResult,
)

bootstrap()


def _load_prep_manifest(job: JobRecord, settings: Settings) -> PrepResult | None:
    if job.prep_result is not None:
        return job.prep_result
    manifest = settings.resolved_projects_root / job.job_id / "prep" / "prep_manifest.json"
    if manifest.is_file():
        try:
            return PrepResult.model_validate(
                json.loads(manifest.read_text(encoding="utf-8"))
            )
        except Exception:
            return None
    return None


def _build_xiufu_export_archive(
    job: JobRecord,
    media_info: dict[str, Any],
    prep: PrepResult | None,
) -> list[dict[str, Any]]:
    """Build a `recognize.py`-compatible `导出档案` entry when prep segments exist."""
    if prep is None or not prep.segments:
        return []
    w = int(media_info["width"])
    h = int(media_info["height"])
    fps_str = str(media_info["fps_str"])
    orient = "竖" if h > w else "横"
    out_dim = [1080, 1920] if orient == "竖" else [1920, 1080]
    ratio_w, ratio_h = (9, 16) if orient == "竖" else (16, 9)
    k = min(w // ratio_w, h // ratio_h)
    bw, bh = ratio_w * k, ratio_h * k
    bx = max(0, (w - bw) // 2)
    by = max(0, (h - bh) // 2)
    box = [bx, by, bw, bh]
    scale = bw / float(out_dim[0])
    tf = {
        "缩放": scale,
        "旋转": 0.0,
        "tx": bx + 0.5 * (scale - 1.0),
        "ty": by + 0.5 * (scale - 1.0),
    }

    seg0 = prep.segments[0]
    if seg0.box_px:
        rx, ry, rw, rh = [float(v) for v in seg0.box_px]
    elif job.roi is not None:
        r = job.roi
        if r.normalized:
            rx, ry, rw, rh = r.x * w, r.y * h, r.w * w, r.h * h
        else:
            rx, ry, rw, rh = r.x, r.y, r.w, r.h
    else:
        rx, ry, rw, rh = w * 0.25, h * 0.25, w * 0.5, h * 0.5

    segs_rec = []
    for s in prep.segments:
        if not s.video_path:
            continue
        n_fr = max(1, s.end_frame - s.start_frame + 1)
        segs_rec.append(
            {
                "段": s.index + 1,
                "文件": s.video_path,
                "起帧": s.start_frame,
                "止帧": s.end_frame,
                "帧数": n_fr,
                "时长": s.duration_sec,
            }
        )
    if not segs_rec:
        return []

    return [
        {
            "编号": 1,
            "平台": "Flow" if "flow" in job.target_platform.lower() else "H3",
            "方向": orient,
            "框": box,
            "输出尺寸": out_dim,
            "变换": tf,
            "帧率": fps_str,
            "入点": prep.segments[0].start_frame,
            "出点": prep.segments[-1].end_frame,
            "段": segs_rec,
            "颜色块": [
                {
                    "编号": 1,
                    "颜色": "绿",
                    "RGB": [0, 255, 0],
                    "关键帧": [{"帧": None, "框": [rx, ry, rw, rh]}],
                }
            ],
        }
    ]


def _fallback_xiufu_cfg(
    job: JobRecord,
    media_info: dict[str, Any],
    prep: PrepResult | None,
    codec: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministic fallback `xiufu` compose cfg when `solve.run` cannot converge."""
    w = int(media_info["width"])
    h = int(media_info["height"])
    n_frames = int(media_info["frames"])
    patches = list(job.patch_files)
    if not patches:
        raise ValueError("xiufu compositor requires at least one patch file in job.patch_files")

    # Resolve ROI in pixel coords
    if job.roi is not None:
        r = job.roi
        if r.normalized:
            rx, ry, rw, rh = r.x * w, r.y * h, r.w * w, r.h * h
        else:
            rx, ry, rw, rh = r.x, r.y, r.w, r.h
    elif prep and prep.segments and prep.segments[0].box_px:
        rx, ry, rw, rh = [float(v) for v in prep.segments[0].box_px]
    else:
        rx, ry, rw, rh = w * 0.25, h * 0.25, w * 0.5, h * 0.5

    x0 = max(0, min(w - 4, int(round(rx)) & ~1))
    y0 = max(0, min(h - 4, int(round(ry)) & ~1))
    x1 = max(x0 + 4, min(w, (int(round(rx + rw)) + 1) & ~1))
    y1 = max(y0 + 4, min(h, (int(round(ry + rh)) + 1) & ~1))

    # Work area padded by 32px around ROI (even-aligned)
    pad = 32
    wx0 = max(0, (x0 - pad) & ~1)
    wy0 = max(0, (y0 - pad) & ~1)
    wx1 = min(w, (x1 + pad + 1) & ~1)
    wy1 = min(h, (y1 + pad + 1) & ~1)
    ws = [wx0, wy0, wx1 - wx0, wy1 - wy0]

    # Segment start offsets from prep manifest or patch frame count
    segs: list[dict[str, Any]] = []
    min_pw, min_ph = w, h
    for idx, p_path in enumerate(patches):
        p_info = probe_media(p_path)
        pw, ph = int(p_info["width"]), int(p_info["height"])
        min_pw = min(min_pw, pw)
        min_ph = min(min_ph, ph)
        st = 0
        if prep and idx < len(prep.segments):
            st = int(prep.segments[idx].start_frame)
        elif len(patches) > 1:
            st = int((idx * n_frames) // len(patches))
        sx = w / float(max(1, pw))
        sy = h / float(max(1, ph))
        segs.append(
            {
                "文件": p_path,
                "起点": st,
                "变换": {"缩放": min(sx, sy), "旋转": 0.0, "tx": 0.0, "ty": 0.0},
            }
        )

    segs.sort(key=lambda s: s["起点"])
    pix_fmt = str(media_info.get("pix_fmt") or "yuv420p")
    is_8bit = pix_fmt in ("yuv420p", "yuvj420p", "nv12")
    enc_mode = "ffv1" if codec == "lossless" else "x265"

    # `比较区` in `compose.py:390` slices raw patch frames `(pw, ph)` directly.
    sc0 = float(segs[0]["变换"]["缩放"])
    cmp_x0 = max(0, min(min_pw - 2, int(round(x0 / max(sc0, 1e-4)))))
    cmp_y0 = max(0, min(min_ph - 2, int(round(y0 / max(sc0, 1e-4)))))
    cmp_x1 = max(cmp_x0 + 2, min(min_pw, int(round(x1 / max(sc0, 1e-4)))))
    cmp_y1 = max(cmp_y0 + 2, min(min_ph, int(round(y1 / max(sc0, 1e-4)))))

    patch_entry: dict[str, Any] = {
        "名字": "补丁01",
        "变换": segs[0]["变换"],
        "段": segs,
        "替换区": [[x0, y0, x1, y1]],
        "羽化": float(min(job.feather_px, max(2.0, (x1 - x0) * 0.2), max(2.0, (y1 - y0) * 0.2))),
        "调色": {"方式": "增益+偏移", "去掉最差": 0.2, "平滑": 9},
        "调色参照": {"外圈": [6, 28]},
        "交叉淡化": {
            "长度": min(12, max(2, n_frames // 4)),
            "曲线": "余弦",
            "自动找": [0, max(1, n_frames - 1)],
            "比较区": [cmp_x0, cmp_y0, cmp_x1, cmp_y1],
        },
    }

    cfg = {
        "原片": str(job.master_path),
        "帧数": n_frames,
        "工作区": ws,
        "补丁": [patch_entry],
        "出片": {
            "方式": "叠回原片",
            "编码": enc_mode,
            "crf": 4,
            "叠加位深": 8 if is_8bit else 10,
        },
    }
    report = {"对齐方式": "fallback_manifest", "segments": len(segs)}
    return cfg, report


def _run_xiufu_compose(
    job: JobRecord,
    settings: Settings,
    *,
    preview_only: bool = False,
    codec: str = "lossless",
) -> ComposeResult:
    if not job.patch_files:
        raise ValueError("xiufu compositor requires at least one patch file in job.patch_files")

    media_info = job.media_info or probe_media(job.master_path)
    w = int(media_info["width"])
    h = int(media_info["height"])
    n_frames = int(media_info["frames"])
    fps_str = str(media_info["fps_str"])
    prep = _load_prep_manifest(job, settings)

    job_dir = settings.resolved_projects_root / job.job_id
    out_dir = job_dir / "output"
    preview_dir = job_dir / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    fallback_notes: list[str] = []
    solve_report: dict[str, Any] = {}
    cfg: dict[str, Any] | None = None

    try:
        archive = _build_xiufu_export_archive(job, media_info, prep)
        solve_args = {
            "工程数据": {
                "原片": {
                    "文件": str(job.master_path),
                    "宽": w,
                    "高": h,
                    "帧数": n_frames,
                    "帧率": fps_str,
                },
                "导出档案": archive,
            },
            "音频": None,
            "补丁": 0,
            "名字": "补丁01",
            "文件": [str(p) for p in job.patch_files],
            "帧数": n_frames,
            "out": str(out_dir / "solve"),
        }
        solved = xiufu_solve.run(solve_args, say=lambda _m: None)
        geo = solved["几何"]
        params = solved["参数"]
        solve_report = solved.get("报告") or {}

        pix_fmt = str(media_info.get("pix_fmt") or "yuv420p")
        is_8bit = pix_fmt in ("yuv420p", "yuvj420p", "nv12")
        enc_mode = "ffv1" if codec == "lossless" else "x265"

        segs_cfg = []
        for idx, f_path in enumerate(job.patch_files):
            st = int(geo["起点"][idx]) if idx < len(geo["起点"]) else 0
            seg_tf = geo["段变换"][idx] if idx < len(geo["段变换"]) else None
            entry: dict[str, Any] = {"文件": str(f_path), "起点": st}
            if seg_tf:
                entry["变换"] = seg_tf
            segs_cfg.append(entry)

        patch_entry: dict[str, Any] = {
            "名字": "补丁01",
            "变换": geo["变换"],
            "段": segs_cfg,
            "替换区": params["替换区"],
            "羽化": params.get("羽化", job.feather_px),
            "调色": params.get("调色", {"方式": "增益+偏移", "去掉最差": 0.2, "平滑": 9}),
            "调色参照": params.get("调色参照", {"外圈": [6, 28]}),
        }
        if params.get("模糊"):
            patch_entry["模糊"] = params["模糊"]
        if params.get("锐化"):
            patch_entry["锐化"] = params["锐化"]
        if params.get("交叉淡化"):
            patch_entry["交叉淡化"] = params["交叉淡化"]
        if params.get("衔接"):
            patch_entry["衔接"] = params["衔接"]
        if geo.get("范围"):
            patch_entry["范围"] = geo["范围"]

        cfg = {
            "原片": str(job.master_path),
            "帧数": n_frames,
            "工作区": params["工作区"],
            "补丁": [patch_entry],
            "出片": {
                "方式": "叠回原片",
                "编码": enc_mode,
                "crf": 4,
                "叠加位深": 8 if is_8bit else 10,
            },
        }
    except Exception as exc:
        fallback_notes.append(
            f"xiufu_solve fallback to manifest/ROI geometry ({exc})"
        )
        cfg, solve_report = _fallback_xiufu_cfg(job, media_info, prep, codec)

    cfg_path = out_dir / "xiufu_compose_cfg.json"
    cfg_path.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    task = xiufu_compose.任务(cfg, say=lambda _m: None)
    sample_ids = sorted({0, n_frames // 2, max(0, n_frames - 1)})
    preview_files: list[str] = []

    if preview_only:
        test_res = task.run("test", want=sample_ids, out=str(preview_dir))
        for fi in test_res.get("frames", sample_ids):
            f_orig = preview_dir / f"f{fi:03d}_orig.png"
            f_out = preview_dir / f"f{fi:03d}_out.png"
            if f_orig.is_file() and f_out.is_file():
                o_img = xiufu_plat.imread(str(f_orig), cv2.IMREAD_COLOR)
                c_img = xiufu_plat.imread(str(f_out), cv2.IMREAD_COLOR)
                if o_img is not None and c_img is not None:
                    diff_abs = np.abs(
                        c_img.astype(np.int16) - o_img.astype(np.int16)
                    ).max(axis=2)
                    heat = cv2.applyColorMap(
                        np.clip(diff_abs * 4, 0, 255).astype(np.uint8),
                        cv2.COLORMAP_INFERNO,
                    )
                    p_o = write_image_unicode(preview_dir / f"ab_orig_{fi:05d}.png", o_img)
                    p_c = write_image_unicode(preview_dir / f"ab_comp_{fi:05d}.png", c_img)
                    p_d = write_image_unicode(preview_dir / f"ab_diff_{fi:05d}.png", heat)
                    preview_files.extend([str(p_o), str(p_c), str(p_d)])
        return ComposeResult(
            engine_used="xiufu",
            output_path=None,
            preview_files=preview_files,
            recipe_path=str(cfg_path),
            audit_path=None,
            metrics={
                "preview_only": True,
                "solve_report": solve_report,
                "fallbacks": fallback_notes,
            },
        )

    ext = ".mkv" if cfg["出片"]["编码"] == "ffv1" else ".mov"
    out_path = flowpatch_bridge.next_versioned_output_path(
        out_dir, f"{Path(job.master_path).stem}_xiufu", ext=ext
    )
    run_res = task.run("full", out=str(out_path))

    # Materialize A/B stills for Web UI review
    for fi in sample_ids:
        try:
            o_bgr = read_frame_bgr(job.master_path, fi)
            c_bgr = read_frame_bgr(out_path, fi)
            diff_abs = np.abs(
                c_bgr.astype(np.int16) - o_bgr.astype(np.int16)
            ).max(axis=2)
            heat = cv2.applyColorMap(
                np.clip(diff_abs * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO
            )
            p_o = write_image_unicode(preview_dir / f"ab_orig_{fi:05d}.png", o_bgr)
            p_c = write_image_unicode(preview_dir / f"ab_comp_{fi:05d}.png", c_bgr)
            p_d = write_image_unicode(preview_dir / f"ab_diff_{fi:05d}.png", heat)
            preview_files.extend([str(p_o), str(p_c), str(p_d)])
        except Exception:
            pass

    return ComposeResult(
        engine_used="xiufu",
        output_path=str(out_path),
        preview_files=preview_files,
        recipe_path=str(cfg_path),
        audit_path=run_res.get("log"),
        metrics={
            "preview_only": False,
            "frames": run_res.get("frames", n_frames),
            "work": run_res.get("work"),
            "fades": run_res.get("fades"),
            "solve_report": solve_report,
            "fallbacks": fallback_notes,
        },
    )


def _verify_effect_output(
    job: JobRecord,
    output_path: Path,
    preview_dir: Path,
    out_dir: Path,
) -> VerifyResult:
    m_info = probe_media(job.master_path)
    o_info = probe_media(output_path)
    frame_match = int(m_info["frames"]) == int(o_info["frames"])
    audio_match = bool(m_info["has_audio"]) == bool(o_info["has_audio"])

    max_outside_diff = 0.0
    if job.roi is not None and not job.roi_keyframes:
        w, h = int(m_info["width"]), int(m_info["height"])
        r = job.roi
        x0 = int(round(r.x * w if r.normalized else r.x))
        y0 = int(round(r.y * h if r.normalized else r.y))
        rw = int(round(r.w * w if r.normalized else r.w))
        rh = int(round(r.h * h if r.normalized else r.h))
        mask_out = np.ones((h, w), dtype=bool)
        pad = int(round(job.feather_px)) + 4
        mask_out[
            max(0, y0 - pad) : min(h, y0 + rh + pad),
            max(0, x0 - pad) : min(w, x0 + rw + pad),
        ] = False
        if bool(mask_out.any()):
            with av.open(str(job.master_path)) as cm, av.open(str(output_path)) as co:
                vm = cm.streams.video[0]
                vo = co.streams.video[0]
                for fm, fo in zip(cm.decode(vm), co.decode(vo)):
                    am = fm.to_ndarray(format="bgr24")
                    ao = fo.to_ndarray(format="bgr24")[:h, :w]
                    diff = np.abs(am.astype(np.float32) - ao.astype(np.float32)).mean(axis=2)
                    max_outside_diff = max(max_outside_diff, float(diff[mask_out].mean()))

    ok = frame_match and audio_match
    summary = {
        "ok": ok,
        "frame_match": frame_match,
        "master_frames": m_info["frames"],
        "output_frames": o_info["frames"],
        "audio_match": audio_match,
        "max_outside_roi_mean_diff": round(max_outside_diff, 4),
    }
    report_path = out_dir / "effect_qc.json"
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    previews = [
        str(p)
        for p in sorted(preview_dir.iterdir())
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ] if preview_dir.is_dir() else []

    return VerifyResult(
        ok=ok,
        verifier="effect_qc",
        report_path=str(report_path),
        summary=summary,
        preview_files=previews,
    )


def _verify_xiufu_output(
    job: JobRecord,
    output_path: Path,
    preview_dir: Path,
    out_dir: Path,
) -> VerifyResult:
    cfg_path = out_dir / "xiufu_compose_cfg.json"
    m_info = probe_media(job.master_path)
    o_info = probe_media(output_path)
    frame_match = int(m_info["frames"]) == int(o_info["frames"])
    audio_match = bool(m_info["has_audio"]) == bool(o_info["has_audio"])

    metrics: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            metrics = xiufu_qc.seam_metrics(cfg, str(output_path), say=lambda _m: None)
        except Exception as exc:
            metrics = {"qc_warning": str(exc)}

    ok = frame_match and audio_match
    summary = {
        "ok": ok,
        "frame_match": frame_match,
        "audio_match": audio_match,
        "master_frames": m_info["frames"],
        "output_frames": o_info["frames"],
        "seam_metrics": metrics,
    }
    report_path = out_dir / "xiufu_qc.json"
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    previews = [
        str(p)
        for p in sorted(preview_dir.iterdir())
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ] if preview_dir.is_dir() else []

    return VerifyResult(
        ok=ok,
        verifier="xiufu_qc",
        report_path=str(report_path),
        summary=summary,
        preview_files=previews,
    )


class UnifiedComposeEngine:
    """PatchHub v2.0 single unified composition & verification scheduler.

    Consolidates:
      - FlowPatch V9.1 (deep-core defringe, SAM 2.1, `jaw/mouth`, bright-wall protection)
      - xiufu (multi-segment cosine overlap seam solve, outer-ring gain+offset grading, Depth, `seam_metrics`)
      - mv_reface (supersampled single/multi-singer alignment, Beat-Lock, ring-free DoG MTF)
      - effect_only (pure geometric/blur/mask compositing)
    """

    @staticmethod
    def compose(
        job: JobRecord,
        settings: Settings,
        preview_only: bool = False,
        face_mode: str = "auto",
        sam_model: str = "tiny",
        defringe: bool = True,
        target_res: str = "native",
        codec: str = "lossless",
        detail_boost: float = 0.0,
        beat_lock: bool = False,
    ) -> ComposeResult:
        decision = SmartRouter.route(job)
        engine = decision.engine

        patch_frame_audit: dict[str, Any] | None = None
        eff_job = job
        if engine != ComposeEngine.EFFECT_ONLY and job.patch_files:
            from patch_hub.core.patch_frame_guard import ensure_job_patches_integrity

            prep_for_guard = _load_prep_manifest(job, settings)
            effective_paths, audit_report = ensure_job_patches_integrity(
                job,
                settings,
                prep=prep_for_guard,
            )
            patch_frame_audit = audit_report.model_dump(mode="json")
            if effective_paths != list(job.patch_files):
                eff_job = job.model_copy(update={"patch_files": effective_paths})

        if eff_job.patch_mode == PatchMode.MV_REFACE and engine != ComposeEngine.EFFECT_ONLY:
            from patch_hub.core.mv_compositor import PatchSegmentSpec, composite_mv_head_patches

            job_dir = settings.resolved_projects_root / eff_job.job_id
            prep = _load_prep_manifest(eff_job, settings)
            if prep is None or not prep.segments:
                raise RuntimeError("mv_reface compose requires prepared segments")
            if not eff_job.patch_files:
                raise FileNotFoundError("mv_reface compose requires generated patch_files")
            ell_path = Path(prep.face_tracks_path or (job_dir / "prep" / "face_ellipses.json"))
            raw_ell = json.loads(ell_path.read_text(encoding="utf-8"))
            ell_map = raw_ell.get("ellipses", raw_ell)
            ellipses = {int(k): v for k, v in ell_map.items()}
            export_box = raw_ell.get("export_box_px") or prep.segments[0].box_px
            if not export_box:
                raise RuntimeError("Missing export_box_px in face_ellipses.json")
            specs: list[PatchSegmentSpec] = []
            for idx, seg in enumerate(prep.segments):
                pf = eff_job.patch_files[idx] if idx < len(eff_job.patch_files) else eff_job.patch_files[-1]
                specs.append(
                    PatchSegmentSpec(
                        video_path=pf,
                        start_frame=seg.start_frame,
                        end_frame=seg.end_frame,
                        export_box_px=[int(v) for v in (seg.box_px or export_box)],
                    )
                )
            out_dir = job_dir / "output"
            preview_dir = job_dir / "preview"
            out_dir.mkdir(parents=True, exist_ok=True)
            preview_dir.mkdir(parents=True, exist_ok=True)
            out_mkv = out_dir / f"{eff_job.job_id}_Master_FFV1.mkv"
            out_mp4 = out_dir / f"{eff_job.job_id}_4K_Main10.mp4"
            eff_res = "4k" if target_res in ("auto", "4k", "native") else target_res
            want_mkv = codec == "lossless"
            # Single high-bitrate 10-bit Main10 MP4 output by default (no duplicate playable MP4 / FFV1 MKV)
            stats = composite_mv_head_patches(
                eff_job.master_path,
                specs,
                ellipses,
                out_mkv,
                out_mp4,
                preview_dir=preview_dir,
                target_res=eff_res,
                detail_boost=detail_boost,
                beat_lock=beat_lock,
                write_lossless_mkv=want_mkv,
                out_playable_mp4=None,
                audio_source_path=eff_job.audio_source_path,
            )
            primary_out = str(out_mkv) if want_mkv else str(out_mp4)
            metrics_out: dict[str, Any] = {
                **stats,
                "output_mp4": str(out_mp4),
                "unified_engine": "PatchHub v2.0 UnifiedComposeEngine",
                "route_engine": "mv_reface",
                "route_reason": "Shoulder-safe supersampled MV head-only patch compositor",
            }
            if patch_frame_audit is not None:
                metrics_out["patch_frame_audit"] = patch_frame_audit
            return ComposeResult(
                engine_used="mv_reface",
                output_path=primary_out,
                preview_files=stats.get("preview_files", []),
                metrics=metrics_out,
            )

        if engine == ComposeEngine.EFFECT_ONLY:
            res = EffectEngine.run(eff_job, settings, preview_only=preview_only)
        elif engine == ComposeEngine.XIUFU:
            res = _run_xiufu_compose(
                eff_job, settings, preview_only=preview_only, codec=codec
            )
        else:
            res = flowpatch_bridge.run_flowpatch_compose(
                eff_job,
                settings,
                preview_only=preview_only,
                face_mode=face_mode,
                sam_model=sam_model,
                defringe=defringe,
                target_res=target_res,
                codec=codec,
            )

        if patch_frame_audit is not None:
            res.metrics["patch_frame_audit"] = patch_frame_audit
        res.metrics["unified_engine"] = "PatchHub v2.0 UnifiedComposeEngine"
        res.metrics["route_engine"] = engine.value
        res.metrics["route_reason"] = decision.reason
        return res

    @staticmethod
    def verify(job: JobRecord, settings: Settings) -> VerifyResult:
        job_dir = settings.resolved_projects_root / job.job_id
        preview_dir = job_dir / "preview"
        out_dir = job_dir / "output"
        if not job.compose_result or not job.compose_result.output_path:
            raise FileNotFoundError(
                f"Job {job.job_id} has no composed output_path to verify"
            )
        out_path = Path(job.compose_result.output_path)
        if not out_path.is_file():
            raise FileNotFoundError(f"Composed output file not found: {out_path}")

        engine_used = job.compose_result.engine_used
        if engine_used == "effect_only":
            return _verify_effect_output(job, out_path, preview_dir, out_dir)
        if engine_used == "mv_reface":
            m_info = probe_media(job.master_path)
            o_info = probe_media(out_path)
            m_w, m_h = int(m_info["width"]), int(m_info["height"])
            o_w, o_h = int(o_info["width"]), int(o_info["height"])
            aspect_ok = abs((o_w / max(1, o_h)) - (m_w / max(1, m_h))) < 0.02
            ok = (
                o_w >= m_w
                and aspect_ok
                and int(m_info["frames"]) == int(o_info["frames"])
                and bool(m_info.get("has_audio")) == bool(o_info.get("has_audio"))
            )
            summary = {
                "ok": ok,
                "master": m_info,
                "output": o_info,
                "engine": "mv_reface",
            }
            report_path = out_dir / "mv_reface_qc.json"
            report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            previews = [
                str(p)
                for p in sorted(preview_dir.iterdir())
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            ] if preview_dir.is_dir() else []
            return VerifyResult(
                ok=ok,
                verifier="verify_v9",
                report_path=str(report_path),
                summary=summary,
                preview_files=previews,
            )
        if engine_used == "xiufu":
            return _verify_xiufu_output(job, out_path, preview_dir, out_dir)
        return flowpatch_bridge.run_flowpatch_verify(
            job.master_path, out_path, settings, preview_dir=preview_dir
        )


class ComposeEngineRunner(UnifiedComposeEngine):
    """Backward-compatible alias inheriting `UnifiedComposeEngine`."""
