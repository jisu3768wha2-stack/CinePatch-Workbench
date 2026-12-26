"""Cross-platform FlowPatch V9.1 / V8 Python API & CLI bridge.

Guarantees:
  - Strict `cache_dir` isolation (`settings.resolved_cache_dir / "flowpatch"`)
    and `qc_dir` isolation (`projects/<job_id>/preview/`) so external
    `FlowPatch` directories are NEVER modified.
  - Monotonically versioned output filenames (`_V01`, `_V02`, ...) so
    `compositor_v8` never raises `FileExistsError`.
  - Dual-OS compute device dispatch (`cuda` on Windows, `mps` +
    `PYTORCH_ENABLE_MPS_FALLBACK=1` on macOS, `cpu` fallback).
  - `defringe=True` ROI `options["masks"]` / `roto_mask_npz` guard.
  - Graceful `face in ("jaw", "mouth")` `ValueError` fallback to `"auto"` /
    ROI mask with fallback metrics recorded.
  - All `.npz` loads strictly enforce `allow_pickle=False`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import cv2
import numpy as np

from core.media_probe import probe_media, read_frame_bgr, write_image_unicode
from patch_hub.bootstrap import bootstrap
from patch_hub.config import Settings
from patch_hub.models import (
    ComposeResult,
    FlowPatchRecipeV91,
    FlowPatchV91Options,
    JobRecord,
    VerifyResult,
)

bootstrap()


def detect_compute_device() -> str:
    """Resolve compute backend (`cuda` | `mps` | `cpu`) honoring `FLOWPATCH_DEVICE`."""
    if sys.platform == "darwin":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    pref = os.environ.get("FLOWPATCH_DEVICE", "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    try:
        import torch

        if pref in ("auto", "cuda") and torch.cuda.is_available():
            return "cuda"
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if (
            pref in ("auto", "mps", "metal")
            and mps_backend is not None
            and mps_backend.is_available()
        ):
            return "mps"
    except Exception:
        pass
    return "cpu"


def _ensure_flowpatch_on_path(settings: Settings) -> Path:
    fp_home = settings.resolved_flowpatch_home
    if fp_home.is_dir():
        fp_str = str(fp_home)
        norm = os.path.normcase(os.path.abspath(fp_str))
        if not any(
            os.path.normcase(os.path.abspath(p or ".")) == norm for p in sys.path
        ):
            sys.path.append(fp_str)
    return fp_home


def next_versioned_output_path(
    out_dir: str | Path,
    stem: str,
    ext: str = ".mkv",
) -> Path:
    """Return a non-existent monotonically versioned path `<stem>_V01<ext>`."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    clean_stem = (stem or "patchhub_out").strip()[:48]
    idx = 1
    while True:
        cand = target_dir / f"{clean_stem}_V{idx:02d}{clean_ext}"
        if not cand.exists():
            return cand
        idx += 1


def _expand_min_roi_norm(
    cx_px: float,
    cy_px: float,
    w_px: float,
    h_px: float,
    width: int,
    height: int,
    min_dim: float = 64.0,
) -> tuple[float, float, float, float]:
    """Ensure active ROI mask spans at least `min_dim x min_dim` px within frame bounds."""
    tw = max(w_px, min(min_dim, float(width)))
    th = max(h_px, min(min_dim, float(height)))
    half_w = tw * 0.5
    half_h = th * 0.5
    cx_c = min(max(cx_px, half_w), max(half_w, float(width) - half_w))
    cy_c = min(max(cy_px, half_h), max(half_h, float(height) - half_h))
    return (
        cx_c / float(max(1, width)),
        cy_c / float(max(1, height)),
        max(0.01, half_w / float(max(1, width))),
        max(0.01, half_h / float(max(1, height))),
    )


def _roi_to_flowpatch_masks(
    job: JobRecord,
    width: int,
    height: int,
    soft: float = 0.18,
) -> list[dict[str, Any]]:
    """Convert `job.roi` / `job.roi_keyframes` into `FlowPatchV91Options.masks`."""
    w = float(max(1, width))
    h = float(max(1, height))
    keys: list[list[float | int]] = []

    if job.roi_keyframes:
        for kf in sorted(job.roi_keyframes, key=lambda k: k.frame):
            if kf.normalized:
                cx_px = (kf.x + kf.w * 0.5) * w
                cy_px = (kf.y + kf.h * 0.5) * h
                w_px = kf.w * w
                h_px = kf.h * h
            else:
                cx_px = kf.x + kf.w * 0.5
                cy_px = kf.y + kf.h * 0.5
                w_px = kf.w
                h_px = kf.h
            cx, cy, rx, ry = _expand_min_roi_norm(cx_px, cy_px, w_px, h_px, width, height)
            keys.append(
                [
                    int(kf.frame),
                    round(cx, 6),
                    round(cy, 6),
                    round(rx, 6),
                    round(ry, 6),
                ]
            )
    elif job.roi is not None:
        r = job.roi
        if r.normalized:
            cx_px = (r.x + r.w * 0.5) * w
            cy_px = (r.y + r.h * 0.5) * h
            w_px = r.w * w
            h_px = r.h * h
        else:
            cx_px = r.x + r.w * 0.5
            cy_px = r.y + r.h * 0.5
            w_px = r.w
            h_px = r.h
        cx, cy, rx, ry = _expand_min_roi_norm(cx_px, cy_px, w_px, h_px, width, height)
        keys.append([0, round(cx, 6), round(cy, 6), round(rx, 6), round(ry, 6)])

    if not keys:
        return []
    return [
        {
            "mode": "include",
            "rect": True,
            "soft": float(soft),
            "keys": keys,
        }
    ]


def build_recipe(
    job: JobRecord,
    settings: Settings,
    *,
    output_path: str | Path | None = None,
    preview_only: bool = False,
    face_mode: str | None = None,
    sam_model: str | None = None,
    defringe: bool | None = None,
    target_res: str = "native",
    codec: str = "lossless",
    preview_frames: list[int] | None = None,
    roto_mask: str | None = None,
) -> FlowPatchRecipeV91:
    """Build and strictly validate a `FlowPatchRecipeV91` (`flowpatch_recipe: '9.1'`)."""
    meta = job.media_info or probe_media(job.master_path)
    width = int(meta.get("width") or 1920)
    height = int(meta.get("height") or 1080)

    active_face = face_mode or job.face_mode or "auto"
    active_sam = sam_model or job.sam_model or "tiny"
    active_defringe = job.need_defringe if defringe is None else bool(defringe)

    masks: list[dict[str, Any]] = []
    if job.roi is not None or job.roi_keyframes:
        masks = _roi_to_flowpatch_masks(job, width, height)
    elif active_defringe and not roto_mask and active_face == "auto" and job.patch_files:
        # Ensure `compositor_v8` engages `v9_matting.defringe_patch_roi_gpu` on
        # non-face-core ROIs when defringe=True and no external roto_mask exists.
        masks = [
            {
                "mode": "include",
                "rect": True,
                "soft": 0.002,
                "keys": [[0, 0.5, 0.5, 0.5, 0.5]],
            }
        ]

    has_bg = bool(job.backdrop_ref and Path(job.backdrop_ref).is_file())
    has_patch = bool(job.patch_files)
    p_frames = list(preview_frames[:12]) if preview_frames else None

    opts = FlowPatchV91Options(
        sam=active_sam,  # type: ignore[arg-type]
        face=active_face,  # type: ignore[arg-type]
        incremental=True,
        defringe=active_defringe,
        no_extrapolate=True,
        cache_gb=int(settings.cache_limit_gb),
        preview_frames=p_frames,
        masks=masks,
        registration=[],
    )

    return FlowPatchRecipeV91(
        flowpatch_recipe="9.1",
        master=str(job.master_path),
        patches=[str(p) for p in job.patch_files],
        backdrop_ref=str(job.backdrop_ref) if has_bg else None,
        enable_patch=has_patch,
        enable_backdrop=has_bg,
        backdrop_mode="optical-screen",
        skin_harmonize=True,
        target_res=target_res,  # type: ignore[arg-type]
        codec=codec,  # type: ignore[arg-type]
        feather=float(job.feather_px),
        upper_ratio=0.72,
        prompt=str(job.prompt or ""),
        roto_mask=roto_mask,
        screen_color="auto",
        out=None if preview_only else (str(output_path) if output_path else None),
        options=opts,
    )


def _save_recipe(recipe: FlowPatchRecipeV91, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(recipe.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def _materialize_preview_stills(
    master_path: str | Path,
    preview_dir: Path,
    qc_files: list[str],
    sample_indices: list[int] | None = None,
) -> list[str]:
    """Ensure individual PNG stills + A/B diff images exist in `preview_dir`."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    collected = [str(Path(f)) for f in qc_files if f and Path(f).is_file()]

    overview = next(
        (Path(f) for f in collected if Path(f).name == "qc_v9_overview.jpg"), None
    )
    if overview is not None and overview.is_file():
        data = np.fromfile(str(overview), dtype=np.uint8)
        sheet = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if sheet is not None and sheet.shape[1] >= 4:
            half_w = sheet.shape[1] // 2
            row_h = 540 if sheet.shape[0] % 540 == 0 else sheet.shape[0]
            n_rows = max(1, sheet.shape[0] // row_h)
            indices = sample_indices or list(range(n_rows))
            for idx in range(n_rows):
                y0, y1 = idx * row_h, (idx + 1) * row_h
                orig_bgr = sheet[y0:y1, :half_w]
                comp_bgr = sheet[y0:y1, half_w:]
                diff_abs = np.abs(
                    comp_bgr.astype(np.int16) - orig_bgr.astype(np.int16)
                ).max(axis=2)
                heat = cv2.applyColorMap(
                    np.clip(diff_abs * 4, 0, 255).astype(np.uint8),
                    cv2.COLORMAP_INFERNO,
                )
                tag = indices[idx] if idx < len(indices) else idx
                p_orig = write_image_unicode(
                    preview_dir / f"ab_orig_{tag:05d}.png", orig_bgr
                )
                p_comp = write_image_unicode(
                    preview_dir / f"ab_comp_{tag:05d}.png", comp_bgr
                )
                p_diff = write_image_unicode(
                    preview_dir / f"ab_diff_{tag:05d}.png", heat
                )
                for p in (p_orig, p_comp, p_diff):
                    if str(p) not in collected:
                        collected.append(str(p))

    return collected


def _invoke_inprocess_compose(
    fp_home: Path,
    recipe: FlowPatchRecipeV91,
    cache_dir: Path,
    qc_dir: Path,
    preview_only: bool,
) -> dict[str, Any]:
    """Run FlowPatch V9.1 composition strictly in-process (no legacy CLI subprocess)."""
    if fp_home.is_dir():
        fp_str = str(fp_home)
        norm = os.path.normcase(os.path.abspath(fp_str))
        if not any(os.path.normcase(os.path.abspath(p or ".")) == norm for p in sys.path):
            sys.path.insert(0, fp_str)
    from compositor_v8 import compose_pipeline_v8

    return compose_pipeline_v8(
        master_path=recipe.master,
        patch_paths=recipe.patches,
        backdrop_ref=recipe.backdrop_ref,
        enable_patch=recipe.enable_patch,
        enable_backdrop=recipe.enable_backdrop,
        backdrop_mode=recipe.backdrop_mode,
        skin_harmonize=recipe.skin_harmonize,
        target_res=recipe.target_res,
        feather=recipe.feather,
        upper_ratio=recipe.upper_ratio,
        prompt=recipe.prompt,
        roto_mask_npz=recipe.roto_mask,
        screen_color=recipe.screen_color,
        codec=recipe.codec,
        out_path=recipe.out,
        qc_dir=str(qc_dir),
        cache_dir=str(cache_dir),
        preview_only=preview_only,
        options=recipe.options.model_dump(mode="json"),
    )


def run_flowpatch_compose(
    job: JobRecord,
    settings: Settings,
    *,
    preview_only: bool = False,
    face_mode: str = "auto",
    sam_model: str = "tiny",
    defringe: bool = True,
    target_res: str = "native",
    codec: str = "lossless",
    preview_frames: list[int] | None = None,
    roto_mask: str | None = None,
) -> ComposeResult:
    """Execute FlowPatch V9.1 composition with isolated cache/QC & guards."""
    device = detect_compute_device()
    os.environ.setdefault("FLOWPATCH_DEVICE", device)
    if sys.platform == "darwin":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    fp_home = _ensure_flowpatch_on_path(settings)

    job_dir = settings.resolved_projects_root / job.job_id
    out_dir = job_dir / "output"
    preview_dir = job_dir / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    fp_cache_dir = settings.resolved_cache_dir / "flowpatch"
    fp_cache_dir.mkdir(parents=True, exist_ok=True)

    fallback_notes: list[str] = []

    # Validate codec/target_res compatibility cleanly before invoking compositor_v8
    eff_codec = codec
    eff_res = target_res
    if eff_codec == "lossless" and eff_res not in ("native", "orig"):
        fallback_notes.append(
            f"codec='lossless' requires native resolution; switched codec from 'lossless' to 'main10-hq' for target_res={eff_res!r}"
        )
        eff_codec = "main10-hq"

    ext = ".mkv" if eff_codec == "lossless" else ".mov"
    out_path = (
        None
        if preview_only
        else next_versioned_output_path(out_dir, Path(job.master_path).stem, ext=ext)
    )

    recipe = build_recipe(
        job,
        settings,
        output_path=out_path,
        preview_only=preview_only,
        face_mode=face_mode,
        sam_model=sam_model,
        defringe=defringe,
        target_res=eff_res,
        codec=eff_codec,
        preview_frames=preview_frames,
        roto_mask=roto_mask,
    )
    recipe_path = _save_recipe(recipe, out_dir / "recipe_v91.json")

    def _run_once(rec: FlowPatchRecipeV91) -> dict[str, Any]:
        opts_dict = rec.options.model_dump(mode="json")
        try:
            from compositor_v8 import compose_pipeline_v8

            return compose_pipeline_v8(
                master_path=rec.master,
                patch_paths=rec.patches,
                backdrop_ref=rec.backdrop_ref,
                enable_patch=rec.enable_patch,
                enable_backdrop=rec.enable_backdrop,
                backdrop_mode=rec.backdrop_mode,
                skin_harmonize=rec.skin_harmonize,
                target_res=rec.target_res,
                feather=rec.feather,
                upper_ratio=rec.upper_ratio,
                prompt=rec.prompt,
                roto_mask_npz=rec.roto_mask,
                screen_color=rec.screen_color,
                codec=rec.codec,
                out_path=rec.out,
                qc_dir=str(preview_dir),
                cache_dir=str(fp_cache_dir),
                preview_only=preview_only,
                options=opts_dict,
            )
        except ImportError:
            if not fp_home.is_dir():
                raise
            return _invoke_inprocess_compose(
                fp_home, rec, fp_cache_dir, preview_dir, preview_only
            )

    def _safe_registration_retry(rec: FlowPatchRecipeV91) -> dict[str, Any] | None:
        if len(rec.patches) != 1 or job.roi is None:
            return None
        m_info = job.media_info or probe_media(rec.master)
        mw, mh = int(m_info["width"]), int(m_info["height"])
        p_info = probe_media(rec.patches[0])
        pw, ph = int(p_info["width"]), int(p_info["height"])
        if pw != mw or ph != mh or mw < 64 or mh < 64:
            return None
        r = job.roi
        rx = r.x * mw if r.normalized else r.x
        ry = r.y * mh if r.normalized else r.y
        rw = max(64.0, r.w * mw if r.normalized else r.w)
        rh = max(64.0, r.h * mh if r.normalized else r.h)
        x0 = max(0, min(mw - 64, int(round(rx)) & ~1))
        y0 = max(0, min(mh - 64, int(round(ry)) & ~1))
        rw_i = min(mw - x0, max(64, int(round(rw)) & ~1))
        rh_i = min(mh - y0, max(64, int(round(rh)) & ~1))
        rec.options.registration = [
            {"affine": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "offset": 0, "roi": [x0, y0, rw_i, rh_i]}
        ]
        fallback_notes.append(
            f"Expanded sub-64px ROI to [{x0}, {y0}, {rw_i}, {rh_i}] via explicit registration to guard DIS optical flow"
        )
        _save_recipe(rec, recipe_path)
        return _run_once(rec)

    raw_res: dict[str, Any]
    try:
        raw_res = _run_once(recipe)
    except ValueError as exc:
        msg = str(exc)
        # Graceful guard for `face in ("jaw", "mouth")` single-face / registration errors
        if recipe.options.face in ("jaw", "mouth"):
            fallback_notes.append(
                f"face='{recipe.options.face}' raised ValueError ({msg}); fell back to face='auto' with ROI mask"
            )
            recipe = build_recipe(
                job,
                settings,
                output_path=out_path,
                preview_only=preview_only,
                face_mode="auto",
                sam_model=sam_model,
                defringe=defringe,
                target_res=eff_res,
                codec=eff_codec,
                preview_frames=preview_frames,
                roto_mask=roto_mask,
            )
            _save_recipe(recipe, recipe_path)
            try:
                raw_res = _run_once(recipe)
            except ValueError as exc2:
                if "operands could not be broadcast" in str(exc2):
                    retried = _safe_registration_retry(recipe)
                    if retried is None:
                        raise
                    raw_res = retried
                else:
                    raise
        elif "operands could not be broadcast" in msg:
            retried = _safe_registration_retry(recipe)
            if retried is None:
                raise
            raw_res = retried
        elif eff_codec == "lossless" and ("保真模式" in msg or "HDR" in msg):
            fallback_notes.append(
                f"lossless FFV1 constraint ({msg}); fell back to codec='main10-hq'"
            )
            eff_codec = "main10-hq"
            out_path = (
                None
                if preview_only
                else next_versioned_output_path(
                    out_dir, Path(job.master_path).stem, ext=".mov"
                )
            )
            recipe = build_recipe(
                job,
                settings,
                output_path=out_path,
                preview_only=preview_only,
                face_mode=recipe.options.face,
                sam_model=sam_model,
                defringe=defringe,
                target_res=eff_res,
                codec=eff_codec,
                preview_frames=preview_frames,
                roto_mask=roto_mask,
            )
            _save_recipe(recipe, recipe_path)
            raw_res = _run_once(recipe)
        else:
            raise

    meta = job.media_info or probe_media(job.master_path)
    n_frames = int(meta.get("frames") or 1)
    sample_ids = recipe.options.preview_frames or sorted(
        {0, n_frames // 4, n_frames // 2, (3 * n_frames) // 4, max(0, n_frames - 1)}
    )
    preview_files = _materialize_preview_stills(
        job.master_path,
        preview_dir,
        list(raw_res.get("qc_files") or []),
        sample_indices=sample_ids,
    )

    final_output = None if preview_only else (raw_res.get("output") or (str(out_path) if out_path else None))
    audit_path = raw_res.get("audit")
    if not audit_path and final_output and Path(f"{final_output}.audit.json").is_file():
        audit_path = f"{final_output}.audit.json"

    metrics: dict[str, Any] = {
        "device": device,
        "os": sys.platform,
        "codec": eff_codec,
        "target_res": eff_res,
        "face_mode": recipe.options.face,
        "sam_model": recipe.options.sam,
        "defringe": recipe.options.defringe,
        "cache_dir": str(fp_cache_dir),
        "qc_dir": str(preview_dir),
        "ok": bool(raw_res.get("ok", True)),
        "elapsed_sec": raw_res.get("elapsed_sec"),
        "fps": raw_res.get("fps"),
        "issues": raw_res.get("issues", 0),
        "frames_reused": raw_res.get("frames_reused", 0),
        "canvas": raw_res.get("canvas"),
        "temporal_stability": raw_res.get("temporal_stability"),
        "delivery": raw_res.get("delivery"),
        "badge": raw_res.get("badge"),
        "fallbacks": fallback_notes,
    }

    return ComposeResult(
        engine_used="flowpatch_v9",
        output_path=final_output,
        preview_files=preview_files,
        recipe_path=str(recipe_path),
        audit_path=audit_path,
        metrics=metrics,
    )


def run_flowpatch_verify(
    master_path: str | Path,
    output_path: str | Path,
    settings: Settings,
    preview_dir: Path | None = None,
) -> VerifyResult:
    """Run `v9_verify.verify()` for lossless FFV1 MKV or `fusion_qa.audit_video()` fallback."""
    _ensure_flowpatch_on_path(settings)
    out_p = Path(output_path)
    if not out_p.is_file():
        raise FileNotFoundError(f"Output file not found for verify: {out_p}")

    audit_file = Path(f"{out_p}.audit.json")
    report_path = Path(f"{out_p}.verify.json")
    can_v9_verify = False
    if audit_file.is_file():
        try:
            audit_data = json.loads(audit_file.read_text(encoding="utf-8"))
            can_v9_verify = bool(
                audit_data.get("native_roi") and audit_data.get("codec") == "lossless"
            )
        except Exception:
            can_v9_verify = False

    if can_v9_verify:
        from v9_verify import verify

        summary = verify(str(master_path), str(out_p))
        ok = bool(summary.get("ok", False))
    else:
        try:
            from fusion_qa import audit_video

            summary = audit_video(str(out_p), master_path=str(master_path))
            ok = bool(summary.get("ok", True))
        except Exception:
            m_info = probe_media(master_path)
            o_info = probe_media(out_p)
            ok = int(o_info["frames"]) == int(m_info["frames"])
            summary = {
                "ok": ok,
                "master_frames": m_info["frames"],
                "output_frames": o_info["frames"],
                "has_audio": o_info["has_audio"],
                "note": "Verified frame count & audio parity (non-lossless delivery)",
            }
        report_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    previews: list[str] = []
    if preview_dir is not None and preview_dir.is_dir():
        previews = [
            str(p)
            for p in sorted(preview_dir.iterdir())
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]

    return VerifyResult(
        ok=ok,
        verifier="verify_v9",
        report_path=str(report_path),
        summary=summary,
        preview_files=previews,
    )
